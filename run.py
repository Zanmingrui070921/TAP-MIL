"""TAP-MIL — evaluation driver for few-shot whole-slide image classification.

One command evaluates one cohort at one or more shot settings, over the five
folds and the five split seeds, and writes a per-run CSV. Everything that needs
a decision (temperature, view subset, number of EM rounds, and the class prior
itself) is decided on the validation split; the test split is read once, at the
end, to compute the metrics.

    python run.py --cohort RCC \
        --cache cache/RCC/patch_coords.npz \
        --labels splits/RCC/labels.csv \
        --splits splits/RCC \
        --shots 1,4,16 --out results

Inputs
------
cache        .npz with five arrays, one entry per slide (row order must match):
               names  [N]        slide identifiers (str)
               P      [N, M, d]  patch embeddings, float16 accepted
               C      [N, M, 2]  patch coordinates in pixels, (0, 0) = padding
               S      [N, d]     sum of the raw patch embeddings of the slide
               N      [N]        patch count of the raw slide (before the subsample)
             `P` and `C` must share the same padding layout. `S` and `N` describe
             the whole slide, not the subsample, so `S / N` is the bag mean and
             neither can be recovered from `P` when a slide has more than M patches.

labels       .csv with header `name,label`; label is an integer in [0, C-1].

splits       directory holding one sub-directory per split seed, each with
             `data_split_shot{K}.json` for K in {1, 4, 16}. Every json maps
             `train_{f}` / `val_{f}` / `test_{f}`, f = 0..4, to lists of slide
             identifiers.

Protocol
--------
A *run* is one fold crossed with one split seed: 25 per shot setting. The
validation split plays two roles at once, as in the paper: it supplies the
labelled class proportions that estimate the prior, and it is the split on which
the temperature, the view subset and the EM round are selected. No test label
enters any of those decisions.
"""

import argparse
import csv
import json
import os
import sys

import numpy as np

import core as MC

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

SHOTS = (1, 4, 16)
FOLDS = 5
AUC_MODE = "prob"   # "prob" = AUC on the transport-normalised class probabilities
                    # (the convention of every number in the paper); "score" = AUC on
                    # the decision scores before transport (metrics_dual)


# ---------------------------------------------------------------------------
# I/O
# ---------------------------------------------------------------------------
def load_cache(path):
    """Read the .npz described in the module docstring into plain dicts."""
    if not os.path.exists(path):
        raise SystemExit("cache not found: %s" % path)
    z = np.load(path, allow_pickle=False)
    for key in ("names", "P", "C", "S", "N"):
        if key not in z.files:
            raise SystemExit("cache %s has no array %r (found %s)" % (path, key, z.files))
    # Bind each array once: an npz member is decompressed on every access, so
    # indexing `z["P"][i]` inside the loop would re-read the whole tensor per slide.
    names, P_, C_, S_, N_ = z["names"], z["P"], z["C"], z["S"], z["N"]
    PC, CD, SUM, NP = {}, {}, {}, {}
    for i in range(len(names)):
        n = str(names[i])
        PC[n] = P_[i].astype(np.float32)
        CD[n] = C_[i]
        SUM[n] = S_[i].astype(np.float64)
        NP[n] = int(N_[i])
    del P_, C_, S_, N_, names, z
    return PC, CD, SUM, NP


def load_labels(path):
    lab = {}
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            lab[row["name"].strip()] = int(float(row["label"]))
    return lab


def load_splits(root, shot):
    """Every `seed*/data_split_shot{K}.json` under `root`, ordered by seed number."""
    def _seed_key(name):
        digits = "".join(ch for ch in name if ch.isdigit())
        return (int(digits) if digits else 10 ** 9, name)

    out = []
    for d in sorted(os.listdir(root), key=_seed_key):
        p = os.path.join(root, d, "data_split_shot%d.json" % shot)
        if os.path.isfile(p):
            with open(p, "r", encoding="utf-8") as f:
                out.append((d, json.load(f)))
    if not out:
        raise SystemExit("no data_split_shot%d.json under %s (expected %s/seed*/...)"
                         % (shot, root, root))
    return out


def anchor_pool(PC, k=MC.K_ANCH, seed=7):
    """Anchor patches for the instance-histogram view.

    Deterministic: slides sorted by name, first 32 patches of each, then a fixed
    random draw of `k` anchors.
    """
    A = np.concatenate([PC[n][:32] for n in sorted(PC)[:300]], axis=0)
    return A[np.random.default_rng(seed).choice(len(A), k, replace=False)]


# ---------------------------------------------------------------------------
# One run
# ---------------------------------------------------------------------------
def evaluate_unit(sp, fold, PC, CD, SUM, NP, ANCH, lab, C):
    """Evaluate one (seed, fold) unit at one shot setting.

    Returns a dict of metrics, or None when the unit is degenerate (a class has
    no support slide in the cache, or a split is empty).
    """
    tr = [n for n in sp["train_%d" % fold] if n in PC]
    va = [n for n in sp["val_%d" % fold] if n in PC]
    te = [n for n in sp["test_%d" % fold] if n in PC]
    if len(tr) < C or not va or not te:
        return None

    yva = np.array([lab[n] for n in va])
    yte = np.array([lab[n] for n in te])

    # The prior: class proportions of the labelled calibration (validation) split.
    pri = np.array([(yva == c).sum() for c in range(C)], dtype=np.float64)
    pri = pri / pri.sum()

    # Domain correction is centred on every slide this unit sees, support and
    # query alike -- an unsupervised statistic, so no label crosses over.
    union = tr + va + te
    V = MC.Views(PC, CD, SUM, NP, ANCH, union, center=True)
    prot = V.prot_all(tr, lab, C, need=("bag", "patch", "hist", "sub"))
    if prot["bag"] is None or prot["patch"] is None or prot["hist"] is None:
        return None

    # Forward selection of the view subset on the validation split. The bag view
    # is scored alongside the candidates because `mix` falls back to the bare bag
    # scores when the selection comes back empty.
    SCv = V.score_all(va, prot, views=["bag"] + MC.CAND_MVTPE)
    chosen = MC.greedy_views(SCv, pri, yva, MC.CAND_MVTPE, with_bag=False, max_k=4)

    # Temperature on the same split, at the selected view subset.
    Sv = MC.mix(chosen, SCv, False)
    bT, _ = MC.tune_temperature(Sv, pri, yva)

    # EM refinement: the query pseudo-labels sharpen the prototypes for
    # r = 0..ROUNDS_MLE steps; r is taken at the maximum of the validation curve.
    curve = {}
    MC.em_refine_mle(V, te, pri, bT, prot, chosen, False, C,
                     tr=tr, lab=lab, rounds=MC.ROUNDS_MLE, mstep="mle",
                     va=va, yva=yva, yte=yte, curve=curve)
    r = MC.pick_best_round(curve["va"])
    P, S = curve["P"][r], curve["S"][r]

    if AUC_MODE == "score":
        acc, auc, f1 = MC.metrics_dual(yte, P, S, C)
    else:
        acc, auc, f1 = MC.metrics3(yte, P, C)
    return {"acc": acc, "auc": auc, "f1": f1, "r": r, "T": bT,
            "views": "+".join(chosen), "n_test": len(te), "n_train": len(tr),
            "pi": "/".join("%.4f" % x for x in pri)}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cohort", required=True, help="free-form tag, e.g. RCC")
    ap.add_argument("--cache", required=True, help="patch_coords.npz")
    ap.add_argument("--labels", required=True, help="labels.csv (name,label)")
    ap.add_argument("--splits", required=True, help="directory holding seed*/")
    ap.add_argument("--shots", default="1,4,16")
    ap.add_argument("--folds", type=int, default=FOLDS)
    ap.add_argument("--out", default="results")
    ap.add_argument("--limit", type=int, default=0,
                    help="evaluate only the first N units per shot (smoke test)")
    ap.add_argument("--auc", default="prob", choices=("prob", "score"),
                    help="AUC convention: 'prob' = paper default, 'score' = pre-transport")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args(argv)

    global AUC_MODE
    AUC_MODE = args.auc
    shots = [int(s) for s in str(args.shots).split(",") if s.strip()]
    PC, CD, SUM, NP = load_cache(args.cache)
    lab = load_labels(args.labels)
    common = [n for n in lab if n in PC]
    if not common:
        raise SystemExit("labels and cache share no slide identifier")
    C = len(set(lab[n] for n in common))
    ANCH = anchor_pool(PC)

    if not args.quiet:
        print("cohort %s | %d slides in cache, %d labelled, %d classes | patch dim %d"
              % (args.cohort, len(PC), len(common), C, PC[common[0]].shape[1]))

    os.makedirs(args.out, exist_ok=True)
    rows = []
    for shot in shots:
        seeds = load_splits(args.splits, shot)
        if not args.quiet:
            print("\n%s  %d-shot  %d split seeds x %d folds = %d runs"
                  % ("=" * 78, shot, len(seeds), args.folds, len(seeds) * args.folds))
        n_done = 0
        for si, (sname, sp) in enumerate(seeds):
            for f in range(args.folds):
                if args.limit and n_done >= args.limit:
                    break
                res = evaluate_unit(sp, f, PC, CD, SUM, NP, ANCH, lab, C)
                if res is None:
                    if not args.quiet:
                        print("  seed %-12s fold %d  skipped (degenerate split)" % (sname, f))
                    continue
                n_done += 1
                rows.append(dict(cohort=args.cohort, shot=shot, seed=si, fold=f,
                                 acc=res["acc"], auc=res["auc"], f1=res["f1"],
                                 r=res["r"], T=res["T"], views=res["views"],
                                 n_test=res["n_test"], n_train=res["n_train"],
                                 pi=res["pi"]))
                if not args.quiet:
                    print("  seed %-12s fold %d  acc %6.2f  auc %6.2f  f1 %6.2f  "
                          "r=%d  T=%.2f  views=%s"
                          % (sname, f, res["acc"], res["auc"], res["f1"],
                             res["r"], res["T"], res["views"]))
            if args.limit and n_done >= args.limit:
                break

        got = [r for r in rows if r["shot"] == shot]
        if got:
            acc = np.array([r["acc"] for r in got])
            auc = np.array([r["auc"] for r in got])
            f1 = np.array([r["f1"] for r in got])
            print("%d-shot  n=%d  ACC %.2f +- %.2f  AUC %.2f +- %.2f  F1 %.2f +- %.2f  "
                  "mean r %.2f" % (shot, len(got), acc.mean(), acc.std(ddof=1) if len(got) > 1 else 0.0,
                                   auc.mean(), auc.std(ddof=1) if len(got) > 1 else 0.0,
                                   f1.mean(), f1.std(ddof=1) if len(got) > 1 else 0.0,
                                   np.mean([r["r"] for r in got])))

    if not rows:
        raise SystemExit("nothing evaluated")

    fields = ["cohort", "shot", "seed", "fold", "acc", "auc", "f1", "r", "T",
              "views", "n_test", "n_train", "pi"]
    dst = os.path.join(args.out, "results_%s.csv" % args.cohort)
    with open(dst, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: ("%.6f" % r[k]) if k in ("acc", "auc", "f1", "T") else r[k]
                        for k in fields})
    print("\nwrote %s (%d runs)" % (dst, len(rows)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
