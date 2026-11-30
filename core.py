"""TAP-MIL: method primitives. Pure numpy, no I/O.

Normalisation, entropic transport with a prescribed column marginal, metrics,
views and class prototypes, greedy view selection, EM refinement.
"""

import numpy as np


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
TGRID = [0.2, 0.3, 0.5, 0.7, 1.0, 1.5, 2.0, 3.0]     # temperature grid, units of std(S)
GRID = 6                                              # spatial grid per axis (6x6)
K_ANCH = 128                                          # anchors of the histogram view
VIEW_PATCH = ["pmean", "pmax", "pmed", "ptopk5", "ptopk10", "ptopk25", "ptopk50"]
VIEW_EXTRA = ["hist", "regmax", "regmean", "subspace"]     # need coordinates or a subspace
VIEW_ALL = ["bag"] + VIEW_PATCH + VIEW_EXTRA
CAND_MVTPE = ["ptopk5", "ptopk25", "pmean", "hist", "regmax", "regmean", "subspace"]
ROUNDS_MLE = 8          # M-steps; r = 0 skips the EM
MSTEP_MODES = ("mle", "soft", "soft_hist")
_METRICS_WARNED = False     # the missing-sklearn notice is printed once, not per run


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------
def unit(X):
    """Row-wise L2 normalisation; the 1e-9 floor keeps zero rows finite."""
    return X / (np.linalg.norm(X, axis=-1, keepdims=True) + 1e-9)


def zs(S):
    """Global z-score, not per column."""
    return (S - S.mean()) / max(S.std(), 1e-9)


# ---------------------------------------------------------------------------
# Entropic transport with a prescribed class marginal
# ---------------------------------------------------------------------------

def sinkhorn(S, prior, T, iters=60):
    """Entropic transport of `S` [N, C] to row sums 1/N and column sums `prior`.

    `prior` holds the class proportions and `T` is the temperature.
    """
    K = np.exp((S - S.max()) / max(T, 1e-9))
    r = np.ones(len(S)) / len(S)
    c = np.asarray(prior, dtype=np.float64)
    c = np.maximum(c, 1e-12)
    c = c / c.sum()
    for _ in range(iters):
        K = K * (r / (K.sum(1) + 1e-30))[:, None]
        K = K * (c / (K.sum(0) + 1e-30))[None, :]
    return K / (K.sum(1, keepdims=True) + 1e-30)


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def _row_norm(P):
    """Normalise rows to sum to one; a matrix already normalised is returned as is."""
    P = np.asarray(P, dtype=np.float64)
    if not np.allclose(P.sum(1), 1.0, atol=1e-6):
        Q = P - P.max(1, keepdims=True)
        E = np.exp(Q)
        P = E / np.maximum(E.sum(1, keepdims=True), 1e-30)
    return P


def _warn_missing_metrics(exc):
    """Report once, on stderr, why AUC and F1 come back as nan.

    scikit-learn is optional: ACC is computed without it, so a missing install
    still yields accuracies, and the notice is printed once rather than per run.
    """
    global _METRICS_WARNED
    if _METRICS_WARNED:
        return
    _METRICS_WARNED = True
    import sys
    sys.stderr.write("core: scikit-learn unavailable (%s); ACC is returned, "
                     "AUC and F1 are nan. Install it with `pip install scikit-learn`.\n" % exc)


def metrics3(y_true, P, C=None):
    """Return (acc %, auc %, macro-F1 %).

    `P` is [N, C] scores; rows that do not sum to one are softmaxed first.
    Binary cohorts rank the positive class (0.5 when only one class is present);
    multiclass cohorts are averaged one-vs-rest.

    AUC depends only on the cross-sample ranking, so a per-row rescaling changes
    it. The transport rescales each row, hence its AUC is not comparable with a
    baseline scoring the logits; `metrics_dual` restores that.
    """
    y_true = np.asarray(y_true)
    P = _row_norm(P)
    if C is None:
        C = P.shape[1]
    yp = P.argmax(1)
    acc = float((yp == y_true).mean())
    try:
        from sklearn.metrics import f1_score, roc_auc_score
        from sklearn.preprocessing import label_binarize
    except Exception as exc:
        _warn_missing_metrics(exc)
        return 100.0 * acc, float("nan"), float("nan")
    if C == 2:
        auc = 0.5 if len(np.unique(y_true)) < 2 else float(roc_auc_score(y_true, P[:, 1]))
        f1 = float(f1_score(y_true, yp, average="binary"))
    else:
        ytb = label_binarize(y_true, classes=list(range(C)))
        auc = float(roc_auc_score(ytb, P, multi_class="ovr"))
        f1 = float(f1_score(y_true, yp, average="macro"))
    return 100.0 * acc, 100.0 * auc, 100.0 * f1


def metrics_dual(y_true, P_acc, S_rank, C=None):
    """ACC and macro-F1 from `P_acc`, AUC from `S_rank`.

    ACC and F1 survive the per-row rescaling of the transport, AUC does not;
    passing the pre-transport scores as `S_rank` makes the AUC comparable with a
    baseline scoring the logits. `S_rank is P_acc` equals `metrics3`.
    """
    y_true = np.asarray(y_true)
    A = _row_norm(P_acc)
    R = _row_norm(S_rank)
    if C is None:
        C = A.shape[1]
    yp = A.argmax(1)
    acc = float((yp == y_true).mean())
    try:
        from sklearn.metrics import f1_score, roc_auc_score
        from sklearn.preprocessing import label_binarize
    except Exception as exc:
        _warn_missing_metrics(exc)
        return 100.0 * acc, float("nan"), float("nan")
    if C == 2:
        auc = 0.5 if len(np.unique(y_true)) < 2 else float(roc_auc_score(y_true, R[:, 1]))
        f1 = float(f1_score(y_true, yp, average="binary"))
    else:
        ytb = label_binarize(y_true, classes=list(range(C)))
        auc = float(roc_auc_score(ytb, R, multi_class="ovr"))
        f1 = float(f1_score(y_true, yp, average="macro"))
    return 100.0 * acc, 100.0 * auc, 100.0 * f1


# ---------------------------------------------------------------------------
# Views and class prototypes
# ---------------------------------------------------------------------------
class Views:
    """View construction and scoring for one cohort.

    center=True subtracts the mean over train + val + query and renormalises,
    which is the domain correction. Normalise before centring, not after; the
    reverse order flattens the few-patch slides.
    """

    def __init__(self, PC, CD, SUM, NP, ANCH, union, center=True):
        self.CD, self.NP = CD, NP
        self.mask = {n: ((CD[n][:, 0] != 0) | (CD[n][:, 1] != 0)) for n in PC}
        B = {n: unit(SUM[n][None] / max(NP[n], 1))[0] for n in PC}       # whole-slide mean
        P_ = {n: unit(PC[n][self.mask[n]]) for n in PC}                  # padded rows dropped
        mb = np.stack([B[n] for n in union]).mean(0)
        mp = np.stack([P_[n].mean(0) for n in union]).mean(0)
        # Uncentred features, used by the zero-shot text view. References, no copy.
        self.Fb_raw, self.Fp_raw = B, P_
        if center:
            self.Fb = {n: unit((B[n] - mb)[None])[0] for n in PC}
            self.Fp = {n: unit(P_[n] - mp) for n in PC}
            self.mu_b, self.mu_p = mb, mp
        else:
            self.Fb, self.Fp = B, P_
            self.mu_b, self.mu_p = np.zeros_like(mb), np.zeros_like(mp)
        self.ANCH = unit(ANCH)

    # ---------- prototypes (support labels only) ----------
    def prot_bag(self, tr, lab, C):
        try:
            return unit(np.stack([unit(np.stack([self.Fb[n] for n in tr if lab[n] == c]
                                           ).mean(0)[None])[0] for c in range(C)]))
        except Exception:
            return None

    def prot_patch(self, tr, lab, C):
        try:
            pr = []
            for c in range(C):
                acc = np.zeros(self.Fp[tr[0]].shape[1])
                k = 0
                for n in tr:
                    if lab[n] == c:
                        acc = acc + self.Fp[n].mean(0)
                        k += 1
                if k == 0:
                    return None
                pr.append(unit(acc[None] / k)[0])
            return unit(np.stack(pr))
        except Exception:
            return None

    def prot_hist(self, tr, lab, C):
        try:
            return unit(np.stack([unit(np.stack([self.hist(n) for n in tr if lab[n] == c]
                                               ).mean(0)[None])[0] for c in range(C)]))
        except Exception:
            return None

    def prot_sub(self, tr, lab, C):
        out = []
        for b in range(4):
            sl = slice(b * 128, (b + 1) * 128)
            out.append(unit(np.stack([unit(np.stack(
                [self.Fb[n][sl] for n in tr if lab[n] == c]).mean(0)[None])[0]
                for c in range(C)])))
        return out

    def prot_all(self, tr, lab, C, need=("bag", "patch", "hist", "sub")):
        """Build the requested prototypes; keys match what `score_all` expects."""
        pr = {}
        if "bag" in need:
            pr["bag"] = self.prot_bag(tr, lab, C)
        if "patch" in need:
            pr["patch"] = self.prot_patch(tr, lab, C)
        if "hist" in need:
            pr["hist"] = self.prot_hist(tr, lab, C)
        if "sub" in need:
            pr["sub"] = self.prot_sub(tr, lab, C)
        return pr

    # ---------- derived views ----------
    def hist(self, n):
        h = np.bincount((self.Fp[n] @ self.ANCH.T).argmax(1),
                        minlength=len(self.ANCH)).astype(np.float64)
        return h / max(h.sum(), 1)

    def regions(self, n):
        m = self.mask[n]
        C = self.CD[n][m].astype(np.float64)
        if len(C) < 4:
            return None
        lo = C.min(0)
        rg = np.maximum(C.max(0) - lo, 1)
        gx = np.clip(((C[:, 0] - lo[0]) / rg[0] * GRID).astype(int), 0, GRID - 1)
        gy = np.clip(((C[:, 1] - lo[1]) / rg[1] * GRID).astype(int), 0, GRID - 1)
        gid = gy * GRID + gx
        F = self.Fp[n]
        rs = [F[gid == g].mean(0) for g in range(GRID * GRID) if (gid == g).sum() >= 3]
        return unit(np.stack(rs)) if rs else None

    # ---------- scoring ----------
    def score(self, view, ns, pr):
        """Scores `[len(ns), C]` for a single view."""
        if view == "bag":
            return np.stack([self.Fb[n] for n in ns]) @ pr["bag"].T
        C = pr["bag"].shape[0]
        if view == "subspace":
            S = np.zeros((len(ns), len(pr["sub"])))
            acc = None
            for b in range(4):
                sl = slice(b * 128, (b + 1) * 128)
                Sb = np.stack([unit(self.Fb[n][sl][None])[0] for n in ns]) @ pr["sub"][b].T
                acc = zs(Sb) if acc is None else acc + zs(Sb)
            return acc / 4.0
        S = np.zeros((len(ns), C))
        if view in ("pmean", "pmax", "pmed") or view.startswith("ptopk"):
            for i, n in enumerate(ns):
                M = self.Fp[n] @ pr["patch"].T
                if view == "pmean":
                    S[i] = M.mean(0)
                elif view == "pmax":
                    S[i] = M.max(0)
                elif view == "pmed":
                    S[i] = np.median(M, axis=0)
                else:
                    k = int(view[5:])
                    kk = max(1, int(np.ceil(M.shape[0] * k / 100.0)))
                    S[i] = np.sort(M, axis=0)[-kk:].mean(0)
            return S
        if view == "hist":
            return np.stack([self.hist(n) for n in ns]) @ pr["hist"].T
        if view in ("regmax", "regmean"):
            for i, n in enumerate(ns):
                R = self.regions(n)
                M = (self.Fp[n] @ pr["patch"].T) if R is None else (R @ pr["patch"].T)
                S[i] = M.max(0) if M is not None and view == "regmax" else M.mean(0)
            return S
        if view == "text" and pr.get("text") is not None:
            W = np.asarray(pr["text"], dtype=np.float64)
            tk = int(pr.get("text_topk", 10))
            for i, n in enumerate(ns):
                M = self.Fp_raw[n] @ W
                kk = max(1, min(tk, M.shape[0]))
                S[i] = np.sort(M, axis=0)[-kk:].mean(0)
            return S
        raise KeyError("unknown view %r" % view)

    def score_all(self, ns, pr, views=None):
        """Score a batch for several views, each patch matrix multiplied once."""
        if views is None:
            views = [v for v in VIEW_ALL if (v == "bag" and "bag" in pr)
                     or (v in VIEW_PATCH and "patch" in pr)
                     or (v == "hist" and "hist" in pr)
                     or (v in ("regmax", "regmean") and "patch" in pr)
                     or (v == "subspace" and "sub" in pr)]
        views = list(views)
        out = {}
        if "bag" in views:
            out["bag"] = np.stack([self.Fb[n] for n in ns]) @ pr["bag"].T
        need_patch = [v for v in views if v in VIEW_PATCH or v in ("regmax", "regmean")]
        if need_patch and "patch" in pr:
            SM = [self.Fp[n] @ pr["patch"].T for n in ns]
            for v in views:
                if v == "pmean":
                    out[v] = np.stack([M.mean(0) for M in SM])
                elif v == "pmax":
                    out[v] = np.stack([M.max(0) for M in SM])
                elif v == "pmed":
                    out[v] = np.stack([np.median(M, axis=0) for M in SM])
                elif v.startswith("ptopk"):
                    k = int(v[5:])
                    arr = []
                    for M in SM:
                        kk = max(1, int(np.ceil(M.shape[0] * k / 100.0)))
                        arr.append(np.sort(M, axis=0)[-kk:].mean(0))
                    out[v] = np.stack(arr)
            for v in ("regmax", "regmean"):
                if v not in views:
                    continue
                arr = []
                for i, n in enumerate(ns):
                    R = self.regions(n)
                    M = SM[i] if R is None else (R @ pr["patch"].T)
                    arr.append(M.max(0) if v == "regmax" else M.mean(0))
                out[v] = np.stack(arr)
        if "hist" in views and "hist" in pr:
            out["hist"] = np.stack([self.hist(n) for n in ns]) @ pr["hist"].T
        if "subspace" in views and "sub" in pr:
            acc = None
            for b in range(4):
                sl = slice(b * 128, (b + 1) * 128)
                Sb = np.stack([unit(self.Fb[n][sl][None])[0] for n in ns]) @ pr["sub"][b].T
                acc = zs(Sb) if acc is None else acc + zs(Sb)
            out["subspace"] = acc / 4.0
        if "text" in views and pr.get("text") is not None:
            # Zero-shot text view: patch x text-prototype scores on the uncentred
            # features, averaged over the top-K patches. K is a count, not a
            # percentage (pr["text_topk"], default 10).
            W = np.asarray(pr["text"], dtype=np.float64)          # [512, C]
            tk = int(pr.get("text_topk", 10))
            arr = []
            for n in ns:
                M = self.Fp_raw[n] @ W                             # [n_patch, C]
                kk = max(1, min(tk, M.shape[0]))
                arr.append(np.sort(M, axis=0)[-kk:].mean(0))
            out["text"] = np.stack(arr)
        return out


# ---------------------------------------------------------------------------
# Mixing view scores
# ---------------------------------------------------------------------------

def needed_views(viewset, with_bag):
    """Views `score_all` must compute for `mix`.

    with_bag=True adds the bag. Without it the bag is still needed when the set
    is empty, because `mix` then returns the bag scores themselves.
    """
    v = list(viewset)
    if with_bag:
        return ["bag"] + v
    return v if v else ["bag"]


def mix(viewset, SC, with_bag):
    """Fuse view scores: mean of z-scores, `with_bag` deciding whether the bag enters.

    with_bag=False returns the raw bag scores when the set is empty, so `SC` must
    then contain "bag".
    """
    if with_bag:
        parts = [zs(SC["bag"])] + [zs(SC[v]) for v in viewset]
        return np.mean(parts, axis=0)
    if not viewset:
        if "bag" not in SC:
            raise KeyError("mix: empty view set and no 'bag' scores; pass "
                           "['bag'] + viewset to score_all (see needed_views)")
        return SC["bag"]
    return np.mean([zs(SC[v]) for v in viewset], axis=0)


def view_parts(viewset, SC, with_bag):
    """Raw score blocks in the order `mix` uses, before z-scoring."""
    if with_bag:
        return [SC["bag"]] + [SC[v] for v in viewset]
    return ([SC[v] for v in viewset] if viewset else [SC["bag"]])


def rank_cols(S):
    """Per-column average rank in [0, 1], ties averaged and divided by N-1."""
    S = np.asarray(S, dtype=np.float64)
    N, C = S.shape
    out = np.empty((N, C))
    for c in range(C):
        v = S[:, c]
        o = np.argsort(v, kind="mergesort")     # stable, so the result does not move
        r = np.empty(N)
        r[o] = np.arange(N, dtype=np.float64)
        vs = v[o]
        i = 0
        while i < N:                            # average rank within a tie
            j = i
            while j + 1 < N and vs[j + 1] == vs[i]:
                j += 1
            if j > i:
                r[o[i:j + 1]] = (i + j) / 2.0
            i = j + 1
        out[:, c] = r
    return out / max(N - 1, 1)


def mix_mode(viewset, SC, with_bag, mode="mean", weights=None):
    """Fusion family. `mode`:

      "mean" -> identical to `mix` (equal weights after z-scoring)
      "rank" -> equal weights after per-column rank normalisation
      "med"  -> element-wise median of the z-scored views
      "w"    -> z-scored views, weighted by `weights`
    """
    if mode == "mean":
        return mix(viewset, SC, with_bag)
    parts = view_parts(viewset, SC, with_bag)
    if mode == "rank":
        return np.mean([rank_cols(p) for p in parts], axis=0)
    if mode == "med":
        return np.median(np.stack([zs(p) for p in parts]), axis=0)
    if mode == "w":
        w = np.asarray(weights, dtype=np.float64).ravel()
        if len(w) != len(parts):
            raise ValueError("mix_mode('w'): %d weights for %d score blocks" % (len(w), len(parts)))
        s = float(np.abs(w).sum())
        w = w / s if s > 1e-30 else np.ones(len(w)) / len(w)
        return np.tensordot(w, np.stack([zs(p) for p in parts]), axes=(0, 0))
    raise KeyError("unknown fusion mode %r" % (mode,))


# ---------------------------------------------------------------------------
# Temperature on the validation split
# ---------------------------------------------------------------------------

def tune_temperature(Sv, pri, yva):
    """Temperature from the validation split; returns (T, val acc). T is in std(Sv)."""
    s = max(float(Sv.std()), 1e-9)
    bT, bA = s, -1.0
    for ts in TGRID:
        ac = float((sinkhorn(Sv, pri, s * ts).argmax(1) == yva).mean())
        if ac > bA:
            bA, bT = ac, s * ts
    return bT, bA


def hist_feats(V, ns):
    """Histogram features of a batch; no prototype involved, so the EM leaves them alone."""
    if not ns:
        return np.zeros((0, len(V.ANCH)))
    return np.stack([V.hist(n) for n in ns])


def _mstep_soft(V, te, prot, Pm, C, a_hist=0.0, Hq=None):
    """Soft M-step: the support prototype enters with weight one.

    bag: unit(pb[c] + sum_i w_i x_i / sum_i w_i); patch: the same, mixed 1/2.
    The histogram moves only when `a_hist > 0`; `sub` is carried over unchanged.
    """
    Xt = np.stack([V.Fb[n] for n in te])
    nw = []
    for c in range(C):
        w = Pm[:, c]
        nw.append(prot["bag"][c] if w.sum() <= 1e-12 else unit(
            (prot["bag"][c] + (Xt * w[:, None]).sum(0) / w.sum())[None])[0])
    pb = unit(np.stack(nw))
    npp = []
    for c in range(C):
        w = Pm[:, c]
        if w.sum() <= 1e-12:
            npp.append(prot["patch"][c])
            continue
        acc = np.zeros_like(prot["patch"][c])
        tot = 0.0
        for i, n in enumerate(te):
            acc = acc + w[i] * V.Fp[n].mean(0)
            tot += w[i]
        npp.append(unit((0.5 * prot["patch"][c] + 0.5 * acc / max(tot, 1e-9))[None])[0])
    pp = unit(np.stack(npp))
    ph = prot.get("hist")
    if a_hist > 0.0 and ph is not None and Hq is not None:
        nh = []
        for c in range(C):
            w = Pm[:, c]
            if w.sum() <= 1e-12:
                nh.append(ph[c])
                continue
            m = (Hq * w[:, None]).sum(0) / w.sum()
            nh.append(unit(((1.0 - a_hist) * ph[c] + a_hist * m)[None])[0])
        ph = np.stack(nh, axis=0)
    return {"bag": pb, "patch": pp, "hist": ph, "sub": prot.get("sub")}


def _mstep_mle(V, te, prot, Pm, C, tr, lab, Hq, Hs, labq=None):
    """Hard-count M-step: every slide votes once, support and query together.

    p[c] is the mean over the support slides of class c and the query slides
    assigned to c (`labq`, default `Pm.argmax(1)`). A count leaves no
    hyper-parameter, and unlike `_mstep_soft` the query enters as hard
    assignments rather than soft weights.
    """
    labq = Pm.argmax(1) if labq is None else labq
    Xt = np.stack([V.Fb[n] for n in te])
    sup_idx = [[j for j, n in enumerate(tr) if lab[n] == c] for c in range(C)]
    nw = []
    for c in range(C):
        acc = np.zeros(Xt.shape[1])
        k = 0
        for j in sup_idx[c]:
            acc = acc + V.Fb[tr[j]]
            k += 1
        for i in np.where(labq == c)[0]:
            acc = acc + Xt[i]
            k += 1
        nw.append(unit((acc / k)[None])[0] if k else prot["bag"][c])
    pb = unit(np.stack(nw))
    npp = []
    for c in range(C):
        acc = np.zeros_like(prot["patch"][c])
        k = 0
        for j in sup_idx[c]:
            acc = acc + V.Fp[tr[j]].mean(0)
            k += 1
        for i in np.where(labq == c)[0]:
            acc = acc + V.Fp[te[i]].mean(0)
            k += 1
        npp.append(unit((acc / k)[None])[0] if k else prot["patch"][c])
    pp = unit(np.stack(npp))
    ph = prot.get("hist")
    if ph is not None and Hs is not None and Hq is not None:
        nh = []
        for c in range(C):
            acc = np.zeros(ph.shape[1])
            k = 0
            for j in sup_idx[c]:
                acc = acc + Hs[j]
                k += 1
            for i in np.where(labq == c)[0]:
                acc = acc + Hq[i]
                k += 1
            nh.append(unit((acc / k)[None])[0] if k else ph[c])
        ph = np.stack(nh, axis=0)
    return {"bag": pb, "patch": pp, "hist": ph, "sub": prot.get("sub")}


def em_refine_mle(V, te, pri, bT, prot, viewset, with_bag, C, tr=None, lab=None,
                  rounds=ROUNDS_MLE, mstep="mle", va=None, yva=None, yte=None, curve=None,
                  mix_fn=None):
    """Run r = 0..rounds, r being the number of M-steps already applied.

    `rounds=k` therefore makes k+1 evaluations and k updates; `mstep="soft"`
    makes k evaluations and k-1 updates.

    `curve`, if given, collects one entry per round:
      curve["r"]  : [0..rounds]
      curve["te"] : test ACC, reported but never used to select
      curve["va"] : validation ACC, the selection criterion
      curve["P"] / curve["S"] : assignments and scores, so the chosen round can
                    be read back without recomputing it

    Returns (prot, Pm, S) of the last round.
    """
    if mstep not in MSTEP_MODES:
        raise ValueError("unknown mstep=%r (choose from %s)" % (mstep, ",".join(MSTEP_MODES)))
    if mstep == "mle" and (tr is None or lab is None):
        raise ValueError("mstep='mle' needs the support set tr and its labels lab")
    _mixf = mix if mix_fn is None else mix_fn
    has_hist = prot.get("hist") is not None
    Hs = hist_feats(V, tr) if (mstep == "mle" and has_hist) else None
    Hq = hist_feats(V, te) if (mstep != "soft" and has_hist) else None
    cur = {"bag": prot["bag"].copy(), "patch": prot["patch"].copy(),
           "hist": None if not has_hist else prot["hist"].copy(),
           "sub": prot.get("sub"),
           # Text prototypes are not estimated from samples, so they pass through
           # every round unchanged.
           "text": prot.get("text"), "text_topk": prot.get("text_topk", 10)}
    nv = needed_views(viewset, with_bag)
    if curve is not None:
        for _k in ("r", "te", "va", "P", "S"):
            curve.setdefault(_k, [])
    Pm, S = None, None
    for r in range(rounds + 1):
        SCt = V.score_all(te, cur, views=nv)
        _miss = [v for v in viewset if v not in SCt]
        if _miss:
            raise RuntimeError("score_all is missing views %s (needed %s, got %s)"
                               % (_miss, nv, list(SCt)))
        S = _mixf(viewset, SCt, with_bag)
        Pm = sinkhorn(S, pri, bT)
        if curve is not None:
            curve["r"].append(r)
            curve["te"].append(100.0 * float((Pm.argmax(1) == yte).mean())
                               if yte is not None else float("nan"))
            curve["P"].append(Pm)
            curve["S"].append(S)
            if va is not None and yva is not None:
                SCv = V.score_all(va, cur, views=nv)
                Sv = _mixf(viewset, SCv, with_bag)
                Pv = sinkhorn(Sv, pri, bT)
                curve["va"].append(100.0 * float((Pv.argmax(1) == yva).mean()))
        if r == rounds:
            break
        if mstep == "mle":
            cur = _mstep_mle(V, te, cur, Pm, C, tr, lab, Hq, Hs)
        else:
            cur = _mstep_soft(V, te, cur, Pm, C,
                              a_hist=(0.5 if mstep == "soft_hist" else 0.0), Hq=Hq)
        # Text prototypes are not estimated from samples; carry them over.
        if prot.get("text") is not None:
            cur["text"] = prot.get("text")
            cur["text_topk"] = prot.get("text_topk", 10)
    return cur, Pm, S


def pick_best_round(vals, tie="first"):
    """Index of the argmax of `vals`; `tie` decides a draw.

    tie="first" -> the smallest r (default)
    tie="last"  -> the largest r
    """
    if not vals:
        raise ValueError("empty curve")
    if tie not in ("first", "last"):
        raise ValueError("unknown tie=%r (choose 'first' or 'last')" % (tie,))
    best = 0
    for i in range(1, len(vals)):
        if vals[i] > vals[best] or (tie == "last" and vals[i] == vals[best]):
            best = i
    return best


def greedy_views(SCv, pri, yva, cand, with_bag, max_k=4):
    """Forward selection of the view subset on validation accuracy.

    `cand` is traversed in order and a candidate replaces the incumbent only on a
    strict improvement, so a tie keeps the earlier one on any platform.
    """
    chosen, best = [], -1.0
    for _ in range(max_k):
        bv, bs = None, -1.0
        for v in cand:                       # fixed order: this is the tie-break
            if v in chosen:
                continue
            Sv = mix(chosen + [v], SCv, with_bag)
            _, bb = tune_temperature(Sv, pri, yva)
            if bb > bs:                      # strict improvement only
                bs, bv = bb, v
        if bv is None or bs <= best:
            break
        chosen.append(bv)
        best = bs
    return chosen
