# TAP-MIL

Reference code for **Transductive Adjusted-Prior MIL**, a few-shot whole-slide image
classifier that treats the test-time class distribution as a quantity to be estimated
rather than assumed uniform.

This repository is deliberately small: it contains the method, the driver that
evaluates it, and the fold/support partitions used in the paper. It is the code behind
the numbers in the main table, and nothing else.

```
core.py          method primitives (numpy only, no I/O)
run.py           evaluation driver: cohort -> per-run acc / auc / f1
build_cache.py   pack CLAM feature files into the cache that run.py reads
splits/          fold and support-draw definitions for the three cohorts
```

## Install

```
pip install -r requirements.txt      # numpy, scikit-learn (metrics), h5py (build_cache only)
```

Python 3.9 or newer. No GPU and no deep-learning framework: features are frozen
upstream, and everything here runs on a CPU (the whole main table takes minutes per
cohort, not hours).

## Reproduce a cell of the main table

```
python run.py --cohort RCC \
    --cache   cache/RCC/patch_coords.npz \
    --labels  splits/RCC/labels.csv \
    --splits  splits/RCC \
    --shots 1,4,16 --out results
```

On TCGA-RCC this prints, for 25 runs per shot setting:

```
1-shot   ACC 91.16 +- 4.12   AUC 97.38 +- 1.94   F1 88.23 +- 7.05
4-shot   ACC 92.28 +- 2.48   AUC 97.96 +- 0.93   F1 90.45 +- 2.73
16-shot  ACC 93.98 +- 1.33   AUC 98.51 +- 0.47   F1 92.46 +- 1.57
```

which are the three TAP-MIL rows of the paper's main table, digit for digit. A single
unit can be checked in about ten seconds with `--limit 1`.

The other two cohorts take the same command with their own `--cache / --labels /
--splits`. Their split directories are included; the feature caches are not (see below).

## Inputs

**Feature cache** — one `.npz` per cohort with five arrays, one entry per slide and the
same row order in all of them:

| key | shape | meaning |
|---|---|---|
| `names` | `[N]` | slide identifier, the key used by the splits and the labels |
| `P` | `[N, M, d]` | patch embeddings; `M = 256`, `d = 512` for CONCH v1 |
| `C` | `[N, M, 2]` | patch coordinates in pixels, `(0, 0)` marks padding |
| `S` | `[N, d]` | sum of the raw patch embeddings of the slide |
| `N` | `[N]` | number of patches in the raw slide, before the subsample (`> M` is normal) |

The protocol that produced the caches behind the paper, so that a rebuild matches it:
a slide enters at 20x magnification (one pixel is 0.5 um), is cut into 512 px squares
with no overlap, tissue is detected with the CLAM protocol (Otsu threshold on the
saturation channel of an HSV thumbnail), each surviving square is resampled to 448 px
and encoded by CONCH v1; patches are L2-normalised, and at most 256 per slide are kept,
drawn by a `crc32(slide name)`-seeded subsample. The subsample is a deterministic
function of the slide name, so the cache carries no randomness of its own.

`P` and `C` must share the padding layout.

`S` and `N` describe the **whole slide**, not the subsample: they are the sum and the
count of every patch the encoder produced, so `S / N` is the bag mean. Neither follows
from `P` once a slide has more than `M` patches, which is the usual case; `build_cache.py`
must compute both from the full feature matrix, and the bag view is what makes the
subsampled cache reproduce the paper's numbers.

`build_cache.py` performs this step on CLAM `.h5` files (keys `features` and `coords`)
and writes the five arrays above:

```
python build_cache.py --h5 /data/TCGA-RCC/features/h5_files --out cache/RCC
```

It keeps the subsample rule, including the float32 summation of `S`, so a cache rebuilt
from the same features matches the one behind the paper array for array. Raw patches
never enter the package: the encoder runs upstream of it.

**Labels** — a `.csv` with header `name,label`, `label` an integer in `[0, C-1]`.

**Splits** — `splits/<COHORT>/seed<k>/data_split_shot<K>.json` for K in 1, 4, 16. Each
json maps `train_{f}`, `val_{f}`, `test_{f}`, f = 0..4, to lists of slide identifiers.
Five seed directories per cohort give 5 folds x 5 seeds = 25 runs per shot setting.

| cohort | seed directories | slides | classes | validation size |
|---|---|---|---|---|
| TCGA-RCC | `seed0, seed7, seed13, seed21, seed29` | 894 | 3 | 179 |
| TCGA-NSCLC | `seed0, seed7, seed13, seed21, seed29` | 1053 | 2 | 221-223 |
| UBC-OCEAN | `seed7, seed13, seed21, seed29, seed42` | 527 | 5 | 85 |

In each cohort `seed0` is the base partition the original layout calls `libra`, and the
other four were drawn once with the same generator; all five are fixed here so that the
numbers do not move. UBC-OCEAN has no base partition of its own, hence its five seeds.

## What is not here

* **Images and feature caches.** TCGA-RCC and TCGA-NSCLC are available from the
  Genomic Data Commons, UBC-OCEAN from the release accompanying its publication. The
  caches are derived artefacts of those images and are not redistributed; the recipe
  above rebuilds them.
* **The baselines.** Eighteen baselines are compared in the paper, nineteen methods
  counting this one; each baseline is run from its own released code under our protocol
  (shared features and support draws). They are not vendored here.
* **The statistical analysis.** Paired fold-level tests, their multiplicity
  correction and the win/tie/loss scoreboard live in the analysis scripts of the
  paper, not in this package. Nothing here computes a p-value: what `run.py` writes is
  the per-run accuracy, AUC and F1 that such a test is run on. One reading rule is
  worth stating, because it bounds what the discrete metric can express at all: on
  85-221 query slides accuracy moves in steps of 0.45 pp or more, so a difference of
  at most 0.1 pp means the same slides were classified correctly.

## Protocol in one paragraph

For each run, the labelled validation split plays two roles: it supplies the class
proportions that estimate the prior, and it is the split on which the temperature, the
view subset (up to four of seven aggregation operators, chosen greedily) and the number
of EM rounds are selected. The query split is then scored once: a Sinkhorn assignment
with the estimated column marginal, after r rounds in which the query pseudo-labels
refine the class prototypes. No query label enters any decision.

## Citation

The paper this code accompanies is under review. Until it appears, cite the repository:

> Zan, M. (2026). *TAP-MIL: reference code for transductive
> adjusted-prior MIL.* GitHub. https://github.com/zanmingrui/TAP-MIL

The entry above will be replaced by the journal reference on acceptance; a machine-readable
`CITATION.cff` will be added at the same time.

## Licence

MIT, see `LICENSE`. The three cohorts keep their own terms; nothing here overrides them.
