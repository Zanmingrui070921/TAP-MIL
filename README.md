# TAP-MIL

Reference code for **Transductive Adjusted-Prior MIL**, a few-shot whole-slide image
classifier that treats the test-time class distribution as a quantity to be estimated
rather than assumed uniform.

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
upstream and everything runs on a CPU. The main table takes minutes per cohort.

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

These are the three TAP-MIL rows of the main table. `--limit 1` checks a single unit
in about ten seconds.

The other two cohorts take the same command with their own `--cache / --labels /
--splits`. Their split directories are included; the feature caches are not.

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

The caches behind the paper were built like this: a slide enters at 20x magnification
(one pixel is 0.5 um), is cut into 512 px squares with no overlap, tissue is detected
with the CLAM protocol (Otsu threshold on the saturation channel of an HSV thumbnail),
each surviving square is resampled to 448 px and encoded by CONCH v1; patches are
L2-normalised and at most 256 per slide are kept, drawn by a `crc32(slide name)`-seeded
subsample. The draw is a deterministic function of the slide name.

`P` and `C` must share the padding layout. `S` and `N` describe the **whole slide**,
not the subsample: they are the sum and count of every patch the encoder produced, so
`S / N` is the bag mean. Neither follows from `P` once a slide has more than `M` patches,
so `build_cache.py` computes both from the full feature matrix; this is what lets the
subsampled cache reproduce the numbers.

`build_cache.py` performs this step on CLAM `.h5` files (keys `features` and `coords`)
and writes the five arrays above:

```
python build_cache.py --h5 /data/TCGA-RCC/features/h5_files --out cache/RCC
```

It keeps the subsample rule, including the float32 summation of `S`, so a rebuilt cache
matches the published one array for array. Raw patches never enter the package.

**Labels** — a `.csv` with header `name,label`, `label` an integer in `[0, C-1]`.

**Splits** — `splits/<COHORT>/seed<k>/data_split_shot<K>.json` for K in 1, 4, 16. Each
json maps `train_{f}`, `val_{f}`, `test_{f}`, f = 0..4, to lists of slide identifiers.
Five seed directories per cohort give 25 runs per shot setting. On the two TCGA cohorts
the five seeds share one fixed five-fold partition and differ only in the support draw;
on UBC-OCEAN each seed holds its own partition.

| cohort | seed directories | slides | classes | validation size |
|---|---|---|---|---|
| TCGA-RCC | `seed0, seed7, seed13, seed21, seed29` | 894 | 3 | 179 |
| TCGA-NSCLC | `seed0, seed7, seed13, seed21, seed29` | 1053 | 2 | 221-223 |
| UBC-OCEAN | `seed7, seed13, seed21, seed29, seed42` | 527 | 5 | 85 |

On the two TCGA cohorts `seed0` holds the base partition the original layout calls
`libra`, and the other four reuse it. UBC-OCEAN ships no base partition, so each of its
five seeds holds a different partition, drawn once with the same generator. Its
directories sit under `splits/UBC/`.

## What is not here

* **Images and feature caches.** TCGA-RCC and TCGA-NSCLC come from the Genomic Data
  Commons, UBC-OCEAN from its publication's release. The caches are derived artefacts
  and are not redistributed; the recipe above rebuilds them.
* **The baselines.** Eighteen baselines, nineteen methods counting this one. Each is run
  from its own released code under our protocol (shared features and support draws).
* **The statistical analysis.** The paired fold-level tests, their multiplicity
  correction and the win/tie/loss scoreboard live in the paper's analysis scripts.
  Nothing here computes a p-value; `run.py` writes the per-run accuracy, AUC and F1 that
  such a test reads. One reading rule carries over: on 105-219 query slides accuracy moves
  in steps of 0.45 pp or more, so a difference of at most 0.1 pp means the same slides
  were classified correctly.

## Protocol in one paragraph

For each run the labelled validation split plays two roles: it supplies the class
proportions that estimate the prior, and it selects the temperature, the view subset (up
to four of seven aggregation operators, chosen greedily) and the number of EM rounds. The
query split is then scored once: a Sinkhorn assignment with the estimated column
marginal, after r rounds in which query pseudo-labels refine the class prototypes. No
query label enters any decision.

## Citation

The paper this code accompanies is under review. Until it appears, cite the repository:

> Zan, M. (2026). *TAP-MIL: reference code for transductive
> adjusted-prior MIL.* GitHub. https://github.com/Zanmingrui070921/TAP-MIL

## Licence

MIT, see `LICENSE`. The three cohorts keep their own terms; nothing here overrides them.
