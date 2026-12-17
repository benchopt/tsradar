---
name: add-tsradar-dataset
description: Use when adding a dataset to TSRadar (forecasting, classification, anomaly detection or event detection), or when changing what a TSRadar dataset returns. Covers the per-task data contract, the task attribute and meta property read by solvers, metrics, downloads and testing. Read the using-benchopt skill too, for the generic Dataset rules.
---

# Add a dataset to TSRadar

A dataset is one file in `datasets/` with a `Dataset(BaseDataset)` class.
The shapes it must return for each task are in the docstring of
`objective.py`: read it before writing `get_data`.

## 1. Check the source

- Licence: the data must be redistributable or downloadable by anyone.
  Note the licence in the PR.
- Does it add something the suites lack (a domain, a modality, a task)?
  Say so in the PR: the paper argues for diversity, not volume.
- Fresh data matters for forecasting: series published after the models'
  training cut-offs are the cleanest answer to leakage.

## 2. Start from the closest dataset

| Task | Example | Notes |
|---|---|---|
| forecasting | `datasets/monash.py`, `datasets/enedis.py` (covariates) | `cutoff_indexes`, `prediction_length`, `freq`, `covariates` |
| classification | `datasets/ucr.py`, `datasets/p2s.py` | `n_classes`; `meta` without loading |
| anomaly detection | `datasets/svdb.py`, `datasets/yahoo.py` | point-level labels, `y_train=None` |
| event detection | `datasets/mitdb.py` | boxes `(N, 2+K)`, `n_classes` |

## 3. Write the dataset

- `name`, `requirements`, `parameters`, and a `debug` parameter that loads
  a few series, so `Objective.test_config` stays fast.
- `task = "<task>"` as a **class attribute**: solvers read it in `skip()`
  before any data is loaded.
- If parameters alone tell `n_classes`, `multivariate`, ..., expose them in
  a `meta` property (see `datasets/ucr.py`). Leave out keys you do not
  know; never download the data to compute `meta`.
- `get_data` returns a dict with `X_train`, `y_train`, `X_test`, `y_test`,
  `task`, `metrics` and the task's extras, exactly as in the objective
  docstring. Series are `np.ndarray` of shape `(T, C)`, even univariate.
- `metrics`: names from the task's group in `benchmark_utils/metrics.py`
  (e.g. `list(AD_METRICS.keys())`). A new metric goes in `metrics.py`, with
  its direction in `HIGHER_IS_BETTER` when higher is better, and a test.
- Downloads: reuse `benchmark_utils/download_hf.py` (Hugging Face) or
  `benchmark_utils/download_pooch.py` (URLs, cached with checksums). Use
  `prepare()` for heavy one-off preparation.
- Never let test labels into `X_train` or the training part of a split.

## 4. Test

```bash
benchopt install . -d <Name> -y
benchopt test . --skip-install
benchopt run . -d "<Name>[debug=True]" -s Naive -n 1
python -m pytest
```

- The `Naive` baseline must run on it (and `SeasonalNaive` on a
  forecasting dataset): they show the floor of the task.
- If the download is blocked or too slow on CI runners, add the dataset to
  `_CI_FLAKY_DATASETS` in `test_config.py`, and say so in the PR.
