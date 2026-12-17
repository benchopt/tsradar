---
name: add-tsradar-dataset
description: Use when adding a dataset to TSRadar (forecasting, classification, anomaly detection or event detection), or when changing what a TSRadar dataset returns. Covers where the data contract is documented, the task attribute and meta property read by solvers, duplicates with existing datasets, and testing. Read the using-benchopt skill too, for the generic Dataset rules.
---

# Add a dataset to TSRadar

`doc/adding_a_dataset.rst` is the reference: what a dataset defines, what
`get_data` returns for each task, downloads and tests. The exact shapes are
in the module docstring of `objective.py`. Read both before writing code;
this skill only adds the steps an agent tends to skip.

## 1. Before writing code

- Look for the data in the existing datasets first (`datasets/`, and the
  suites they load: GIFT-Eval, fev, Monash, UCR/UEA, TSB-UAD). Compare names,
  sources and a few series. Report overlaps in the PR instead of adding
  the same series twice.
- Find the licence. A redistributable source is preferable; note the
  licence in the PR either way.
- Write in the PR what the dataset adds (domain, modality, task, fresh
  data): one dataset is usually one axis of the radar.

## 2. Start from the closest dataset

`datasets/monash.py` or `enedis.py` (forecasting, with covariates),
`ucr.py` or `p2s.py` (classification), `svdb.py` or `yahoo.py` (anomaly
detection), `mitdb.py` (event detection).

## 3. Checks easy to miss

- `task` is a class attribute, and `meta` never loads the data: solvers
  read both in `skip()`.
- A `debug` parameter keeps the dataset fast in `Objective.test_config`.
- Series are `(T, C)` arrays even when univariate.
- No test label or post-cutoff target in the training part.

## 4. Test

```bash
benchopt install . -d <Name> -y
benchopt test . --skip-install
benchopt run . -d "<Name>[debug=True]" -s Naive -n 1
python -m pytest
```

`Naive` must run (and `SeasonalNaive` on forecasting). If the download is
blocked or slow on CI, add the dataset to `_CI_FLAKY_DATASETS` in
`test_config.py`.
