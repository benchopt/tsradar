---
name: add-tsfm-model
description: Use when adding a time series foundation model (or a baseline) to TSRadar as a solver, or when changing which tasks a TSRadar solver supports or how it is adapted to a task. Covers BaseTSFMSolver, the forecast_batch / embed_batch / time_embed_batch capabilities, the default adapters, the leakage check and testing. Read the using-benchopt skill too, for the generic Solver rules.
---

# Add a model to TSRadar

A model is one file in `solvers/` whose `Solver` subclasses
`BaseTSFMSolver` (`benchmark_utils/base_solver.py`). Read
`doc/adding_a_model.rst` first: it describes the capabilities and the
adapter each task gets from them.

## 1. Decide what the model can do

Map the model's API onto the three capabilities. Implement every one the
model genuinely has, and nothing it would have to fake:

| The model can... | Implement | Gets tasks |
|---|---|---|
| forecast from a history | `forecast_batch` | forecasting, anomaly detection |
| embed a whole series in one vector | `embed_batch` | classification, anomaly detection, forecasting and event detection through fallbacks |
| embed each time step / patch | `time_embed_batch` | event detection, classification |

Preferred route per task, i.e. the first strategy `build_adapter` tries:

- **forecasting**: the model's own `forecast_batch`. Ridge regression on
  `embed_batch` is only a fallback.
- **classification**: linear probe on `embed_batch`, else on mean-pooled
  `time_embed_batch`.
- **anomaly detection**: forecast error from `forecast_batch`, else distance
  to the mean `embed_batch`.
- **event detection**: per-position logistic regression on
  `time_embed_batch`, else causal windows of `embed_batch`.

`supported_tasks` must list only tasks that `build_adapter` can serve with
the capabilities you implemented; otherwise it raises `NotImplementedError`.
If a fallback gives poor results for a model (e.g. a forecasting head that
was not pretrained), leave that task out of `supported_tasks` rather than
special-casing it.

## 2. Start from the closest solver

- Embedding-only classifier: `solvers/mantis.py`.
- Forecaster only: `solvers/tirex2.py`.
- Forecaster with per-step embeddings: `solvers/chronos2.py`,
  `solvers/timesfm.py`.
- Forecaster with series embeddings: `solvers/chronos.py`.
- Model that predicts by in-context learning on labels: `solvers/tabicl.py`
  and `solvers/tabpfn.py`, through `TabularFMSolver`
  (`benchmark_utils/tabular_fm.py`), which overrides `build_adapter`.
  `solvers/timee.py` is another `build_adapter` override.

## 3. Write the solver

- `name`, `requirements` (pip packages with reasonable bounds, e.g.
  `pip::chronos-forecasting>=3.0`, not exact pins), `parameters` (at least the
  checkpoint), and a small `test_config` if the default one is too heavy.
- `supported_tasks` and `model_id` are properties. `model_id` identifies the
  weights: the model is reloaded only when it changes, and kept across
  datasets.
- `load_model(device, dtype)` returns the model; it runs untimed in
  `set_objective`.
- Forecasters define `quantile_levels`; declare `inference_batch_size` as
  a parameter if the default of 128 windows per call runs out of GPU memory.
- Batch methods take a list of `torch.Tensor`, one per series, shape
  `(T, C)`, and return a list:
  - `forecast_batch(inputs, covariates, prediction_length)` → `(H, C, Q)`
    quantiles, at the levels of `quantile_levels`.
  - `embed_batch(inputs)` → `(D,)` each.
  - `time_embed_batch(inputs)` → `(T', D)` each.
- Handle the model's own constraints (context length, channel handling,
  NaN) inside the solver, not in the adapters.
- Need to skip some datasets? Override `skip()` reading
  `self.dataset_.task` and `getattr(self.dataset_, "meta", {})`, and end with
  `return super().skip()`. Avoid loading data in `skip()`: if a dataset
  lacks a `meta` key you need, add it to the dataset rather than loading.

Override `build_adapter` only when the model is the predictor itself, and
explain why in the PR: a custom adapter per model breaks the fair
comparison TSRadar is about.

## 4. Test

```bash
benchopt install . -s <Name> -y
benchopt test . --skip-install
benchopt run . -s <Name> -d "Monash[debug=True]" -n 1   # one debug dataset per supported task
python -m pytest
```

- Forecasters: check that the `leakage` column is `0`. A leaky model is
  disqualified (`leakage = 1`, metrics `+inf`): the model reads past
  `x[:cutoff]`, often through padding, normalisation or a context window
  computed on the full series.
- Add a test in `tests/solvers/` only for logic of your own (input
  preparation, custom skip), not for the model's outputs.
- Mention in the PR the tasks the model runs on, and anything unusual
  (licence, gated weights, API key, GPU memory).
