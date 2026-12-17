# TSRadar: notes for coding agents

TSRadar is a [benchopt](https://benchopt.github.io) benchmark of time series
foundation models (TSFMs) on four tasks: forecasting, classification,
anomaly detection and event detection. It backs a community position paper
on TSFM evaluation, so a fair comparison across models matters more than the
best score of any one model.

## First, the benchopt skill

The benchopt mechanics (Dataset / Solver / Objective classes, `requirements`,
`test_config`, runs, caching, Slurm, results) are covered by the
`using-benchopt` skill. Install it with `benchopt sync-skills` and read it
before editing a component or launching a run. Do not edit the synced copy.

This file and the skills below only cover what is specific to TSRadar.

## Layout

| Path | What |
|---|---|
| `objective.py` | The objective. Its module docstring is **the data contract**: what each task's `get_data` returns, with shapes. |
| `benchmark_utils/base_solver.py` | `BaseTSFMSolver`, the base of every model, and the default adapter of each task. |
| `benchmark_utils/adapters/` | Task adapters: linear probe, forecast residual, encoders and poolers. |
| `benchmark_utils/metrics.py` | Metrics, grouped per task (`FORECASTING_METRICS`, `CLASSIFICATION_METRICS`, `AD_METRICS`, `EVENT_METRICS`). |
| `benchmark_utils/leakage.py` | The leakage probe applied to every forecaster. |
| `datasets/`, `solvers/` | One file per dataset and per model. |
| `plots/`, `scripts/` | Figures (Elo, head-to-head, leaderboard, critical differences) and result importers. |
| `doc/adding_a_model.rst` | How to add a model, and which adapter each task uses. |

## Contracts to respect

- **Models implement capabilities, not tasks.** A solver subclasses
  `BaseTSFMSolver` and implements `forecast_batch`, `embed_batch` and/or
  `time_embed_batch`. `build_adapter` then picks the adapter for each task
  (see `doc/adding_a_model.rst`). Override `build_adapter` only when the
  model is itself the predictor (e.g. in-context learning on the training
  labels), and say why in the PR. Per-model adapter tricks make the
  comparison unfair.
- **No peeking at the future.** A forecaster receives full series and must
  only read `x[:cutoff]`. The objective probes every forecaster: a leaky
  model gets `leakage = 1` and every metric set to `+inf`.
- **`skip()` never loads data.** Datasets expose a `task` class attribute
  and, when they can, a `meta` property (e.g. `n_classes`) computed from
  their parameters alone. Solvers read them with `getattr(..., "meta", {})`
  and `.get`.
- **Dependencies live in `requirements`** of the class that needs them,
  imported at module top level, without `try/except`.

## Development loop

```bash
conda create -n tsfm python=3.13 && conda activate tsfm
pip install --group dev
benchopt install . -s <Solver> -d <Dataset> -y   # requirements of what you touch
python -m pytest                                  # unit and leakage tests
benchopt test . --skip-install                    # benchopt's design tests
pyright                                           # type checking
```

For a smoke run, use a `debug` dataset from `Objective.test_config` (e.g.
`benchopt run . -s <Solver> -d "Monash[debug=True]" -n 1`), then check that
the `leakage` column is 0.

## Working with the community

- Say what you work on before starting (Discord, or the todo of the paper's
  `CONTRIBUTING.md`), and open a **draft PR early**.
- Small PRs, one model, dataset or fix each. Titles start with `ENH`, `FIX`,
  `DOC`, `MNT` or `PERF`.
- A human reviews every PR: explain choices in the description, do not just
  paste agent output.
- Never commit results (`outputs/`, caches) or credentials.

## Skills in this repo

In `.agents/skills/` (also visible to Claude Code through `.claude/skills/`):

- `add-tsfm-model`: add a model as a solver.
- `add-tsradar-dataset`: add a dataset to one of the four tasks.
