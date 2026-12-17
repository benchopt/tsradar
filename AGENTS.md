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

## How TSRadar is organised

- **Tasks, datasets, models.** Each dataset serves one task. A dataset, or a
  suite of datasets such as Monash or UCR, is usually one axis of the radar,
  and models get an Elo score per axis. A new dataset is worth adding when
  it brings an axis the radar lacks (domain, modality, task, fresh data).
- **Generalist models first.** TSRadar mostly targets foundation models
  that can cope with many tasks. A model implements generic capabilities
  (forecast, embed a series, embed each time step), and the benchmark
  derives every task from them with the same adapters for all models. A
  model that only fits one task is welcome as a baseline, not as the norm.
- **Where to read.** `doc/adding_a_model.rst` and `doc/adding_a_dataset.rst`
  explain both sides; the module docstring of `objective.py` gives the
  exact data shapes; `benchmark_utils/base_solver.py` holds the default
  adapters.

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
- **`skip()` avoids loading data.** Datasets expose a `task` class attribute
  and, when they can, a `meta` property (e.g. `n_classes`) computed from
  their parameters alone. Solvers read them with `getattr(..., "meta", {})`
  and `.get`.
- **Dependencies live in `requirements`** of the class that needs them,
  with reasonable version bounds rather than exact pins, imported at
  module top level, without `try/except`.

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
