"""Tests for the Moment solver wiring (no model load required)."""

from pathlib import Path

import pytest

pytest.importorskip("momentfm")

from benchopt.benchmark import Benchmark  # noqa: E402

(Solver,) = Benchmark(Path(__file__).parents[2]).check_solver_patterns(
    ["moment"], class_only=True
)


def test_supported_tasks():
    assert Solver.get_instance().supported_tasks == {"forecasting", "classification"}
