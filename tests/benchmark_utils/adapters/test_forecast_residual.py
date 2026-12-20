"""Tests for the forecast-residual anomaly detection adapter."""

import numpy as np
import pytest

from benchmark_utils.adapters.forecast_residual import ForecastResidualAdapter
from benchmark_utils.outputs import ForecastOutput


class _OracleForecaster:
    """Forecasts the true future, so every residual must be exactly zero.

    It cheats by reading past the cutoff, which is fine here: the test checks
    how the adapter turns forecasts into scores, not the forecaster.
    """

    def predict(self, x, prediction_length):
        (series,) = x.x
        (cutoffs,) = x.cutoff_indexes
        series = np.asarray(series, dtype=np.float32)
        if series.ndim == 1:
            # Like BaseTSFMSolver.forecast. Without it, a 1-D series would
            # raise here, the adapter would swallow the error and leave the
            # scores at 0, and the perfect-forecast test would pass for the
            # wrong reason.
            series = series[:, None]
        T, C = series.shape
        # Pad past the end: the adapter truncates the tail window itself.
        padded = np.concatenate(
            [series, np.zeros((prediction_length, C), dtype=np.float32)]
        )
        point = np.stack([padded[c : c + prediction_length] for c in cutoffs])
        return ForecastOutput(quantiles=[point[..., None]], quantile_levels=[0.5])


class _ConstantForecaster(_OracleForecaster):
    """Always forecasts zero."""

    def predict(self, x, prediction_length):
        out = super().predict(x, prediction_length)
        return ForecastOutput(
            quantiles=[np.zeros_like(q) for q in out.quantiles],
            quantile_levels=out.quantile_levels,
        )


@pytest.mark.parametrize("shape", ["1d", "2d"])
def test_perfect_forecast_scores_zero(shape):
    x = np.sin(np.arange(300, dtype=np.float32) / 7.0)
    if shape == "2d":
        x = x[:, None]

    scores = ForecastResidualAdapter(_OracleForecaster()).predict(x)

    assert scores.shape == (300,)
    np.testing.assert_array_equal(scores, 0.0)


@pytest.mark.parametrize("shape", ["1d", "2d"])
def test_score_is_the_absolute_residual_of_each_step(shape):
    # With a zero forecast, the residual at step t is |x[t]|: a 1-D series
    # must give the same scores as its (T, 1) version.
    x = np.linspace(-3.0, 5.0, 200, dtype=np.float32)
    if shape == "2d":
        x = x[:, None]
    adapter = ForecastResidualAdapter(_ConstantForecaster(), min_context=10)

    scores = adapter.predict(x)

    expected = np.abs(np.ravel(x))
    expected[:10] = 0.0  # no score before min_context
    np.testing.assert_allclose(scores, expected, rtol=1e-6)


def test_score_averages_the_channels():
    x = np.stack(
        [np.full(100, 2.0, dtype=np.float32), np.full(100, -4.0, dtype=np.float32)],
        axis=1,
    )
    adapter = ForecastResidualAdapter(_ConstantForecaster(), min_context=10)

    scores = adapter.predict(x)

    np.testing.assert_allclose(scores[10:], 3.0)


class _FailingForecaster:
    """Raises on every horizon in ``fail_on`` (all horizons if None)."""

    def __init__(self, fail_on=None):
        self.fail_on = fail_on
        self.oracle = _OracleForecaster()

    def predict(self, x, prediction_length):
        if self.fail_on is None or prediction_length in self.fail_on:
            raise RuntimeError("CUDA out of memory")
        return self.oracle.predict(x, prediction_length)


def test_failed_forecasts_are_counted_and_reported():
    x = np.sin(np.arange(300, dtype=np.float32) / 7.0)
    adapter = ForecastResidualAdapter(_FailingForecaster(), min_context=10)

    with pytest.warns(RuntimeWarning, match="CUDA out of memory"):
        scores = adapter.predict(x)

    np.testing.assert_array_equal(scores, 0.0)
    assert adapter.n_failed_steps == 300 - 10  # every scored step


def test_partial_failure_counts_only_the_failed_steps():
    # min_context=10 with max_horizon=96: horizons 5, 7, 11, 16, 24, 36, 54,
    # 81, then 96 until the end. Fail only the first one (steps 10-14).
    x = np.sin(np.arange(300, dtype=np.float32) / 7.0)
    adapter = ForecastResidualAdapter(_FailingForecaster(fail_on={5}), min_context=10)

    with pytest.warns(RuntimeWarning):
        scores = adapter.predict(x)

    assert adapter.n_failed_steps == 5
    np.testing.assert_array_equal(scores, 0.0)  # the oracle is exact elsewhere
