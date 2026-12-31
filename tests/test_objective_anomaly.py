"""The Objective reports the share of anomaly scores lost to failures."""

import numpy as np
import pytest

pytest.importorskip("benchopt")

from benchmark_utils.adapters.base import BaseTSFMAdapter  # noqa: E402
from benchmark_utils.adapters.forecast_residual import (  # noqa: E402
    ForecastResidualAdapter,
)
from objective import Objective  # noqa: E402


class _Raising:
    def predict(self, x, prediction_length):
        raise RuntimeError("CUDA out of memory")


class _Constant(BaseTSFMAdapter):
    def predict(self, x):
        return np.zeros(len(x), dtype=np.float32)


def _objective():
    rng = np.random.default_rng(0)
    X_test = [rng.standard_normal((60, 1)).astype(np.float32) for _ in range(2)]
    y_test = [np.r_[np.zeros(50), np.ones(10)].astype(np.int32) for _ in range(2)]
    obj = Objective()
    obj.set_data(
        X_train=[x[:10] for x in X_test],
        y_train=None,
        X_test=X_test,
        y_test=y_test,
        task="anomaly_detection",
        metrics=["auc_roc"],
    )
    return obj


def test_failed_forecasts_are_reported():
    adapter = ForecastResidualAdapter(_Raising(), min_context=10)
    with pytest.warns(RuntimeWarning):
        result = _objective().evaluate_result(model=adapter)
    # 50 of the 60 steps of each series are scored, all of them failed.
    assert result["failed_step_ratio"] == pytest.approx(100 / 120)


def test_adapters_without_failures_report_nothing_new():
    result = _objective().evaluate_result(model=_Constant())
    assert "failed_step_ratio" not in result
    assert result["auc_roc"] == 0.5
