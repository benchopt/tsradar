import pandas as pd

from plots.plot_cd_grid import _get_objective_cols, discover_metrics


def test_failed_step_ratio_is_not_a_metric():
    df = pd.DataFrame(
        {
            "solver_name": ["a", "b"],
            "objective_name": ["auc_roc", "auc_roc"],
            "objective_auc_roc": [0.9, 0.8],
            "objective_failed_step_ratio": [0.0, 0.2],
        }
    )
    assert discover_metrics(df) == ["objective_auc_roc"]
    assert _get_objective_cols(df) == ["objective_auc_roc", "global"]
