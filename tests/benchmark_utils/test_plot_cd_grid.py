import pandas as pd

from plots.plot_cd_grid import _get_objective_cols, discover_metrics


def test_only_scores_are_metrics():
    df = pd.DataFrame(
        {
            "solver_name": ["a", "b"],
            "objective_name": ["auc_roc", "auc_roc"],
            "objective_auc_roc": [0.9, 0.8],
            "objective_failed_step_ratio": [0.0, 0.2],
            "objective_predict_time": [1.0, 2.0],
        }
    )
    assert discover_metrics(df) == ["objective_auc_roc"]
    assert _get_objective_cols(df) == ["objective_auc_roc", "global"]
