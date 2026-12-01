import numpy as np
import pandas as pd

from src.train import compute_metrics, compute_slice_metrics


def test_compute_metrics_contains_primary_and_robust_error_metrics():
    metrics = compute_metrics(
        np.array([100.0, 200.0, 300.0]),
        np.array([110.0, 180.0, 330.0]),
    )

    assert metrics["mae"] == 20.0
    assert metrics["median_absolute_error"] == 20.0
    assert metrics["p90_absolute_error"] == 28.0
    assert metrics["rmse"] > metrics["mae"]


def test_compute_slice_metrics_reports_price_and_category_slices():
    frame = pd.DataFrame(
        {
            "company": ["Dell"] * 11 + ["Apple"] * 4,
            "type_name": ["Notebook"] * 15,
        }
    )
    y_true = np.array(
        [
            300.0,
            310.0,
            320.0,
            330.0,
            340.0,
            800.0,
            810.0,
            820.0,
            830.0,
            840.0,
            1600.0,
            1610.0,
            1620.0,
            1630.0,
            1640.0,
        ]
    )
    y_pred = y_true + 10.0

    metrics = compute_slice_metrics(frame, y_true, y_pred)

    assert metrics["slice_price_under_500_n"] == 5.0
    assert metrics["slice_price_500_1500_n"] == 5.0
    assert metrics["slice_price_over_1500_n"] == 5.0
    assert metrics["slice_type_name_notebook_mae"] == 10.0
    assert "slice_company_apple_mae" not in metrics
