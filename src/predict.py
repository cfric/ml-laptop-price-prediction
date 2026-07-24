"""
Prediction-Modul: loads pipeline.pkl and provides function predict().
"""

import logging
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.features import PROCESSED_DIR
from src.shap_analysis import SHAPAnalyzer

log = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def _load_pipeline():
    """Load pipeline.pkl (Feature Engineering + Model into one object)."""
    pipeline = joblib.load(PROCESSED_DIR / "pipeline.pkl")
    log.info("Loaded pipeline: %s", type(pipeline.named_steps["model"]).__name__)
    return pipeline


@lru_cache(maxsize=1)
def _load_quantile_models():
    """Load 10%/90%-Quantil-Pipelines (cached)."""
    q_low  = joblib.load(PROCESSED_DIR / "quantile_low.pkl")
    q_high = joblib.load(PROCESSED_DIR / "quantile_high.pkl")
    return q_low, q_high


def predict(specs: dict) -> dict:
    """
    specs: dict with raw laptop fields (brand, cpu, gpu, ram_gb, ...)
    Returns: {predicted_price, confidence_interval, shap_values, base_value,
              shap_plot_base64, feature_values}
    """
    pipeline = _load_pipeline()
    df = pd.DataFrame([specs])

    price = float(pipeline.predict(df)[0])

    # Konfidenzintervall via Quantile-Pipelines
    q_low, q_high = _load_quantile_models()
    ci_low  = round(float(q_low.predict(df)[0]),  2)
    ci_high = round(float(q_high.predict(df)[0]), 2)

    # Modell und Features aus Pipeline extrahieren
    model         = pipeline.named_steps["model"]
    feature_names = pipeline.named_steps["features"].feature_names_
    X             = pipeline.named_steps["features"].transform(df)

    # SHAP
    background = np.zeros((1, X.shape[1]))
    analyzer   = SHAPAnalyzer(model, feature_names, background)
    shap_result = analyzer.explain_single(X[0])
    waterfall   = analyzer.waterfall_plot_base64(X[0])

    return {
        "predicted_price":     round(price, 2),
        "confidence_interval": [ci_low, ci_high],
        "shap_values":         shap_result["shap_values"],
        "base_value":          shap_result["base_value"],
        "shap_plot_base64":    waterfall,
        "feature_values":      {
            name: round(float(val), 4)
            for name, val in zip(feature_names, X[0])
        },
    }
