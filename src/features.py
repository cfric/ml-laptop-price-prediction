"""Feature engineering for the prepared laptop price dataset.

The prepared CSV already contains the features used by the model. Numeric and
boolean columns are passed through; categorical columns are one-hot encoded.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import OneHotEncoder

PROCESSED_DIR = Path(__file__).parent.parent / "data" / "processed"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
PREPARED_DATA_PATH = PROCESSED_DIR / "laptop_price_features.csv"

TARGET_COLUMN = "Price_euros"
PRODUCT_FAMILY_FALLBACK = "Unbekannt/Sonstige"

NUMERIC_FEATURES = (
    "inches",
    "ram_gb",
    "cpu_speed_ghz",
    "display_pixels",
    "display_ppi",
    "storage_capacity_gb",
    "ssd_capacity_gb",
    "hdd_capacity_gb",
)
BOOLEAN_FEATURES = (
    "has_touchscreen",
    "has_ips",
    "has_retina",
    "has_dedicated_gpu",
)
CATEGORICAL_FEATURES = (
    "company",
    "type_name",
    "product_family",
    "cpu_family",
    "gpu_family",
    "operating_system",
    "storage_type",
    "resolution_class",
)
FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES + BOOLEAN_FEATURES


def validate_feature_columns(columns: pd.Index | list[str] | tuple[str, ...]) -> None:
    """Raise a clear error when a frame does not use the prepared schema."""
    missing = [column for column in FEATURE_COLUMNS if column not in columns]
    if missing:
        raise ValueError(f"Missing prepared feature columns: {missing}")


def _as_categorical_frame(data: pd.DataFrame) -> pd.DataFrame:
    categorical = data.loc[:, CATEGORICAL_FEATURES].copy()
    for column in CATEGORICAL_FEATURES:
        categorical[column] = categorical[column].fillna("Unbekannt/Sonstige").astype(str)
    return categorical


class LaptopFeatureEngineer(BaseEstimator, TransformerMixin):
    """Transform prepared laptop features into a numeric model matrix.

    ``OneHotEncoder`` is fitted on the training categories and ignores unseen
    categories at inference time. Product families use a dedicated fallback
    category so an unseen family is represented consistently rather than as an
    all-zero category.
    """

    def __init__(self) -> None:
        self.encoder_: OneHotEncoder | None = None
        self.feature_names_: list[str] = []
        self.product_family_categories_: list[str] = []

    def fit(self, X: pd.DataFrame, y: Any = None) -> LaptopFeatureEngineer:
        """Learn categorical levels from the training frame."""
        del y
        validate_feature_columns(X.columns)
        categorical = _as_categorical_frame(X)
        self.product_family_categories_ = []

        categories: list[list[str]] = []
        for column in CATEGORICAL_FEATURES:
            values = list(pd.unique(categorical[column]))
            if column == "product_family" and PRODUCT_FAMILY_FALLBACK not in values:
                values.append(PRODUCT_FAMILY_FALLBACK)
                self.product_family_categories_ = [str(value) for value in values]
            categories.append([str(value) for value in values])

        if not self.product_family_categories_:
            self.product_family_categories_ = categories[
                CATEGORICAL_FEATURES.index("product_family")
            ]

        self.encoder_ = OneHotEncoder(
            categories=categories,
            handle_unknown="ignore",
            sparse_output=False,
            dtype=float,
        )
        self.encoder_.fit(categorical)
        encoded_names = self.encoder_.get_feature_names_out(CATEGORICAL_FEATURES)
        self.feature_names_ = [
            *NUMERIC_FEATURES,
            *BOOLEAN_FEATURES,
            *encoded_names.tolist(),
        ]
        return self

    def transform(self, X: pd.DataFrame, y: Any = None) -> np.ndarray:
        """Transform prepared features using the fitted categorical schema."""
        del y
        validate_feature_columns(X.columns)
        if self.encoder_ is None:
            raise RuntimeError("LaptopFeatureEngineer must be fitted before transform().")

        numeric = X.loc[:, NUMERIC_FEATURES].to_numpy(dtype=float)
        boolean = X.loc[:, BOOLEAN_FEATURES].astype(float).to_numpy()
        categorical = _as_categorical_frame(X)
        known_families = set(self.product_family_categories_)
        categorical["product_family"] = categorical["product_family"].where(
            categorical["product_family"].isin(known_families),
            PRODUCT_FAMILY_FALLBACK,
        )
        encoded = self.encoder_.transform(categorical)
        return np.hstack([numeric, boolean, encoded])

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        """Return output names using the sklearn transformer convention."""
        del input_features
        if not self.feature_names_:
            raise RuntimeError("LaptopFeatureEngineer must be fitted first.")
        return np.asarray(self.feature_names_, dtype=object)

    def save_config(self, path: Path | None = None) -> None:
        """Persist the fitted schema for inspection and reproducibility."""
        if self.encoder_ is None:
            raise RuntimeError("LaptopFeatureEngineer must be fitted before save_config().")
        output_path = path or (PROCESSED_DIR / "feature_config.json")
        config = {
            "target": TARGET_COLUMN,
            "numeric_features": list(NUMERIC_FEATURES),
            "boolean_features": list(BOOLEAN_FEATURES),
            "categorical_features": list(CATEGORICAL_FEATURES),
            "feature_names": self.feature_names_,
            "categories": [category.tolist() for category in self.encoder_.categories_],
            "product_family_fallback": PRODUCT_FAMILY_FALLBACK,
        }
        output_path.write_text(json.dumps(config, indent=2), encoding="utf-8")

    @classmethod
    def load_config(cls, path: Path | None = None) -> LaptopFeatureEngineer:
        """Load a fitted categorical schema saved by :meth:`save_config`."""
        input_path = path or (PROCESSED_DIR / "feature_config.json")
        config = json.loads(input_path.read_text(encoding="utf-8"))
        engineer = cls()
        categories = config["categories"]
        engineer.encoder_ = OneHotEncoder(
            categories=categories,
            handle_unknown="ignore",
            sparse_output=False,
            dtype=float,
        )
        # Fitting on one valid row initializes the sklearn encoder state.
        engineer.encoder_.fit(
            pd.DataFrame(
                [[category[0] for category in categories]],
                columns=CATEGORICAL_FEATURES,
            )
        )
        engineer.feature_names_ = config["feature_names"]
        engineer.product_family_categories_ = categories[
            CATEGORICAL_FEATURES.index("product_family")
        ]
        return engineer
