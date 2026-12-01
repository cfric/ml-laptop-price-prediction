import numpy as np
import pandas as pd
import pytest

from src.features import (
    BOOLEAN_FEATURES,
    CATEGORICAL_FEATURES,
    FEATURE_COLUMNS,
    NUMERIC_FEATURES,
    PRODUCT_FAMILY_FALLBACK,
    LaptopFeatureEngineer,
    validate_feature_columns,
)


class TestPreparedFeatureSchema:
    def test_prepared_csv_matches_schema(self):
        data = pd.read_csv("data/processed/laptop_price_features.csv")

        assert set(FEATURE_COLUMNS).issubset(data.columns)
        assert "Price_euros" in data.columns

    def test_schema_contains_only_selected_features(self):
        assert len(FEATURE_COLUMNS) == 20
        assert "weight_kg" not in FEATURE_COLUMNS
        assert "laptop_ID" not in FEATURE_COLUMNS
        assert "display_width_px" not in FEATURE_COLUMNS
        assert "has_ssd" not in FEATURE_COLUMNS

    def test_missing_feature_is_rejected(self, sample_dataframe):
        incomplete = sample_dataframe.drop(columns=["product_family"])
        with pytest.raises(ValueError, match="product_family"):
            validate_feature_columns(incomplete.columns)


class TestLaptopFeatureEngineer:
    def test_fit_transform_shape(self, sample_dataframe):
        engineer = LaptopFeatureEngineer()
        transformed = engineer.fit_transform(sample_dataframe)

        assert transformed.shape[0] == len(sample_dataframe)
        assert transformed.shape[1] == len(engineer.feature_names_)
        assert transformed.dtype == np.float64

    def test_numeric_and_boolean_features_are_present(self, sample_dataframe):
        engineer = LaptopFeatureEngineer().fit(sample_dataframe)

        assert engineer.feature_names_[: len(NUMERIC_FEATURES)] == list(NUMERIC_FEATURES)
        boolean_start = len(NUMERIC_FEATURES)
        assert engineer.feature_names_[
            boolean_start : boolean_start + len(BOOLEAN_FEATURES)
        ] == list(BOOLEAN_FEATURES)

    def test_categorical_features_are_one_hot_encoded(self, sample_dataframe):
        engineer = LaptopFeatureEngineer().fit(sample_dataframe)

        for column in CATEGORICAL_FEATURES:
            assert any(name.startswith(f"{column}_") for name in engineer.feature_names_)

    def test_unknown_product_family_uses_fallback(self, sample_dataframe):
        engineer = LaptopFeatureEngineer().fit(sample_dataframe)
        unknown = sample_dataframe.iloc[[0]].copy()
        unknown["product_family"] = "Not in training data"

        transformed = engineer.transform(unknown)
        fallback_index = engineer.feature_names_.index(f"product_family_{PRODUCT_FAMILY_FALLBACK}")

        assert transformed[0, fallback_index] == 1.0

    def test_unknown_non_product_category_is_ignored(self, sample_dataframe):
        engineer = LaptopFeatureEngineer().fit(sample_dataframe)
        unknown = sample_dataframe.iloc[[0]].copy()
        unknown["company"] = "Unknown company"

        transformed = engineer.transform(unknown)
        company_indices = [
            index
            for index, name in enumerate(engineer.feature_names_)
            if name.startswith("company_")
        ]
        assert transformed[0, company_indices].sum() == 0.0

    def test_transform_single_row(self, sample_dataframe):
        engineer = LaptopFeatureEngineer().fit(sample_dataframe)

        transformed = engineer.transform(sample_dataframe.iloc[[0]])

        assert transformed.shape == (1, len(engineer.feature_names_))

    def test_extra_columns_do_not_change_prepared_schema(self, sample_dataframe):
        with_extra = sample_dataframe.assign(laptop_ID=1, weight_kg=1.5)
        engineer = LaptopFeatureEngineer().fit(with_extra)

        assert "laptop_ID" not in engineer.feature_names_
        assert "weight_kg" not in engineer.feature_names_
