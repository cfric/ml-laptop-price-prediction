"""
MLflow Experiment: Train 4 models and compare.
Usage: python -m src.train [--data PATH] [--test-size 0.2] [--trials N]
"""

import argparse
import logging
import re
import warnings
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import numpy as np
import optuna
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    median_absolute_error,
    r2_score,
)
from sklearn.model_selection import cross_val_score, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor

from src.features import (
    PREPARED_DATA_PATH,
    PROCESSED_DIR,
    TARGET_COLUMN,
    LaptopFeatureEngineer,
    validate_feature_columns,
)
from src.shap_analysis import SHAPAnalyzer

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)
logging.getLogger("lightgbm").setLevel(logging.ERROR)
logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)-8s  %(message)s")
log = logging.getLogger(__name__)

EXPERIMENT_NAME = "laptop_price_prediction"
REGISTRY_NAME = "LaptopPriceModel"


# **********************************************************
#                  Metrics
# **********************************************************


def _mape(y_true, y_pred) -> float:
    mask = y_true != 0
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100)


def compute_metrics(y_true: Any, y_pred: Any) -> dict[str, float]:
    absolute_errors = np.abs(np.asarray(y_true) - np.asarray(y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    return {
        "rmse": float(rmse),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "median_absolute_error": float(median_absolute_error(y_true, y_pred)),
        "p90_absolute_error": float(np.percentile(absolute_errors, 90)),
        "r2": float(r2_score(y_true, y_pred)),
        "mape": _mape(np.array(y_true), np.array(y_pred)),
    }


def compute_slice_metrics(df: pd.DataFrame, y_true: Any, y_pred: Any) -> dict[str, float]:
    """Calculate MAE/RMSE and support for useful test-set slices."""
    y_true_array = np.asarray(y_true)
    y_pred_array = np.asarray(y_pred)
    slices: dict[str, np.ndarray] = {
        "price_under_500": y_true_array < 500,
        "price_500_1500": (y_true_array >= 500) & (y_true_array < 1500),
        "price_over_1500": y_true_array >= 1500,
    }
    for column in ("company", "type_name"):
        for value in sorted(df[column].dropna().astype(str).unique()):
            slug = re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")
            slices[f"{column}_{slug}"] = df[column].astype(str).eq(value).to_numpy()

    metrics: dict[str, float] = {}
    for name, mask in slices.items():
        if int(mask.sum()) < 5:
            continue
        metrics[f"slice_{name}_mae"] = float(
            mean_absolute_error(y_true_array[mask], y_pred_array[mask])
        )
        metrics[f"slice_{name}_rmse"] = float(
            np.sqrt(mean_squared_error(y_true_array[mask], y_pred_array[mask]))
        )
        metrics[f"slice_{name}_n"] = float(mask.sum())
        log.info(
            "Slice %-30s n=%d MAE=%.1f RMSE=%.1f",
            name,
            int(mask.sum()),
            metrics[f"slice_{name}_mae"],
            metrics[f"slice_{name}_rmse"],
        )
    return metrics


# **********************************************************
#                   Plots
# **********************************************************


def _feature_importance_plot(model, feature_names: list[str], run_name: str) -> str:
    path = str(PROCESSED_DIR / f"feat_importance_{run_name}.png")
    if hasattr(model, "feature_importances_"):
        imp = model.feature_importances_
    elif hasattr(model, "coef_"):
        imp = np.abs(model.coef_)
    else:
        return ""

    idx = np.argsort(imp)[::-1][:15]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh([feature_names[i] for i in idx][::-1], imp[idx][::-1], color="#3B82F6")
    ax.set_xlabel("Importance")
    ax.set_title(f"Feature Importance — {run_name}")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def _pred_vs_actual_plot(y_true, y_pred, run_name: str) -> str:
    path = str(PROCESSED_DIR / f"pred_vs_actual_{run_name}.png")
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(y_true, y_pred, alpha=0.4, color="#3B82F6", s=20)
    lims = [min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())]
    ax.plot(lims, lims, "r--", linewidth=1)
    ax.set_xlabel("Actual Price (€)")
    ax.set_ylabel("Predicted Price (€)")
    ax.set_title(f"Predicted vs. Actual — {run_name}")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


# **********************************************************
#                  Hyperparameter Tuning (Optuna)
# **********************************************************


def _tune_xgboost(df_train: pd.DataFrame, y_train, n_trials: int = 30) -> dict:
    def objective(trial):
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 200, 800),
            "max_depth": trial.suggest_int("max_depth", 3, 10),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
            "gamma": trial.suggest_float("gamma", 0.0, 1.0),
            "random_state": 42,
            "verbosity": 0,
        }
        pipeline = Pipeline(
            [
                ("features", LaptopFeatureEngineer()),
                ("model", XGBRegressor(**params)),
            ]
        )
        scores = cross_val_score(
            pipeline,
            df_train,
            y_train,
            cv=5,
            scoring="neg_mean_absolute_error",
            n_jobs=-1,
        )
        return float(-scores.mean())

    study = optuna.create_study(direction="minimize", study_name="xgboost_tuning")
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    log.info("XGBoost best CV-MAE=%.2f  params=%s", study.best_value, study.best_params)
    return study.best_params


def _tune_lightgbm(df_train: pd.DataFrame, y_train, n_trials: int = 30) -> dict:
    def objective(trial):
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 200, 800),
            "num_leaves": trial.suggest_int("num_leaves", 20, 150),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "min_child_samples": trial.suggest_int("min_child_samples", 5, 50),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-8, 10.0, log=True),
            "random_state": 42,
            "verbose": -1,
        }
        pipeline = Pipeline(
            [
                ("features", LaptopFeatureEngineer()),
                ("model", LGBMRegressor(**params)),
            ]
        )
        scores = cross_val_score(
            pipeline,
            df_train,
            y_train,
            cv=5,
            scoring="neg_mean_absolute_error",
            n_jobs=-1,
        )
        return float(-scores.mean())

    study = optuna.create_study(direction="minimize", study_name="lightgbm_tuning")
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    log.info("LightGBM best CV-MAE=%.2f  params=%s", study.best_value, study.best_params)
    return study.best_params


# **********************************************************
#                   Train Single Model
# **********************************************************


def train_model(
    pipeline: Pipeline,
    run_name: str,
    df_train: pd.DataFrame,
    df_test: pd.DataFrame,
    y_train,
    y_test,
    params: dict,
) -> tuple[dict, str, Pipeline]:
    with mlflow.start_run(run_name=run_name):
        pipeline.fit(df_train, y_train)
        y_pred = pipeline.predict(df_test)

        feature_names = pipeline.named_steps["features"].feature_names_
        model = pipeline.named_steps["model"]

        metrics = compute_metrics(y_test, y_pred)

        # Cross-validation (CV): fit the transformer separately in every fold.
        cv_scores = cross_validate(
            pipeline,
            df_train,
            y_train,
            cv=5,
            scoring={"r2": "r2", "mae": "neg_mean_absolute_error"},
        )
        cv_r2 = cv_scores["test_r2"]
        cv_mae = -cv_scores["test_mae"]
        metrics["cv_r2_mean"] = float(cv_r2.mean())
        metrics["cv_r2_std"] = float(cv_r2.std())
        metrics["cv_mae_mean"] = float(cv_mae.mean())
        metrics["cv_mae_std"] = float(cv_mae.std())

        # Log to MLflow
        mlflow.log_params({**params, "n_features": len(feature_names), "n_train": len(df_train)})
        mlflow.log_metrics(metrics)

        # Artefakte
        fi_path = _feature_importance_plot(model, feature_names, run_name)
        pa_path = _pred_vs_actual_plot(y_test, y_pred, run_name)
        if fi_path:
            mlflow.log_artifact(fi_path, "plots")
        if pa_path:
            mlflow.log_artifact(pa_path, "plots")

        # Gesamte Pipeline in MLflow speichern
        mlflow.sklearn.log_model(pipeline, artifact_path="model")
        active_run = mlflow.active_run()
        if active_run is None:
            raise RuntimeError("MLflow run was unexpectedly closed before model logging.")
        run_id = active_run.info.run_id

        log.info(
            "  %-22s  MAE=%.1f  RMSE=%.1f  R²=%.3f  MAPE=%.1f%%",
            run_name,
            metrics["mae"],
            metrics["rmse"],
            metrics["r2"],
            metrics["mape"],
        )
        return metrics, run_id, pipeline


# **********************************************************
#                 Main training loop
# **********************************************************


def run_experiment(data_path: Path, test_size: float = 0.2, n_trials: int = 30) -> str:
    # Load data
    df = pd.read_csv(data_path)
    log.info("Loaded %d rows from %s", len(df), data_path)

    # Drop rows without the target value
    validate_feature_columns(df.columns)
    df = df.dropna(subset=[TARGET_COLUMN])
    df = df[df[TARGET_COLUMN] > 100]  # sanity filter
    log.info("After cleaning: %d rows", len(df))

    y = df[TARGET_COLUMN].values

    # Split on raw DataFrame — NO Preprocessing-Leakage
    df_train, df_test, y_train, y_test = train_test_split(
        df, y, test_size=test_size, random_state=42
    )

    # Experiment setup
    mlflow.set_experiment(EXPERIMENT_NAME)
    log.info("MLflow experiment: %s", EXPERIMENT_NAME)

    # Optuna Tuning — runs on raw DataFrame with Pipeline-CV
    log.info("Starte Optuna-Tuning (%d Trials je Modell) …", n_trials)
    xgb_params = _tune_xgboost(df_train, y_train, n_trials=n_trials)
    lgbm_params = _tune_lightgbm(df_train, y_train, n_trials=n_trials)

    pipelines = [
        (
            Pipeline([("features", LaptopFeatureEngineer()), ("model", LinearRegression())]),
            "LinearRegression",
            {},
        ),
        (
            Pipeline(
                [
                    ("features", LaptopFeatureEngineer()),
                    (
                        "model",
                        RandomForestRegressor(
                            n_estimators=300, max_depth=None, random_state=42, n_jobs=-1
                        ),
                    ),
                ]
            ),
            "RandomForest",
            {"n_estimators": 300, "max_depth": "None"},
        ),
        (
            Pipeline(
                [("features", LaptopFeatureEngineer()), ("model", XGBRegressor(**xgb_params))]
            ),
            "XGBoost_Tuned",
            xgb_params,
        ),
        (
            Pipeline(
                [("features", LaptopFeatureEngineer()), ("model", LGBMRegressor(**lgbm_params))]
            ),
            "LightGBM_Tuned",
            lgbm_params,
        ),
    ]

    results: list[tuple[str, dict, str, Pipeline]] = []
    for pipeline, name, params in pipelines:
        log.info("Training %s …", name)
        metrics, run_id, fitted_pipeline = train_model(
            pipeline,
            name,
            df_train,
            df_test,
            y_train,
            y_test,
            params,
        )
        results.append((name, metrics, run_id, fitted_pipeline))

    # Best model → MLflow Registry
    best = min(results, key=lambda r: r[1]["cv_mae_mean"])
    best_name, best_metrics, best_run_id, best_pipeline = best
    log.info(
        "Best model by CV-MAE: %s  (CV-MAE=%.1f €  Test-MAE=%.1f €  R²=%.3f)",
        best_name,
        best_metrics["cv_mae_mean"],
        best_metrics["mae"],
        best_metrics["r2"],
    )

    best_predictions = best_pipeline.predict(df_test)
    slice_metrics = compute_slice_metrics(df_test, y_test, best_predictions)

    model_uri = f"runs:/{best_run_id}/model"
    mv = mlflow.register_model(model_uri=model_uri, name=REGISTRY_NAME)
    client = mlflow.tracking.MlflowClient()
    client.set_registered_model_alias(REGISTRY_NAME, "Production", mv.version)
    log.info("Registered %s v%s as '%s@Production'", REGISTRY_NAME, mv.version, REGISTRY_NAME)

    # Store the complete pipeline in a single artifact to prevent mismatches between the preprocessing transformer and the trained model
    joblib.dump(best_pipeline, PROCESSED_DIR / "pipeline.pkl")
    log.info("Pipeline saved → %s/pipeline.pkl", PROCESSED_DIR)

    # feature_config.json for debugging
    best_pipeline.named_steps["features"].save_config()

    # SHAP summary- und bar-plot for training data
    log.info("Generiere SHAP Summary-Plots …")
    model = best_pipeline.named_steps["model"]
    feature_names = best_pipeline.named_steps["features"].feature_names_
    X_train_t = best_pipeline.named_steps["features"].transform(df_train)
    background = X_train_t[:50]
    analyzer = SHAPAnalyzer(model, feature_names, background)

    summary_b64 = analyzer.summary_plot_base64(X_train_t)
    bar_b64 = analyzer.bar_plot_base64(X_train_t)

    summary_path = str(PROCESSED_DIR / "shap_summary.png")
    bar_path = str(PROCESSED_DIR / "shap_bar.png")

    import base64

    with open(summary_path, "wb") as f:
        f.write(base64.b64decode(summary_b64))
    with open(bar_path, "wb") as f:
        f.write(base64.b64decode(bar_b64))

    with mlflow.start_run(run_id=best_run_id):
        mlflow.log_metrics(slice_metrics)
        mlflow.log_artifact(summary_path, "shap")
        mlflow.log_artifact(bar_path, "shap")
    log.info("SHAP-Plots gespeichert → %s", PROCESSED_DIR)

    return best_run_id


# **********************************************************
#                          CLI
# **********************************************************


def main():
    parser = argparse.ArgumentParser(description="Train laptop price models with MLflow")
    parser.add_argument(
        "--data",
        type=str,
        default=str(PREPARED_DATA_PATH),
        help="Path to prepared feature CSV (default: data/processed/laptop_price_features.csv)",
    )
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument(
        "--trials", type=int, default=30, help="Anzahl Optuna-Trials je Modell (default: 30)"
    )
    args = parser.parse_args()

    data_path = Path(args.data)

    run_experiment(data_path, test_size=args.test_size, n_trials=args.trials)


if __name__ == "__main__":
    main()
