"""
FastAPI Backend — Laptop Price Prediction API
Endpoints: POST /predict  |  GET /health  |  GET /models
"""

from __future__ import annotations

import base64
import logging
from contextlib import asynccontextmanager
from logging.handlers import RotatingFileHandler
from pathlib import Path

import mlflow
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, ConfigDict, Field, model_validator

from src.predict import predict as _predict
from src.storage import validate_storage_configuration

# **********************************************************
#                   Logging Setup
# **********************************************************
_LOG_DIR = Path(__file__).parent.parent / "logs"
_LOG_DIR.mkdir(exist_ok=True)

_file_handler = RotatingFileHandler(
    _LOG_DIR / "api.log", maxBytes=5_000_000, backupCount=3, encoding="utf-8"
)
_file_handler.setFormatter(
    logging.Formatter("%(asctime)s | %(levelname)-8s | %(name)s | %(message)s")
)

log = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Configure file logging and verify all required model artifacts exist before the app starts."""
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    root.addHandler(_file_handler)
    log.info("File logging aktiv → %s", _LOG_DIR / "api.log")

    required = ["pipeline.pkl"]
    missing = [f for f in required if not (PROCESSED_DIR / f).exists()]
    if missing:
        log.error("Missing model artifacts: %s — run 'make train' first.", missing)
        raise RuntimeError(
            f"Model artifacts not found: {missing}. Run 'make train' before starting the API."
        )

    # Code vor yield → wird beim Start der Anwendung ausgeführt
    yield
    # Code nach yield → wird beim Herunterfahren ausgeführt.


PROCESSED_DIR = Path(__file__).parent.parent / "data" / "processed"


# **********************************************************
#                   FastAPI
# **********************************************************
app = FastAPI(
    title="Laptop Price Prediction API",
    description="Preisvorhersage für Laptops mit MLflow + SHAP Explainability",
    version="1.0.0",
    lifespan=lifespan,
)


app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ─── Request / Response schemas ───────────────────────────────────────────────


class LaptopSpecs(BaseModel):
    """Request schema using the prepared feature names directly."""

    model_config = ConfigDict(extra="forbid")

    inches: float = Field(..., examples=[15.6])
    ram_gb: float = Field(..., examples=[16])
    cpu_speed_ghz: float = Field(..., examples=[2.5])
    display_pixels: float = Field(..., examples=[2073600])
    display_ppi: float = Field(..., examples=[141.2])
    storage_capacity_gb: float = Field(..., examples=[512])
    ssd_capacity_gb: float = Field(..., examples=[512])
    hdd_capacity_gb: float = Field(..., examples=[0])
    company: str = Field(..., examples=["Dell"])
    type_name: str = Field(..., examples=["Notebook"])
    product_family: str = Field(..., examples=["Inspiron"])
    cpu_family: str = Field(..., examples=["Core i5"])
    gpu_family: str = Field(..., examples=["Integrated Intel"])
    operating_system: str = Field(..., examples=["Windows 10"])
    storage_type: str = Field(..., examples=["SSD/Flash"])
    resolution_class: str = Field(..., examples=["Full HD"])
    has_touchscreen: bool = Field(..., examples=[False])
    has_ips: bool = Field(..., examples=[True])
    has_retina: bool = Field(..., examples=[False])
    has_dedicated_gpu: bool = Field(..., examples=[False])

    @model_validator(mode="after")
    def validate_storage(self) -> LaptopSpecs:
        """Reject storage combinations that cannot occur in the training data."""
        validate_storage_configuration(
            self.storage_type,
            self.storage_capacity_gb,
            self.ssd_capacity_gb,
            self.hdd_capacity_gb,
        )
        return self


class PredictionResponse(BaseModel):
    """Response schema containing the predicted price and SHAP explainability data."""

    predicted_price: float
    shap_values: dict[str, float]
    base_value: float
    shap_plot_base64: str
    feature_values: dict[str, float]


class ModelInfo(BaseModel):
    """Schema representing a single MLflow training run with its metrics and status."""

    run_id: str
    run_name: str
    metrics: dict[str, float]
    status: str


# **********************************************************
#                   Endpoints
# **********************************************************
@app.get("/health")
def health():
    """Return API health status to confirm the service is running."""
    return {"status": "ok", "model": "LaptopPriceModel@Production"}


@app.post("/predict", response_model=PredictionResponse)
def predict(specs: LaptopSpecs):
    """Accept laptop specifications and return a price prediction with SHAP explanations."""
    try:
        result = _predict(specs.model_dump())
        return result
    except Exception as exc:
        log.exception("Prediction failed")
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/shap/summary")
def shap_summary():
    """Return the precomputed SHAP summary and bar plots as base64-encoded PNG strings."""
    summary_path = PROCESSED_DIR / "shap_summary.png"
    bar_path = PROCESSED_DIR / "shap_bar.png"

    if not summary_path.exists():
        raise HTTPException(
            status_code=404, detail="SHAP-Plots nicht gefunden. Training ausführen."
        )

    return {
        "summary_b64": base64.b64encode(summary_path.read_bytes()).decode(),
        "bar_b64": base64.b64encode(bar_path.read_bytes()).decode() if bar_path.exists() else "",
    }


@app.get("/models", response_model=list[ModelInfo])
def list_models():
    """Retrieve the top 10 MLflow training runs for the laptop price experiment, sorted by R² score."""
    try:
        client = mlflow.tracking.MlflowClient()
        experiment = client.get_experiment_by_name("laptop_price_prediction")
        if not experiment:
            return []

        runs = client.search_runs(
            experiment_ids=[experiment.experiment_id],
            order_by=["metrics.r2 DESC"],
            max_results=10,
        )
        return [
            ModelInfo(
                run_id=r.info.run_id,
                run_name=r.info.run_name or r.info.run_id[:8],
                metrics={k: round(v, 4) for k, v in r.data.metrics.items()},
                status=r.info.status,
            )
            for r in runs
        ]
    except Exception as exc:
        log.exception("Failed to list models")
        raise HTTPException(status_code=500, detail=str(exc)) from exc
