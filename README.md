# Laptop Price Prediction — End-to-End ML Pipeline

[![CI](https://github.com/cfric/ml-laptop-price-prediction/actions/workflows/ci.yml/badge.svg)](https://github.com/cfric/ml-laptop-price-prediction/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.12-blue)
![MLflow](https://img.shields.io/badge/MLflow-2.19-orange)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115-green)
![Streamlit](https://img.shields.io/badge/Streamlit-1.41-red)
![Docker](https://img.shields.io/badge/Docker-Compose-2496ED)


This ML project is an end-to-end ML pipeline for laptop price prediction. The workflow uses the prepared, versioned dataset `data/processed/laptop_price_features.csv` and ends with the deployment of an interactive laptop price prediction app.

The ML workflow is structured as follows: The prepared laptop features are one-hot encoded where categorical and passed through where numeric or boolean. Four regression models (LinearRegression, RandomForest, XGBoost and LightGBM)
are trained. For XGBoost and LightGBM algorithm a Optuna-Hyperparameter-Tuning is performed. Hyperparameter tuning for RandomForst is currently not implemented, will be realized in the future.
For LinearRegression there is no need to perform hyperparameter tuning, because coefficients are calculated analytically. The best-performing model is registered for use in the production environment. The entire workflow is documented using MLflow. A Streamlit dashboard for interactive price prediction is served via a FastAPI backend. In addition to price prediction, the dashboard uses SHAP to explain the influence of individual features on the model's output.


---

## Architecture
The ML workflow consists of 5 steps:
```
┌───────────────────────────────────────────────────────┐
│        Data Collection                                │
│  scraper.py  (Playwright) --> NOT YET implemented     │
│  laptop_price_features.csv                            │
└───────────────┬───────────────────────────────────────┘
                │
                ▼
┌───────────────────────────────────────────────┐
│              Feature Engineering              │
│  LaptopFeatureEngineer  (sklearn-compatible)  │
└──────────────────────┬────────────────────────┘
                       │
                       ▼
          ┌────────────────────────────┐
          │       MLflow Tracking      │
          │  LinearRegression           │
          │  RandomForest               │
          │  XGBoost  (Optuna-Tuned)   │
          │  LightGBM (Optuna-Tuned)   │
          └────────────┬───────────────┘
                       │  best model → @Production
                       ▼
     ┌─────────────────────────────────────────┐
     │           FastAPI Backend               │
     │  POST /predict · GET /models · /health  │
     │  SHAP Waterfall Plot (Base64)           │
     └─────────────────────┬───────────────────┘
                           │
                           ▼
              ┌────────────────────────┐
              │   Streamlit Frontend   │
              │   Price Forecast       │
              │   SHAP Analysis        │
              └────────────────────────┘
```

---

## Two Ways to Run the Project

This project can be started in two different ways. Both options are listed in the table below.

| | Option A — Makefile (local) | Option B — Docker |
|---|---|---|
| **Requires** | Python 3.12 installed | Docker installed |
| **Best for** | Development, fast iteration | Consistent environment, deployment |
| **Effort** | One-time setup required | Runs immediately, no Python setup |
| **Command** | `make setup && make train && make api` | `make docker-train && make docker-up` |

---

## Option A — Local Development with Makefile

> **What is a Makefile?**
> A Makefile is a file that stores shortcuts for frequently used commands.
> Instead of typing a long command, you just type `make <name>`. All available
> shortcuts can be displayed with `make help`.

### Step 1 — Check Prerequisites

Open a terminal and verify the required tools are installed:

```bash
python3 --version   # should output 3.12.x
git --version       # any version
make --version      # any version
```

> **Windows users:** `make` is not available by default on Windows.
> Install [Git Bash](https://gitforwindows.org/) or use WSL2 — all commands
> will then work identically.

### Step 2 — Clone the Repository

```bash
git clone https://github.com/cfric/ml-laptop-price-prediction.git
cd ml-laptop-price-prediction
```



### Step 3 — Set Up the Environment

```bash
make setup
```

This command automatically:
- Creates a Python virtual environment (`.venv/`) inside the project folder
- Installs all required Python packages from `requirements.txt`

### Step 4 — Train the Models

```bash
make train
```

Training takes **3–10 minutes** depending on your machine. During this time:
- 4 ML models are trained (LinearRegression, RandomForest, XGBoost, LightGBM)
- Optuna automatically optimises hyperparameters for XGBoost and LightGBM
- MLflow logs all experiments with metrics and plots
- The best model is saved as `pipeline.pkl`

You will see continuous progress output in the terminal:
```
2026-07-09 10:00:00  INFO     Training LinearRegression …
2026-07-09 10:00:02  INFO       LinearRegression      RMSE=123.1  R²=0.850
...
2026-07-09 10:08:00  INFO     Best model: LinearRegression  (R²=0.850)
2026-07-09 10:08:01  INFO     Pipeline saved → data/processed/pipeline.pkl
```

### Step 5 — Start the Services

The application consists of three independent services. Each requires its **own terminal window**.

**Terminal 1 — Start the API:**
```bash
make api
```
Wait until you see: `Application startup complete.`
The API is now available at: **http://localhost:8000**

**Terminal 2 — Start the frontend** *(open a new window)*:
```bash
make app
```
Wait until you see: `You can now view your Streamlit app in your browser.`
The dashboard is now available at: **http://localhost:8501**

**Terminal 3 — MLflow UI** *(optional, open a new window)*:
```bash
make mlflow
```
The experiment overview is available at: **http://localhost:5000**

### Step 6 — Open in the Browser

| Address | What you will see |
|---|---|
| http://localhost:8501 | Streamlit dashboard — enter laptop specs and predict the price |
| http://localhost:8000/docs | Automatic API documentation (Swagger UI) |
| http://localhost:5000 | MLflow — all training runs with metrics compared side by side |

### Stopping the Application

Press **Ctrl + C** in each terminal window to stop the respective service.

### All Makefile Commands

```bash
make help          # show all available commands
make setup         # set up environment (run once)
make train         # train all models
make api           # start FastAPI  →  http://localhost:8000
make app           # start Streamlit  →  http://localhost:8501
make mlflow        # start MLflow UI  →  http://localhost:5000
make test          # run test suite
make lint          # run Ruff lint and format checks
make typecheck     # run Mypy
make clean         # delete generated files (models, logs, MLflow data)
```

### Notebook Pipeline

The reproducible end-to-end pipeline is available at
`notebooks/laptop_price_pipeline.py`. It uses `# %%` cells and can be run
cell by cell in VS Code with the Jupyter extension. It covers CSV loading and
validation, EDA plots, the data split, Optuna, all four models, MLflow,
SHAP, diagnostics, and saving/registering the best model.

Optionally convert it to a regular `.ipynb` file with Jupytext:

```bash
jupytext --to notebook notebooks/laptop_price_pipeline.py
```

The complete function reference for the notebook pipeline is available in
`docs/NOTEBOOK_PIPELINE.md`.

---

## Option B — Docker

> **What is Docker?**
> Docker packages the entire application — including Python, all packages and
> configuration — into isolated containers. These run identically on any
> machine, regardless of the installed operating system or Python version.
> You do **not need Python** installed on your machine for this option.

### Step 1 — Check Prerequisites

```bash
docker --version           # should output a version number
docker compose version     # should output a version number
```

### Step 2 — Clone the Repository

```bash
git clone https://github.com/cfric/ml-laptop-price-prediction.git
cd ml-laptop-price-prediction
```

### Step 3 — Train the Models

This step must be run **once before the first start**. It trains all ML models inside a Docker container and saves the finished models to `data/processed/` on your machine.

```bash
make docker-train
```

What happens in the background:
1. Docker builds the image (downloads dependencies — takes 2–5 minutes the first time)
2. A container starts and runs the training (3–10 minutes)
3. The trained models (`pipeline.pkl` etc.) are saved to `./data/processed/`
4. The container exits and is automatically removed (`--rm`)

You will see the same progress as with `make train`:
```
...
INFO     Best model: LinearRegression  (R²=0.850)
INFO     Pipeline saved → data/processed/pipeline.pkl
```

> **Important:** Wait until the command has fully finished and you see a
> command prompt again before continuing with Step 4.

### Step 4 — Start the Application

```bash
make docker-up
```

Docker now starts two containers simultaneously:
- **API container** — listens on port 8000
- **Streamlit container** — starts automatically once the API is ready

Wait until you see in the terminal:
```
api-1        | INFO:     Application startup complete.
streamlit-1  | You can now view your Streamlit app in your browser.
```

The first run takes slightly longer because Docker needs to build the image.

### Step 5 — Open in the Browser

| Address | What you will see |
|---|---|
| http://localhost:8501 | Streamlit dashboard — enter laptop specs and predict the price |
| http://localhost:8000/docs | Automatic API documentation (Swagger UI) |

### Stopping the Application

```bash
make docker-down
```

Or press **Ctrl + C** in the terminal, then run:

```bash
make docker-down
```

### Retraining the Models

If you have replaced the dataset or changed the code and need fresh models:

```bash
# Step 1 — Delete old models and retrain
make docker-train

# Step 2 — Restart the application
make docker-down
make docker-up
```

### All Docker Commands

```bash
make docker-train   # train models inside Docker (required before first start)
make docker-up      # start API + Streamlit
make docker-down    # stop everything
```

---

## Troubleshooting

### `make: command not found`
`make` is not installed. On Ubuntu/Debian:
```bash
sudo apt-get install build-essential
```
On Windows: install [Git Bash](https://gitforwindows.org/).

### `docker compose version` fails
The Docker Compose plugin is missing:
```bash
sudo apt-get update && sudo apt-get install -y docker-compose-plugin
```

### API does not start — `Model artifacts not found`
The models have not been trained yet. Solution:
```bash
make train         # for Option A
# or
make docker-train  # for Option B
```

### Port already in use — `address already in use`
Another process is using port 8000 or 8501. Check which one:
```bash
lsof -i :8000
lsof -i :8501
```
Stop that process or press **Ctrl + C** in the relevant terminal to stop the service.

---

## Model Results

The prepared dataset is used for model training and split 80/20 into training and test sets. The table below shows an overview of the trained models and their evaluation metrics:


| Model | R² | RMSE | MAE | MAPE | CV-R² |
|---|---|---|---|---|---|
| **LinearRegression** | **0.850** | **€123** | **€106** | **6.8 %** | 0.881 |
| LightGBM (Optuna) | 0.809 | €139 | €114 | 7.5 % | 0.832 |
| XGBoost (Optuna) | 0.772 | €152 | €123 | 7.9 % | 0.829 |
| RandomForest | 0.729 | €165 | €128 | 8.4 % | 0.828 |

> **Note:** The values in this table are historical example metrics. Run `python -m src.train` to reproduce metrics for the current prepared dataset.

The best model is automatically registered as `LaptopPriceModel@Production` in the MLflow Model Registry.

---

## Feature Engineering

`LaptopFeatureEngineer` is sklearn-compatible (`fit` / `transform`). Numeric and boolean prepared fields are passed through; categorical prepared fields use one-hot encoding with an explicit `Unbekannt/Sonstige` fallback for unknown product families. The complete decision record is in `docs/FEATURES_UND_ARCHITEKTUR.md`.

| Feature | Type | Description |
|---|---|---|
| `inches`, `ram_gb`, `cpu_speed_ghz` | Numeric | Size, memory and CPU speed from the prepared dataset |
| `display_pixels`, `display_ppi` | Numeric | Display resolution and pixel density |
| `storage_capacity_gb`, `ssd_capacity_gb`, `hdd_capacity_gb` | Numeric | Total and technology-specific storage capacities |
| `company`, `type_name`, `product_family` | One-Hot | Manufacturer, device type and model family |
| `cpu_family`, `gpu_family` | One-Hot | Processor and graphics classes |
| `operating_system`, `storage_type`, `resolution_class` | One-Hot | Platform, storage technology and display class |
| `has_touchscreen`, `has_ips`, `has_retina`, `has_dedicated_gpu` | Binary | Prepared hardware/display flags |

---

## API Reference

### `POST /predict`

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "inches": 15.6,
    "ram_gb": 16,
    "cpu_speed_ghz": 2.5,
    "display_pixels": 2073600,
    "display_ppi": 141.2,
    "storage_capacity_gb": 512,
    "ssd_capacity_gb": 512,
    "hdd_capacity_gb": 0,
    "company": "Dell",
    "type_name": "Notebook",
    "product_family": "Inspiron",
    "cpu_family": "Core i5",
    "gpu_family": "Integrated Intel",
    "operating_system": "Windows 10",
    "storage_type": "SSD",
    "resolution_class": "Full HD",
    "has_touchscreen": false,
    "has_ips": true,
    "has_retina": false,
    "has_dedicated_gpu": false
  }'
```

**Response:**

```json
{
  "predicted_price": 1644.32,
  "shap_values": {
    "cpu_score": 554.3,
    "gpu_score": 507.2,
    "ram_gb": 199.8
  },
  "base_value": 172.38,
  "shap_plot_base64": "iVBOR...",
  "feature_values": { "..." }
}
```

### All Endpoints

| Endpoint | Method | Description |
|---|---|---|
| `/predict` | POST | Price forecast + SHAP values + Waterfall plot |
| `/health` | GET | API health status |
| `/models` | GET | All MLflow runs with metrics |
| `/shap/summary` | GET | Global SHAP plots (Summary + Bar) |

Interactive documentation: [http://localhost:8000/docs](http://localhost:8000/docs)

---

## Data Collection

The project supports two approaches to data collection:

**Prepared data (default):**
The training command reads `data/processed/laptop_price_features.csv` by default. A web scraping process for collecting new data has not yet been implemented.
```bash
# Connectivity test
make scrape-check

# Run scraper
make scrape-fast   # fast: listing pages only
make scrape        # full: listing + detail pages
```


---

## Project Structure

```
projekt_01_preisvorhersage/
├── scraper/
│   └── config.py                               # Scraper configuration for future ingestion
├── data/
│   └── raw/
│       └── laptop_price_features.csv            # versioned prepared dataset
├── src/
│   ├── features.py        # LaptopFeatureEngineer
│   ├── train.py           # MLflow experiment (4 models + Optuna)
│   ├── predict.py         # Inference module
│   └── shap_analysis.py   # SHAP explainability (Base64 plots)
├── api/
│   └── main.py            # FastAPI backend
├── app/
│   └── streamlit_app.py   # Streamlit frontend
├── tests/                 # pytest (45 tests)
├── .github/workflows/     # GitHub Actions CI
├── Dockerfile
├── docker-compose.yml
├── Makefile
└── requirements.txt
```

---

## Tech Stack

| Layer | Technologies |
|---|---|
| Scraping | Playwright, playwright-stealth, BeautifulSoup4 |
| Data | pandas, numpy |
| ML | scikit-learn, XGBoost, LightGBM, Optuna |
| Tracking | MLflow (Experiment Tracking + Model Registry) |
| Explainability | SHAP |
| API | FastAPI, Pydantic, uvicorn |
| Frontend | Streamlit |
| Testing | pytest |
| Infra | Docker, Docker Compose, GitHub Actions |

---

## Next Steps
The following improvements are planned for future implementation:

1. Build a web scraper to collect laptop product specifications from notebooksbilliger.de, geizhals.de, mediamarkt.de, etc.
2. Extend the *LaptopFeatureEngineer* class to process scraped laptop data and data from Kaggle. Implement a Registry design pattern and a Factory design pattern.
3. Implement hyperparameter tuning (GridSearchCV) for the RandomForest model.
4. Improve the test suite: introduce parametrised tests (`@pytest.mark.parametrize`) to reduce repetition, add edge-case coverage in the feature engineer (e.g. `ram_gb=0`, empty DataFrame, unknown brands), add coverage reporting via `pytest --cov=src` in the CI pipeline, and fix the module-level `TestClient` instance in `test_api.py`.
---

## License

MIT License — see [LICENSE](LICENSE) for details.
