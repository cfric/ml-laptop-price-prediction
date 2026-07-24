# Laptop Price Prediction — End-to-End ML Pipeline

[![CI](https://github.com/cfric/ml-laptop-price-prediction/actions/workflows/ci.yml/badge.svg)](https://github.com/cfric/ml-laptop-price-prediction/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.12-blue)
![MLflow](https://img.shields.io/badge/MLflow-2.19-orange)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115-green)
![Streamlit](https://img.shields.io/badge/Streamlit-1.41-red)
![Docker](https://img.shields.io/badge/Docker-Compose-2496ED)


This ML project is an end-to-end ML pipeline for laptop price prediction. The primary focus at this stage is on building a production-ready ML application. The implemented workflow starts with data preparation and ends with the deployment of an interactive laptop price prediction app.
The data collection step via web scraping has not yet been implemented but is planned for the future. Currently, synthetically generated laptop data is used for price prediction.

The ML workflow is structured as follows: First, laptop product specifications are collected or generated via web scraping (not yet implemented — synthetic data is currently used). The data is then preprocessed and four regression models (LinearRegression, RandomForest, XGBoost and LightGBM) 
are trained. For XGBoost and LightGBM algorithm a Optuna-Hyperparameter-Tuning is performed. Hyperparameter tuning for RandomForst is currently not implemented, will be realized in the future.
For LinearRegression there is no need to perform hyperparameter tuning, because coefficients are calculated analytically. The best-performing model is registered for use in the production environment. The entire workflow is documented using MLflow. A Streamlit dashboard for interactive price prediction is served via a FastAPI backend. In addition to price prediction, the dashboard uses SHAP to explain the influence of individual features on the model's output.


---

## Architecture
The ML workflow consists of 5 steps:
```
┌───────────────────────────────────────────────────────┐
│        Data Collection                                │
│  scraper.py  (Playwright) --> NOT YET implemented     │
│  generate_dataset.py                                  │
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
              │   Price Forecast + CI  │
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
make clean         # delete generated files (models, logs, MLflow data)
```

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

As mentioned in the introduction, synthetically generated laptop data is currently used for model training (real scraped data from online retailers is planned for the future). The dataset consists of 600 synthetic laptop records split 80/20 into training and test sets. The table below shows an overview of the trained models and their evaluation metrics:


| Model | R² | RMSE | MAE | MAPE | CV-R² |
|---|---|---|---|---|---|
| **LinearRegression** | **0.850** | **€123** | **€106** | **6.8 %** | 0.881 |
| LightGBM (Optuna) | 0.809 | €139 | €114 | 7.5 % | 0.832 |
| XGBoost (Optuna) | 0.772 | €152 | €123 | 7.9 % | 0.829 |
| RandomForest | 0.729 | €165 | €128 | 8.4 % | 0.828 |

> **Note:** LinearRegression leads because the synthetic dataset was intentionally generated with a linear relationship. With real scraped data, tree-based models (LightGBM, XGBoost) are expected to outperform it — MLflow tracking makes this comparison immediately reproducible after a data update.

The best model is automatically registered as `LaptopPriceModel@Production` in the MLflow Model Registry.

---

## Feature Engineering

`LaptopFeatureEngineer` is sklearn-compatible (`fit` / `transform`) and generates 19 features:

| Feature | Type | Description |
|---|---|---|
| `cpu_score` | Numeric | Regex-based CPU tier (i3 → 3.0 … M3 Pro → 9.0) |
| `gpu_score` | Numeric | GPU tier (integrated → 1.5 … RTX 4080 → 9.5) |
| `ram_gb` | Numeric | RAM in GB |
| `storage_gb` | Numeric | Storage capacity in GB |
| `display_inch` | Numeric | Display size in inches |
| `total_pixels` | Numeric | Width × height parsed from resolution string |
| `os_code` | Ordinal | Windows → 1, macOS → 2, Linux → 3, No OS → 0 |
| `is_ssd` | Binary | 1 if SSD, else 0 |
| `brand_*` | One-Hot | Top-10 brands (Apple, Lenovo, HP, Dell, …) |

---

## API Reference

### `POST /predict`

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "brand":        "Lenovo",
    "cpu":          "Intel Core i7-13700H",
    "gpu":          "NVIDIA RTX 4060",
    "ram_gb":       16,
    "storage_gb":   512,
    "storage_type": "SSD",
    "display_inch": 15.6,
    "resolution":   "1920x1080",
    "os":           "Windows 11 Home",
    "weight_kg":    1.8
  }'
```

**Response:**

```json
{
  "predicted_price": 1644.32,
  "confidence_interval": [1479.89, 1808.75],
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

**Synthetic data (default):**
```bash
python -m scraper.generate_dataset --n 600
```
Generates a realistic but artificially created dataset — sufficient for demonstrating the full pipeline.

**Web scraping:**

A web scraping process for collecting real laptop data has not yet been implemented.
It is planned to implement this in the future. It will also be executable via Makefile commands, as shown below:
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
│   ├── generate_dataset.py                     # Synthetic dataset generator
│   └── scraper.py --> NOT YET implemented      # notebooksbilliger.de, geizhals.de, etc.
├── data/
│   └── raw/
│       └── laptops_synthetic_2026-06-15.csv    # generated by generate_dataset.py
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
