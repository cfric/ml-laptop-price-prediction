# Laptop-Preisvorhersage — End-to-End ML Pipeline

[![CI](https://github.com/cfric/ml-laptop-price-prediction/actions/workflows/ci.yml/badge.svg)](https://github.com/cfric/ml-laptop-price-prediction/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.12-blue)
![MLflow](https://img.shields.io/badge/MLflow-2.19-orange)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115-green)
![Streamlit](https://img.shields.io/badge/Streamlit-1.41-red)
![Docker](https://img.shields.io/badge/Docker-Compose-2496ED)


Das hier vorgestellte ML-Projekt ist eine End-to-End ML-Pipeline
zur Preisvorhersage von Laptops. Der Hauptfokus bei der Bearbeitung des 
Projektes liegt zum derzeitigen Zeitpunkt in der Umsetzung einer produktiv
nutzbaren ML-Anwendung. Der hier implementierte Workflow beginnt bei der Datenaufbereitung
und endet beim Deployment einer interaktiven Laptop-Preisvorhersage-App.
Die Pipeline verwendet die vorbereiteten und versionierten Daten aus
`data/processed/laptop_price_features.csv`.

Der ML-Workflow des Projekts ist wie folgt aufgebaut: Zuerst werden per
 die vorbereitete Feature-Datei `laptop_price_features.csv`
Laptop-Produktspezifikationen gesammelt bzw. erstellt. Danach werden die Daten aufbereitet
und vier Regeressionsmodelle trainiert. Das Modell mit der besten Performance wird
für den Einsatz in der Produktivumgebung registriert. Der gsamte Workflow wird mittels 
MLflow dokumentiert. Über einen FastAPI wird ein Streamlit-Dashboard zur Vorhersage von
zur produktiven Nutzung der ML-App bereitgestellt. Zusätzlich zur Preisvorhersage werden
in dem Dashboard mittels SHAP der Einfluss der unterschiedlichen Features zur MOdellantwort
erklärt.


---

## Architektur
Der ML-Workflow besteht aus 5 Schritten:
```
┌───────────────────────────────────────────────────────┐
│        Datenbeschaffung                               │
│  scraper.py  (Playwright) --> bisher NICHT umgesetzt  │
│  laptop_price_features.csv                            │
└───────────────┬───────────────────────────────────────┘
                │
                ▼
┌───────────────────────────────────────────────┐
│              Feature Engineering              │
│  LaptopFeatureEngineer  (sklearn-kompatibel)  │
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
                       │  bestes Modell → @Production
                       ▼
     ┌─────────────────────────────────────────┐
     │           FastAPI Backend               │
     │  POST /predict · GET /models · /health  │
     │  SHAP Waterfall-Plot (Base64)           │
     └─────────────────────┬───────────────────┘
                           │
                           ▼
              ┌────────────────────────┐
              │   Streamlit Frontend   │
              │   Preisprognose        │
              │   SHAP Analyse         │
              └────────────────────────┘
```

---

## Zwei Wege zum Starten

Dieses Projekt lässt sich auf zwei unerschiedliche Arten starten. Beide Varianten
sind in der nachfolgenden Tabelle aufgelistet. 

| | Variante A — Makefile (lokal) | Variante B — Docker |
|---|---|---|
| **Voraussetzung** | Python 3.12 installiert | Docker installiert |
| **Geeignet für** | Entwicklung, schnelle Iteration | Einheitliche Umgebung, Deployment |
| **Aufwand** | Einmalige Einrichtung nötig | Läuft sofort, ohne Python-Setup |
| **Befehl** | `make setup && make train && make api` | `make docker-train && make docker-up` |

---

## Variante A — Lokale Entwicklung mit Makefile

> **Was ist ein Makefile?**
> Ein Makefile ist eine Datei mit Abkürzungen für häufig verwendete Befehle.
> Statt eines langen Befehls tippst man nur `make <name>`. Alle verfügbaren
> Abkürzungen können `make help` angezeigt werden.

### Schritt 1 — Voraussetzungen prüfen

Öffne ein Terminal und prüfe, ob die nötigen Programme installiert sind:

```bash
python3 --version   # muss 3.12.x ausgeben
git --version       # beliebige Version
make --version      # beliebige Version
```

> **Windows-Nutzer:** `make` ist unter Windows nicht standardmäßig verfügbar.
> Installiere [Git Bash](https://gitforwindows.org/) oder nutze WSL2 — dann
> funktionieren alle Befehle identisch.

### Schritt 2 — Repository klonen

```bash
git clone https://github.com/cfric/ml-laptop-price-prediction.git
cd ml-laptop-price-prediction
```



### Schritt 3 — Umgebung einrichten

```bash
make setup
```

Dieser Befehl erledigt automatisch:
- Erstellt eine virtuelle Python-Umgebung (`.venv/`) im Projektordner
- Installiert alle benötigten Python-Pakete aus `requirements.txt`

### Schritt 4 — Modelle trainieren

```bash
make train
```

Das Training dauert je nach Rechner **3–10 Minuten**. In dieser Zeit:
- werden 4 ML-Modelle trainiert (LinearRegression, RandomForest, XGBoost, LightGBM)
- optimiert Optuna automatisch die Hyperparameter für XGBoost und LightGBM
- loggt MLflow alle Experimente mit Metriken und Diagrammen
- wird das beste Modell als `pipeline.pkl` gespeichert

Du siehst im Terminal laufend Fortschrittsausgaben wie:
```
2026-07-09 10:00:00  INFO     Training LinearRegression …
2026-07-09 10:00:02  INFO       LinearRegression      RMSE=123.1  R²=0.850
...
2026-07-09 10:08:00  INFO     Best model: LinearRegression  (R²=0.850)
2026-07-09 10:08:01  INFO     Pipeline saved → data/processed/pipeline.pkl
```

### Schritt 5 — Dienste starten

Die Anwendung besteht aus drei unabhängigen Diensten. Jeder benötigt ein **eigenes Terminal-Fenster**.

**Terminal 1 — API starten:**
```bash
make api
```
Warte bis du siehst: `Application startup complete.`
Die API ist jetzt erreichbar unter: **http://localhost:8000**

**Terminal 2 — Frontend starten** *(neues Fenster öffnen)*:
```bash
make app
```
Warte bis du siehst: `You can now view your Streamlit app in your browser.`
Das Dashboard ist jetzt erreichbar unter: **http://localhost:8501**

**Terminal 3 — MLflow UI** *(optional, neues Fenster öffnen)*:
```bash
make mlflow
```
Die Experiment-Übersicht ist erreichbar unter: **http://localhost:5000**

### Schritt 6 — Im Browser öffnen

| Adresse | Was du siehst |
|---|---|
| http://localhost:8501 | Streamlit-Dashboard — hier Laptop-Specs eingeben und Preis vorhersagen |
| http://localhost:8000/docs | Automatische API-Dokumentation (Swagger UI) |
| http://localhost:5000 | MLflow — alle Trainingsläufe mit Metriken im Vergleich |

### Anwendung stoppen

Drücke in jedem Terminal-Fenster **Strg + C** um den jeweiligen Dienst zu beenden.

### Übersicht aller Makefile-Befehle

```bash
make help          # zeigt alle verfügbaren Befehle
make setup         # Umgebung einrichten (einmalig)
make train         # Modelle trainieren
make api           # FastAPI starten  →  http://localhost:8000
make app           # Streamlit starten  →  http://localhost:8501
make mlflow        # MLflow UI starten  →  http://localhost:5000
make test          # Tests ausführen
make lint          # Ruff-Prüfungen ausführen
make typecheck     # Mypy ausführen
make clean         # generierte Dateien löschen (Modelle, Logs, MLflow-Daten)
```

### Notebook-Pipeline

Die nachvollziehbare End-to-End-Pipeline steht in
`notebooks/laptop_price_pipeline.py`. Die Datei verwendet `# %%`-Zellen und
kann in VS Code mit der Jupyter-Erweiterung zellenweise ausgeführt werden.
Sie zeigt das Laden und Prüfen der CSV, EDA-Diagramme, den Split, Optuna,
alle vier Modelle, MLflow, SHAP, Diagnoseplots sowie das
Speichern und Registrieren des besten Modells.

Optional kann daraus mit Jupytext ein echtes `.ipynb` erzeugt werden:

```bash
jupytext --to notebook notebooks/laptop_price_pipeline.py
```

Die vollständige Funktionsübersicht der Notebook-Pipeline steht in
`docs/NOTEBOOK_PIPELINE.md`.

---

## Variante B — Docker

> **Was ist Docker?**
> Docker verpackt die gesamte Anwendung — inklusive Python, aller Pakete und
> Konfigurationen — in abgeschlossene Container. Diese laufen auf jedem Rechner
> identisch, unabhängig vom installierten Betriebssystem oder Python-Version.
> Man benötigst für diese Variante **kein Python** auf dem Rechner.

### Schritt 1 — Voraussetzungen prüfen

```bash
docker --version           # muss eine Versionsnummer ausgeben
docker compose version     # muss eine Versionsnummer ausgeben
```

### Schritt 2 — Repository klonen

```bash
git clone https://github.com/cfric/ml-laptop-price-prediction.git
cd ml-laptop-price-prediction
```

### Schritt 3 — Modelle trainieren

Dieser Schritt muss **einmalig vor dem ersten Start** ausgeführt werden. Er trainiert alle ML-Modelle innerhalb eines Docker-Containers und speichert die fertigen Modelle in `data/processed/` auf deinem Rechner.

```bash
make docker-train
```

Was im Hintergrund passiert:
1. Docker baut das Image (lädt Abhängigkeiten herunter, dauert beim ersten Mal 2–5 Minuten)
2. Ein Container startet und führt das Training aus (3–10 Minuten)
3. Die trainierten Modelle (`pipeline.pkl` usw.) werden in `./data/processed/` gespeichert
4. Der Container beendet sich und wird automatisch gelöscht (`--rm`)

Du siehst denselben Fortschritt wie bei `make train`:
```
...
INFO     Best model: LinearRegression  (R²=0.850)
INFO     Pipeline saved → data/processed/pipeline.pkl
```

> **Wichtig:** Warte bis der Befehl vollständig abgeschlossen ist und du wieder
> eine Eingabeaufforderung siehst, bevor du mit Schritt 4 weitermachst.

### Schritt 4 — Anwendung starten

```bash
make docker-up
```

Docker startet jetzt zwei Container gleichzeitig:
- **API-Container** — wartet auf Port 8000
- **Streamlit-Container** — startet automatisch erst, wenn die API bereit ist

Warte bis du im Terminal siehst:
```
api-1        | INFO:     Application startup complete.
streamlit-1  | You can now view your Streamlit app in your browser.
```

Das dauert beim ersten Mal etwas länger, weil Docker das Image baut.

### Schritt 5 — Im Browser öffnen

| Adresse | Was du siehst |
|---|---|
| http://localhost:8501 | Streamlit-Dashboard — Laptop-Specs eingeben und Preis vorhersagen |
| http://localhost:8000/docs | Automatische API-Dokumentation (Swagger UI) |

### Anwendung stoppen

```bash
make docker-down
```

Oder im Terminal mit **Strg + C**, danach:

```bash
make docker-down
```

### Modelle neu trainieren

Wenn du den Datensatz ausgetauscht oder den Code geändert hast und neue Modelle benötigst:

```bash
# Schritt 1 — Alte Modelle löschen und neu trainieren
make docker-train

# Schritt 2 — Anwendung neu starten
make docker-down
make docker-up
```

### Übersicht aller Docker-Befehle

```bash
make docker-train   # Modelle im Container trainieren (vor dem ersten Start nötig)
make docker-up      # API + Streamlit starten
make docker-down    # Alles stoppen
```

---

## Häufige Probleme

### `make: command not found`
`make` ist nicht installiert. Unter Ubuntu/Debian:
```bash
sudo apt-get install build-essential
```
Unter Windows: [Git Bash](https://gitforwindows.org/) installieren.

### `docker compose version` schlägt fehl
Das Docker Compose Plugin fehlt:
```bash
sudo apt-get update && sudo apt-get install -y docker-compose-plugin
```

### API startet nicht — `Model artifacts not found`
Die Modelle wurden noch nicht trainiert. Lösung:
```bash
make train         # für Variante A
# oder
make docker-train  # für Variante B
```

### Port bereits belegt — `address already in use`
Ein anderer Prozess nutzt Port 8000 oder 8501. Prüfen welcher Prozess:
```bash
lsof -i :8000
lsof -i :8501
```
Den Prozess beenden oder in einem anderen Terminal `make api` / `make app` stoppen.

---

## Modell-Ergebnisse

Der vorbereitete Datensatz wird im Verhältnis 80/20 in Trainings- und Testsets aufgeteilt. Nachfolgende Tabelle
zeigt eine Übersicht der trainierten Modelle und der entsprechenden Modellbewertungskriterien:


| Modell | R² | RMSE | MAE | MAPE | CV-R² |
|---|---|---|---|---|---|
| **LinearRegression** | **0.850** | **123 €** | **106 €** | **6.8 %** | 0.881 |
| LightGBM (Optuna) | 0.809 | 139 € | 114 € | 7.5 % | 0.832 |
| XGBoost (Optuna) | 0.772 | 152 € | 123 € | 7.9 % | 0.829 |
| RandomForest | 0.729 | 165 € | 128 € | 8.4 % | 0.828 |

> **Hinweis:** Die Tabelle enthält historische Beispielmetriken. Mit `python -m src.train` werden die Metriken für den aktuellen vorbereiteten Datensatz berechnet.

Das beste Modell wird automatisch als `LaptopPriceModel@Production` in der MLflow Model Registry registriert.

---

## Feature Engineering

`LaptopFeatureEngineer` ist sklearn-kompatibel (`fit` / `transform`). Numerische und boolesche vorbereitete Felder werden direkt übernommen; kategorische Felder werden one-hot-kodiert. Für unbekannte Produktfamilien gibt es den Fallback `Unbekannt/Sonstige`. Die vollständigen Entscheidungen stehen in `docs/FEATURES_UND_ARCHITEKTUR.md`.

| Feature | Typ | Beschreibung |
|---|---|---|
| `inches`, `ram_gb`, `cpu_speed_ghz` | Numerisch | Größe, Arbeitsspeicher und CPU-Takt |
| `display_pixels`, `display_ppi` | Numerisch | Displayauflösung und Pixeldichte |
| `storage_capacity_gb`, `ssd_capacity_gb`, `hdd_capacity_gb` | Numerisch | Gesamter und technologiebezogener Speicher |
| `company`, `type_name`, `product_family` | One-Hot | Hersteller, Gerätetyp und Produktfamilie |
| `cpu_family`, `gpu_family` | One-Hot | Prozessor- und Grafikklassen |
| `operating_system`, `storage_type`, `resolution_class` | One-Hot | Plattform, Speichertechnik und Displayklasse |
| `has_touchscreen`, `has_ips`, `has_retina`, `has_dedicated_gpu` | Binär | Vorbereitete Hardware-/Displayflags |

---

## API-Referenz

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

### Alle Endpunkte

| Endpunkt | Methode | Beschreibung |
|---|---|---|
| `/predict` | POST | Preisprognose + SHAP-Werte + Waterfall-Plot |
| `/health` | GET | API-Status |
| `/models` | GET | Alle MLflow-Runs mit Metriken |
| `/shap/summary` | GET | Globale SHAP-Plots (Summary + Bar) |

Interaktive Dokumentation: [http://localhost:8000/docs](http://localhost:8000/docs)

---

## Datenbeschaffung

Das Projekt enthält zwei Wege zur Datenbeschaffung:

**Vorbereitete Daten (Standard):**
Der Trainingsbefehl verwendet standardmäßig `data/processed/laptop_price_features.csv`. Ein Web-Scraping-Prozess zur Sammlung neuer Daten ist noch nicht implementiert.
Es ist geplant, einen entsprechenden Prozess umzusetzen. Dieser soll ebenfalls 
über *Makefile* Befehle ausführbar sein, wie nachfolgend dargestellt:
```bash
# Verbindungstest 
make scrape-check

# Scraper starten
make scrape-fast   # schnell: nur Listing-Seiten
make scrape        # vollständig: Listing + Detailseiten
```


---

## Projektstruktur

```
projekt_01_preisvorhersage/
├── scraper/ 
│   └── config.py                                  # Scraper-Konfiguration für spätere Erweiterungen
├── data/
│   └── raw/
│       └── laptop_price_features.csv               # versionierter vorbereiteter Datensatz
├── src/
│   ├── features.py        # LaptopFeatureEngineer
│   ├── train.py           # MLflow-Experiment (4 Modelle + Optuna)
│   ├── predict.py         # Inferenz-Modul
│   └── shap_analysis.py   # SHAP-Explainability (Base64-Plots)
├── api/
│   └── main.py            # FastAPI Backend
├── app/
│   └── streamlit_app.py   # Streamlit Frontend
├── tests/                 # pytest (45 Tests)
├── .github/workflows/     # GitHub Actions CI
├── Dockerfile
├── docker-compose.yml
├── Makefile
└── requirements.txt
```

---

## Tech Stack

| Schicht | Technologien |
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
In Zukunft ist die Umsetzung der folgenden Implementierungen geplant:

1. Erstellen eines Web-Scrapers um Laptop-Produktspezifikationen von notebooksbilliger.de, geizhals.de, mediamarkt.de, usw. zu scrapen.
2. Erweitern der Klasse *LaptopFeatureEngineer* um gescrapte Laptopdaten und Daten von Kaggle zu verarbeiten. 
Implementierung eines Regestriy-Design-Patterns und eines Factory-Design-Patterns.
3. Hyperparameter-Tuning (GridSearchCV) für RandomForest Modell implementieren
4. Verbesserung der Test-Suite: Einführung von parametrisierten Tests (`@pytest.mark.parametrize`) zur Reduktion von Wiederholungen, Abdeckung von Edge-Cases im Feature-Engineer (z.B. `ram_gb=0`, leerer DataFrame, unbekannte Brands), Coverage-Reporting via `pytest --cov=src` in der CI-Pipeline sowie Korrektur der modul-globalen `TestClient`-Instanz in `test_api.py`.
---

## Lizenz

MIT License — siehe [LICENSE](LICENSE) für Details.
