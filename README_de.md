# Laptop-Preisvorhersage — End-to-End ML Pipeline

[![CI](https://github.com/cfric/ml-laptop-price-prediction/actions/workflows/ci.yml/badge.svg)](https://github.com/cfric/ml-laptop-price-prediction/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.12-blue)
![MLflow](https://img.shields.io/badge/MLflow-2.19-orange)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115-green)
![Streamlit](https://img.shields.io/badge/Streamlit-1.41-red)
![Docker](https://img.shields.io/badge/Docker-Compose-2496ED)


Das hier vorgestellte ML-Projekt ist eine End-to-End ML-Pipline 
zur Preisvorhersage von Laptops. Der Hauptfokus bei der Bearbeitung des 
Projektes liegt zum derzeitigen Zeitpunkt in der Umsetzung einer produktiv
nutzbaren ML-Anwendung. Der hier implementierte Workflow beginnt bei der Datenaufbereitung
und endet beim Deployment einer interaktiven Laptop-Preisvorhersage-App.
Der Schritt der Datenbeschaffung durch Web-Scraping ist bisher noch nicht implementiert,
was aber in der Zukunft geplant ist. Derzeit werden zur Preisvorhersage synthetisch
generierte Laptop-Daten verwendet.

Der ML-Workflow des Projekts ist wie folgt aufgebaut: Zuerst werden per
Web-Scraping (bisher noch nicht implementiert, synthetische Daten werden aktuell verwendet)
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
│  generate_dataset.py                                  │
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
              │   Preisprognose + CI   │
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
make clean         # generierte Dateien löschen (Modelle, Logs, MLflow-Daten)
```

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

Wie in der Einleitung bereits erwähnt, werden bisher synthetisch erzeugte Laptop-Daten
zur Modellgenerierung herangezogen (für die Zukunft ist geplant, von Online_Verkaufsportalen
gescrapte Daten zu verwenden). Der Datensatz besteht aus 600 synthetischen Laptop-Daten. Diese
sind sind im Verhätnis von 80/20 in Trainings- und Testsets aufgeteilt. Nachfolgende Tabelle 
zeigt eine Übersicht der trainierten Modelle und der entsprechenden Modellbewertungskriterien:


| Modell | R² | RMSE | MAE | MAPE | CV-R² |
|---|---|---|---|---|---|
| **LinearRegression** | **0.850** | **123 €** | **106 €** | **6.8 %** | 0.881 |
| LightGBM (Optuna) | 0.809 | 139 € | 114 € | 7.5 % | 0.832 |
| XGBoost (Optuna) | 0.772 | 152 € | 123 € | 7.9 % | 0.829 |
| RandomForest | 0.729 | 165 € | 128 € | 8.4 % | 0.828 |

> **Hinweis:** LinearRegression führt hier, weil der synthetische Datensatz bewusst linear generiert wurde. Mit echten Scraping-Daten werden baumbasierte Modelle (LightGBM, XGBoost) erwartungsgemäß besser abschneiden — das Modell-Tracking via MLflow macht diesen Vergleich nach einem Datenaustausch sofort reproduzierbar.

Das beste Modell wird automatisch als `LaptopPriceModel@Production` in der MLflow Model Registry registriert.

---

## Feature Engineering

`LaptopFeatureEngineer` ist sklearn-kompatibel (`fit` / `transform`) und erzeugt 19 Features:

| Feature | Typ | Beschreibung |
|---|---|---|
| `cpu_score` | Numerisch | Regex-basiertes CPU-Tier (i3 → 3.0 … M3 Pro → 9.0) |
| `gpu_score` | Numerisch | GPU-Tier (integriert → 1.5 … RTX 4080 → 9.5) |
| `ram_gb` | Numerisch | Arbeitsspeicher in GB |
| `storage_gb` | Numerisch | Speichergröße in GB |
| `display_inch` | Numerisch | Displaygröße in Zoll |
| `total_pixels` | Numerisch | Breite × Höhe aus Auflösungsstring |
| `os_code` | Ordinal | Windows → 1, macOS → 2, Linux → 3, Ohne OS → 0 |
| `is_ssd` | Binär | 1 wenn SSD, sonst 0 |
| `brand_*` | One-Hot | Top-10-Marken (Apple, Lenovo, HP, Dell, …) |

---

## API-Referenz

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

**Synthetische Daten (Standard):**
```bash
python -m scraper.generate_dataset --n 600
```
Erzeugt einen realistischen, aber künstlich generierten Datensatz — ausreichend für die Pipeline-Demonstration.

**Web-Scraping:**

Ein Web-Scraping Prozess zur Sammlung von Laptop-Daten ist bisher noch nicht implementiert.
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
│   ├── generate_dataset.py                        # Synthetischen Datensatz generieren
│   └── scraper.py --> Noch nicht implementiert    # notebooksbilliger.de, geizhals.de, usw. 
├── data/
│   └── raw/
│       └── laptops_synthetic_2026-06-15.csv       # generiert mit generate_dataset.py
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
