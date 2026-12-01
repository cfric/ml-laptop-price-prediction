"""Streamlit frontend for laptop price prediction."""

from __future__ import annotations

import base64
import os
from pathlib import Path
from typing import Any

import matplotlib
import pandas as pd
import requests
import streamlit as st

from app.prediction_card import render_prediction_card
from src.storage import (
    STORAGE_TYPE_HDD,
    STORAGE_TYPE_SSD,
)

matplotlib.use("Agg")

API_URL = os.environ.get("API_URL", "http://localhost:8000")
DATA_PATH = Path(__file__).parent.parent / "data" / "processed" / "laptop_price_features.csv"
PRODUCT_FAMILY_FALLBACK = "Unbekannt/Sonstige"

st.set_page_config(
    page_title="Laptop-Preisvorhersage",
    page_icon="💻",
    layout="wide",
)


@st.cache_data
def load_feature_data() -> pd.DataFrame:
    """Load the prepared feature categories used by the prediction form."""
    return pd.read_csv(DATA_PATH)


def category_options(data: pd.DataFrame, column: str) -> list[str]:
    """Return sorted non-empty category values for one GUI field."""
    return sorted(data[column].dropna().astype(str).unique().tolist())


def numeric_value(
    data: pd.DataFrame,
    column: str,
    step: float = 0.1,
    disabled: bool = False,
    key: str | None = None,
) -> float:
    """Render a bounded numeric input based on the selected company's data."""
    if disabled:
        minimum = maximum = value = 0.0
    else:
        minimum = float(data[column].min())
        maximum = float(data[column].max())
        value = float(data[column].median())
    return float(
        st.number_input(
            column,
            min_value=minimum,
            max_value=maximum,
            value=value,
            step=step,
            format="%.4f" if step < 0.01 else "%.2f",
            disabled=disabled,
            key=key,
        )
    )


try:
    feature_data = load_feature_data()
except FileNotFoundError:
    st.error(f"Vorbereitete Feature-Datei nicht gefunden: {DATA_PATH}")
    st.stop()

with st.sidebar:
    st.title("Laptop-Specs")
    st.markdown("Die Auswahlwerte stammen aus `laptop_price_features.csv`.")
    st.markdown("---")

    companies = category_options(feature_data, "company")
    company = st.selectbox("Hersteller", companies)
    company_data = feature_data[feature_data["company"] == company]

    inches = numeric_value(company_data, "inches")
    ram_gb = numeric_value(company_data, "ram_gb", step=1.0)
    cpu_speed_ghz = numeric_value(company_data, "cpu_speed_ghz")
    display_pixels = numeric_value(company_data, "display_pixels", step=1.0)
    display_ppi = numeric_value(company_data, "display_ppi")
    type_name = st.selectbox("Gerätetyp", category_options(company_data, "type_name"))
    product_families = category_options(company_data, "product_family")
    if PRODUCT_FAMILY_FALLBACK not in product_families:
        product_families.append(PRODUCT_FAMILY_FALLBACK)
    st.caption("Produktfamilie ist herstellerabhängig und durchsuchbar.")
    product_family = st.selectbox("Produktfamilie", product_families)
    cpu_family = st.selectbox("CPU-Familie", category_options(company_data, "cpu_family"))
    gpu_family = st.selectbox("GPU-Familie", category_options(company_data, "gpu_family"))
    operating_system = st.selectbox(
        "Betriebssystem", category_options(company_data, "operating_system")
    )
    storage_type = st.selectbox("Speichertyp", category_options(company_data, "storage_type"))
    ssd_capacity_gb = numeric_value(
        company_data,
        "ssd_capacity_gb",
        step=1.0,
        disabled=storage_type == STORAGE_TYPE_HDD,
        key=f"ssd_capacity_gb_{storage_type}",
    )
    hdd_capacity_gb = numeric_value(
        company_data,
        "hdd_capacity_gb",
        step=1.0,
        disabled=storage_type == STORAGE_TYPE_SSD,
        key=f"hdd_capacity_gb_{storage_type}",
    )
    storage_capacity_gb = ssd_capacity_gb + hdd_capacity_gb
    st.caption(f"Gesamtkapazität: {storage_capacity_gb:.0f} GB")
    resolution_class = st.selectbox(
        "Auflösungsklasse", category_options(company_data, "resolution_class")
    )

    has_touchscreen = st.checkbox("Touchscreen", value=False)
    has_ips = st.checkbox("IPS-Display", value=True)
    has_retina = st.checkbox("Retina-Display", value=False)
    has_dedicated_gpu = st.checkbox("Dedizierte GPU", value=False)

    st.markdown("---")
    predict_btn = st.button("Preis vorhersagen", type="primary", use_container_width=True)

st.title("Laptop-Preisvorhersage")

tab_predict, tab_shap = st.tabs(["Vorhersage", "SHAP Analyse"])

with tab_predict:
    if predict_btn:
        payload: dict[str, Any] = {
            "inches": inches,
            "ram_gb": ram_gb,
            "cpu_speed_ghz": cpu_speed_ghz,
            "display_pixels": display_pixels,
            "display_ppi": display_ppi,
            "storage_capacity_gb": storage_capacity_gb,
            "ssd_capacity_gb": ssd_capacity_gb,
            "hdd_capacity_gb": hdd_capacity_gb,
            "company": company,
            "type_name": type_name,
            "product_family": product_family,
            "cpu_family": cpu_family,
            "gpu_family": gpu_family,
            "operating_system": operating_system,
            "storage_type": storage_type,
            "resolution_class": resolution_class,
            "has_touchscreen": has_touchscreen,
            "has_ips": has_ips,
            "has_retina": has_retina,
            "has_dedicated_gpu": has_dedicated_gpu,
        }

        with st.spinner("Berechne Preis …"):
            try:
                resp = requests.post(f"{API_URL}/predict", json=payload, timeout=30)
                resp.raise_for_status()
                result = resp.json()
            except requests.exceptions.ConnectionError:
                st.error("API nicht erreichbar. Starte zuerst: `uvicorn api.main:app --reload`")
                st.stop()
            except Exception as exc:
                st.error(f"Fehler: {exc}")
                st.stop()

        col1, col2 = st.columns([1, 2])
        with col1:
            render_prediction_card(result)
            st.markdown("#### Wichtigste SHAP-Treiber")
            shap_values = result["shap_values"]
            shap_sorted = sorted(shap_values.items(), key=lambda item: abs(item[1]), reverse=True)[
                :8
            ]
            for feature, value in shap_sorted:
                sign = "+" if value > 0 else ""
                st.markdown(f"{sign}€ {value:,.1f}  `{feature}`")

        with col2:
            if result.get("shap_plot_base64"):
                st.markdown("#### SHAP Waterfall-Chart")
                st.image(
                    base64.b64decode(result["shap_plot_base64"]),
                    use_container_width=True,
                )

        st.markdown("---")
        st.markdown("#### Modell-Vergleich")
        try:
            runs_resp = requests.get(f"{API_URL}/models", timeout=10)
            if runs_resp.ok and runs_resp.json():
                runs = runs_resp.json()
                runs_frame = pd.DataFrame(runs)
                metrics_frame = pd.json_normalize(runs_frame["metrics"])
                display_cols = [
                    column
                    for column in ["rmse", "mae", "r2", "mape"]
                    if column in metrics_frame.columns
                ]
                display_frame = pd.concat(
                    [runs_frame[["run_name"]], metrics_frame[display_cols]], axis=1
                )
                display_frame.columns = ["Modell"] + [column.upper() for column in display_cols]
                st.dataframe(display_frame, use_container_width=True)
        except Exception:
            st.info("Modell-Vergleich nicht verfügbar (MLflow-Server läuft?)")
    else:
        st.info("Laptop-Specs in der Sidebar einstellen und auf **Preis vorhersagen** klicken.")

with tab_shap:
    st.markdown("### SHAP Global Feature Importance")
    st.markdown(
        "Die Plots zeigen, welche vorbereiteten Laptop-Merkmale den Preis über "
        "alle Trainingsdaten hinweg am stärksten beeinflussen."
    )
    try:
        shap_resp = requests.get(f"{API_URL}/shap/summary", timeout=15)
        if shap_resp.ok:
            shap_data = shap_resp.json()
            col_a, col_b = st.columns(2)
            with col_a:
                st.markdown("**Beeswarm Summary Plot**")
                st.image(base64.b64decode(shap_data["summary_b64"]), use_container_width=True)
            with col_b:
                if shap_data.get("bar_b64"):
                    st.markdown("**Mean |SHAP| — Globale Wichtigkeit**")
                    st.image(base64.b64decode(shap_data["bar_b64"]), use_container_width=True)
        elif shap_resp.status_code == 404:
            st.warning(
                "SHAP-Plots noch nicht generiert. Training einmal ausführen:\n"
                "```\npython -m src.train\n```"
            )
        else:
            st.error(f"API-Fehler: {shap_resp.status_code}")
    except requests.exceptions.ConnectionError:
        st.error("API nicht erreichbar. Starte zuerst: `uvicorn api.main:app --reload`")
