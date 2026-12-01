"""Streamlit presentation component for a price prediction."""

from __future__ import annotations

import math
from typing import Any

import streamlit as st


def render_prediction_card(result: dict[str, Any]) -> None:
    """Render the predicted price as a highlighted card."""
    try:
        price = float(result["predicted_price"])
    except KeyError:
        st.error("Fehlende Eingabe.")
        return
    except (TypeError, ValueError):
        st.error("Ungültige Eingabe.")
        return

    if not math.isfinite(price):
        st.error("Ungültige Eingabe.")
        return

    st.markdown(
        f"""
            <section class="prediction-card" aria-label="Vorhersagepreis">
                <div class="prediction-label">Vorhersagepreis</div>
                <div class="prediction-price">€ {price:,.0f}</div>
            </section>
        <style>
            .prediction-card {{
                width: 100%;
                box-sizing: border-box;
                padding: 1.5rem 1rem 1.35rem;
                border-radius: 0.75rem;
                background: #1e293b;
                color: #f8fafc;
                text-align: center;
            }}
            .prediction-label {{
                color: #cbd5e1;
                font-size: 1rem;
                font-weight: 600;
                letter-spacing: 0.02em;
            }}
            .prediction-price {{
                margin: 0.25rem 0 0.75rem;
                color: #2563eb;
                font-size: clamp(2.25rem, 6vw, 3.5rem);
                font-weight: 700;
                line-height: 1.1;
            }}
        </style>
        """,
        unsafe_allow_html=True,
    )
