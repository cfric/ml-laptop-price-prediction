"""Tests for the Streamlit prediction card."""

from unittest.mock import patch

from app.prediction_card import render_prediction_card


def test_render_prediction_card_displays_price() -> None:
    result = {
        "predicted_price": 922.0,
    }

    with patch("app.prediction_card.st.markdown") as markdown:
        render_prediction_card(result)

    rendered_card = markdown.call_args.args[0]
    assert "Vorhersagepreis" in rendered_card
    assert "€ 922" in rendered_card
    assert markdown.call_args.kwargs["unsafe_allow_html"] is True


def test_render_prediction_card_reports_missing_input() -> None:
    with patch("app.prediction_card.st.error") as error:
        render_prediction_card({})

    error.assert_called_once_with("Fehlende Eingabe.")


def test_render_prediction_card_reports_invalid_input() -> None:
    result = {
        "predicted_price": "not-a-price",
    }

    with patch("app.prediction_card.st.error") as error:
        render_prediction_card(result)

    error.assert_called_once_with("Ungültige Eingabe.")
