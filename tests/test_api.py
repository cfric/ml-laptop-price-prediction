import base64
from unittest.mock import patch

from fastapi.testclient import TestClient

from api.main import app

client = TestClient(app, raise_server_exceptions=False)

MOCK_PREDICT_RESULT = {
    "predicted_price": 1250.0,
    "shap_values": {"ram_gb": 200.0, "company_Dell": 50.0},
    "base_value": 1000.0,
    "shap_plot_base64": base64.b64encode(b"fake-png").decode(),
    "feature_values": {"ram_gb": 16.0, "company_Dell": 1.0},
}

VALID_PAYLOAD = {
    "inches": 15.6,
    "ram_gb": 16.0,
    "cpu_speed_ghz": 2.5,
    "display_pixels": 2073600.0,
    "display_ppi": 141.2,
    "storage_capacity_gb": 512.0,
    "ssd_capacity_gb": 512.0,
    "hdd_capacity_gb": 0.0,
    "company": "Dell",
    "type_name": "Notebook",
    "product_family": "Inspiron",
    "cpu_family": "Core i5",
    "gpu_family": "Integrated Intel",
    "operating_system": "Windows 10",
    "storage_type": "SSD/Flash",
    "resolution_class": "Full HD",
    "has_touchscreen": False,
    "has_ips": True,
    "has_retina": False,
    "has_dedicated_gpu": False,
}


class TestHealth:
    def test_returns_200(self):
        response = client.get("/health")

        assert response.status_code == 200

    def test_response_contains_status_ok(self):
        response = client.get("/health")

        assert response.json()["status"] == "ok"


class TestPredict:
    @patch("api.main._predict", return_value=MOCK_PREDICT_RESULT)
    def test_valid_request_returns_200(self, mock_predict):
        response = client.post("/predict", json=VALID_PAYLOAD)

        assert response.status_code == 200
        mock_predict.assert_called_once_with(VALID_PAYLOAD)

    @patch("api.main._predict", return_value=MOCK_PREDICT_RESULT)
    def test_response_structure_is_preserved(self, mock_predict):
        response = client.post("/predict", json=VALID_PAYLOAD)
        data = response.json()

        assert set(data) == {
            "predicted_price",
            "shap_values",
            "base_value",
            "shap_plot_base64",
            "feature_values",
        }

    @patch("api.main._predict", return_value=MOCK_PREDICT_RESULT)
    def test_price_is_positive(self, mock_predict):
        response = client.post("/predict", json=VALID_PAYLOAD)

        assert response.json()["predicted_price"] > 0

    def test_missing_required_field_returns_422(self):
        payload = VALID_PAYLOAD.copy()
        del payload["ram_gb"]

        response = client.post("/predict", json=payload)

        assert response.status_code == 422

    def test_weight_is_rejected(self):
        payload = {**VALID_PAYLOAD, "weight_kg": 1.8}

        response = client.post("/predict", json=payload)

        assert response.status_code == 422

    def test_storage_type_must_match_capacities(self):
        payload = {**VALID_PAYLOAD, "storage_type": "SSD + HDD", "hdd_capacity_gb": 0.0}

        response = client.post("/predict", json=payload)

        assert response.status_code == 422

    def test_total_storage_capacity_must_match_components(self):
        payload = {**VALID_PAYLOAD, "storage_capacity_gb": 1024.0}

        response = client.post("/predict", json=payload)

        assert response.status_code == 422

    def test_negative_storage_capacity_is_rejected(self):
        payload = {**VALID_PAYLOAD, "ssd_capacity_gb": -1.0, "storage_capacity_gb": -1.0}

        response = client.post("/predict", json=payload)

        assert response.status_code == 422

    @patch("api.main._predict", side_effect=RuntimeError("Modell nicht geladen"))
    def test_internal_error_returns_500(self, mock_predict):
        response = client.post("/predict", json=VALID_PAYLOAD)

        assert response.status_code == 500


class TestShapSummary:
    def test_missing_file_returns_404(self, tmp_path):
        with patch("api.main.PROCESSED_DIR", tmp_path):
            response = client.get("/shap/summary")

        assert response.status_code == 404

    def test_existing_files_returns_200(self, tmp_path):
        (tmp_path / "shap_summary.png").write_bytes(b"fake-summary-png")
        (tmp_path / "shap_bar.png").write_bytes(b"fake-bar-png")
        with patch("api.main.PROCESSED_DIR", tmp_path):
            response = client.get("/shap/summary")

        assert response.status_code == 200

    def test_response_contains_base64_data(self, tmp_path):
        (tmp_path / "shap_summary.png").write_bytes(b"fake-summary-png")
        (tmp_path / "shap_bar.png").write_bytes(b"fake-bar-png")
        with patch("api.main.PROCESSED_DIR", tmp_path):
            response = client.get("/shap/summary")

        data = response.json()
        assert len(data["summary_b64"]) > 0
        assert len(data["bar_b64"]) > 0
