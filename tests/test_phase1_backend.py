"""Phase 1 backend reliability, evaluation, and API compatibility test suite."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from backend.main import create_app

NORMAL_PAYLOAD = {
    "product_type": "M",
    "air_temp": 298.1,
    "process_temp": 308.6,
    "rotational_speed": 1500,
    "torque": 40,
    "tool_wear": 100,
}

FAILURE_PAYLOAD = {
    "product_type": "L",
    "air_temp": 299.6,
    "process_temp": 310.9,
    "rotational_speed": 1229,
    "torque": 65.2,
    "tool_wear": 209,
}

BORDERLINE_PAYLOAD = {
    "product_type": "L",
    "air_temp": 298.8,
    "process_temp": 308.9,
    "rotational_speed": 1379,
    "torque": 46.7,
    "tool_wear": 204,
}


class Phase1BackendTests(unittest.TestCase):
    """Verify validation, OOD warnings, caching, health, evaluation, and API contracts."""

    @classmethod
    def setUpClass(cls) -> None:
        cls._storage_tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        cls.app = create_app(storage_dir=Path(cls._storage_tmp.name))
        cls._ctx = TestClient(cls.app)
        cls.client = cls._ctx.__enter__()

    @classmethod
    def tearDownClass(cls) -> None:
        cls._ctx.__exit__(None, None, None)
        cls._storage_tmp.cleanup()

    def test_health_ok(self) -> None:
        resp = self.client.get("/health")
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertEqual(body["status"], "ok")
        self.assertTrue(body["model_loaded"])
        self.assertTrue(body["analytics_loaded"])
        self.assertTrue(body["evaluation_loaded"])
        self.assertIsNone(body["model_error"])
        self.assertIn("model_path", body)
        self.assertIn("scikit_learn_version", body)

    def test_health_degraded_returns_503(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_dir:
            degraded_app = create_app(
                model_path=Path("models/does_not_exist.joblib"),
                storage_dir=Path(tmp_dir),
            )
            with TestClient(degraded_app) as client:
                resp = client.get("/health")
                self.assertEqual(resp.status_code, 503)
                body = resp.json()
                self.assertEqual(body["status"], "error")
                self.assertFalse(body["model_loaded"])
                self.assertIsNotNone(body["model_error"])
                self.assertIn("model_path", body)

                pred_resp = client.post("/predict", json=NORMAL_PAYLOAD)
                self.assertEqual(pred_resp.status_code, 503)

    def test_rejects_nan_and_infinities_cleanly_without_500(self) -> None:
        raw_cases = [
            (
                "nan",
                '{"product_type":"M","air_temp":NaN,"process_temp":308.6,"rotational_speed":1500,"torque":40,"tool_wear":100}',
            ),
            (
                "pos_inf",
                '{"product_type":"M","air_temp":Infinity,"process_temp":308.6,"rotational_speed":1500,"torque":40,"tool_wear":100}',
            ),
            (
                "neg_inf",
                '{"product_type":"M","air_temp":-Infinity,"process_temp":308.6,"rotational_speed":1500,"torque":40,"tool_wear":100}',
            ),
            (
                "overflow_1e309",
                '{"product_type":"M","air_temp":1e309,"process_temp":308.6,"rotational_speed":1500,"torque":40,"tool_wear":100}',
            ),
        ]
        for label, raw_json in raw_cases:
            with self.subTest(case=label):
                resp = self.client.post(
                    "/predict",
                    content=raw_json,
                    headers={"Content-Type": "application/json"},
                )
                self.assertEqual(resp.status_code, 422, msg=f"{label}: {resp.text}")
                parsed = resp.json()
                self.assertIn("detail", parsed)

    def test_rejects_booleans_negatives_empty_strings_and_invalid_type(self) -> None:
        invalid_payloads = [
            ("bool_true", {**NORMAL_PAYLOAD, "air_temp": True}),
            ("bool_false", {**NORMAL_PAYLOAD, "tool_wear": False}),
            ("negative", {**NORMAL_PAYLOAD, "air_temp": -5}),
            ("negative_torque", {**NORMAL_PAYLOAD, "torque": -0.1}),
            ("empty_string", {**NORMAL_PAYLOAD, "air_temp": ""}),
            ("whitespace_string", {**NORMAL_PAYLOAD, "process_temp": "   "}),
            ("alpha_string", {**NORMAL_PAYLOAD, "rotational_speed": "abc"}),
            ("null_value", {**NORMAL_PAYLOAD, "torque": None}),
            ("invalid_product_type", {**NORMAL_PAYLOAD, "product_type": "X"}),
            ("empty_product_type", {**NORMAL_PAYLOAD, "product_type": "  "}),
        ]
        for label, payload in invalid_payloads:
            with self.subTest(case=label):
                resp = self.client.post("/predict", json=payload)
                self.assertEqual(resp.status_code, 422, msg=f"{label}: {resp.text}")

    def test_normal_prediction_and_legacy_contract(self) -> None:
        resp = self.client.post("/predict", json=NORMAL_PAYLOAD)
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        # Existing 4 required response fields
        self.assertEqual(body["product_type"], "M")
        self.assertEqual(body["predicted_class"], "Normal")
        self.assertGreater(body["normal_probability"], 90.0)
        self.assertLess(body["failure_probability"], 10.0)
        self.assertAlmostEqual(
            body["normal_probability"] + body["failure_probability"], 100.0, places=1
        )
        # Additive fields
        self.assertEqual(body["threshold_used"], 0.5)
        self.assertFalse(body["out_of_distribution"])
        self.assertEqual(body["input_status"], "nominal")
        self.assertEqual(body["warnings"], [])

    def test_failure_prediction(self) -> None:
        resp = self.client.post("/predict", json=FAILURE_PAYLOAD)
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertEqual(body["product_type"], "L")
        self.assertEqual(body["predicted_class"], "Failure")
        self.assertGreater(body["failure_probability"], 90.0)
        self.assertFalse(body["out_of_distribution"])
        self.assertEqual(body["input_status"], "nominal")

    def test_physically_inconsistent_temperature_returns_200_with_explicit_warning(self) -> None:
        payload = {
            **NORMAL_PAYLOAD,
            "air_temp": 304.0,
            "process_temp": 300.0,
        }
        resp = self.client.post("/predict", json=payload)
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertTrue(body["out_of_distribution"])
        self.assertEqual(body["input_status"], "physically_inconsistent")
        codes = [w["code"] for w in body["warnings"]]
        self.assertIn("INCONSISTENT_TEMPERATURE_RELATION", codes)

    def test_out_of_range_observations_trigger_ood_warnings(self) -> None:
        # 1. All-zero observation (well below dataset minima)
        zero_resp = self.client.post(
            "/predict",
            json={
                "product_type": "M",
                "air_temp": 0,
                "process_temp": 0,
                "rotational_speed": 0,
                "torque": 0,
                "tool_wear": 0,
            },
        )
        self.assertEqual(zero_resp.status_code, 200)
        zero_body = zero_resp.json()
        self.assertTrue(zero_body["out_of_distribution"])
        self.assertEqual(zero_body["input_status"], "out_of_distribution")
        warned_fields = {w["field"] for w in zero_body["warnings"]}
        self.assertTrue(
            {"air_temp", "process_temp", "rotational_speed", "torque"}.issubset(
                warned_fields
            )
        )

        # 2. Extreme high observation
        high_resp = self.client.post(
            "/predict",
            json={
                "product_type": "H",
                "air_temp": 500,
                "process_temp": 510,
                "rotational_speed": 9999,
                "torque": 500,
                "tool_wear": 1000,
            },
        )
        self.assertEqual(high_resp.status_code, 200)
        high_body = high_resp.json()
        self.assertTrue(high_body["out_of_distribution"])
        self.assertEqual(len(high_body["warnings"]), 5)

        # 3. Individual fields in range, but differential outside [7.6, 12.1] K
        diff_resp = self.client.post(
            "/predict",
            json={
                "product_type": "M",
                "air_temp": 300.0,
                "process_temp": 305.7,
                "rotational_speed": 1500,
                "torque": 40,
                "tool_wear": 100,
            },
        )
        self.assertEqual(diff_resp.status_code, 200)
        diff_body = diff_resp.json()
        self.assertTrue(diff_body["out_of_distribution"])
        self.assertIn(
            "OUT_OF_OBSERVED_TEMP_DIFFERENTIAL",
            [w["code"] for w in diff_body["warnings"]],
        )

    def test_boundary_temperature_differential_avoids_float_precision_false_positive(self) -> None:
        # 308.1 - 300.5 == 7.599999999999966 in IEEE-754 float64, yet exactly 7.6 K
        resp = self.client.post(
            "/predict",
            json={
                "product_type": "M",
                "air_temp": 300.5,
                "process_temp": 308.1,
                "rotational_speed": 1500,
                "torque": 40,
                "tool_wear": 100,
            },
        )
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertFalse(body["out_of_distribution"])
        self.assertEqual(body["warnings"], [])

    def test_threshold_alters_decision_without_changing_probabilities(self) -> None:
        default_resp = self.client.post("/predict", json=BORDERLINE_PAYLOAD).json()
        strict_resp = self.client.post(
            "/predict", json={**BORDERLINE_PAYLOAD, "threshold": 0.70}
        ).json()
        self.assertEqual(default_resp["predicted_class"], "Failure")
        self.assertEqual(strict_resp["predicted_class"], "Normal")
        self.assertEqual(
            default_resp["failure_probability"], strict_resp["failure_probability"]
        )
        self.assertEqual(
            default_resp["normal_probability"], strict_resp["normal_probability"]
        )

    def test_single_predict_proba_call_no_duplicate_predict(self) -> None:
        with (
            patch.object(
                self.app.state.pipeline,
                "predict",
                side_effect=AssertionError("pipeline.predict should not be called"),
            ),
            patch.object(
                self.app.state.pipeline,
                "predict_proba",
                wraps=self.app.state.pipeline.predict_proba,
            ) as mock_proba,
        ):
            resp = self.client.post("/predict", json=NORMAL_PAYLOAD)
            self.assertEqual(resp.status_code, 200)
            self.assertEqual(mock_proba.call_count, 1)

    def test_internal_inference_error_returns_500_not_422(self) -> None:
        with patch.object(
            self.app.state.pipeline,
            "predict_proba",
            side_effect=RuntimeError("simulated model crash"),
        ):
            resp = self.client.post("/predict", json=NORMAL_PAYLOAD)
            self.assertEqual(resp.status_code, 500)
            self.assertEqual(resp.json()["detail"], "Internal model inference error.")

    def test_analytics_endpoint_and_caching(self) -> None:
        with patch("backend.services.pd.read_csv", side_effect=AssertionError("must use cache")):
            resp1 = self.client.get("/analytics")
            resp2 = self.client.get("/analytics")

        self.assertEqual(resp1.status_code, 200)
        self.assertEqual(resp2.status_code, 200)
        body = resp1.json()
        self.assertEqual(body["total_records"], 10000)
        self.assertEqual(body["normal_records"], 9661)
        self.assertEqual(body["failure_records"], 339)
        self.assertEqual(body["failure_percentage"], 3.39)
        self.assertEqual(len(body["product_analysis"]), 3)
        self.assertEqual(len(body["failure_modes"]), 5)
        self.assertEqual(len(body["operating_parameters"]), 5)

    def test_evaluation_endpoint_matches_baseline_metrics_and_curves(self) -> None:
        resp = self.client.get("/evaluation")
        self.assertEqual(resp.status_code, 200)
        body = resp.json()

        # Verify valid JSON with zero NaN/Inf
        json.dumps(body, allow_nan=False)

        self.assertEqual(body["dataset"]["total_rows"], 10000)
        self.assertEqual(body["dataset"]["train_rows"], 8000)
        self.assertEqual(body["dataset"]["test_rows"], 2000)
        self.assertIn("logistic_regression", body["models"])
        self.assertIn("random_forest", body["models"])

        rf = body["models"]["random_forest"]
        self.assertEqual(rf["metrics"]["accuracy"], 0.9735)
        self.assertEqual(rf["metrics"]["precision"], 0.5824)
        self.assertEqual(rf["metrics"]["recall"], 0.7794)
        self.assertEqual(rf["metrics"]["f1_score"], 0.6667)
        self.assertEqual(rf["metrics"]["roc_auc"], 0.9669)
        self.assertEqual(rf["metrics"]["pr_auc"], 0.7543)
        self.assertEqual(rf["confusion_matrix"]["matrix"], [[1894, 38], [15, 53]])

        lg = body["models"]["logistic_regression"]
        self.assertEqual(lg["metrics"]["accuracy"], 0.8245)
        self.assertEqual(lg["metrics"]["precision"], 0.1418)
        self.assertEqual(lg["metrics"]["recall"], 0.8235)
        self.assertEqual(lg["metrics"]["f1_score"], 0.2419)
        self.assertEqual(lg["metrics"]["roc_auc"], 0.907)
        self.assertEqual(lg["metrics"]["pr_auc"], 0.3818)

        self.assertGreater(len(rf["roc_curve"]["points"]), 50)
        self.assertGreater(len(rf["pr_curve"]["points"]), 50)
        self.assertEqual(len(rf["threshold_sweep"]), 91)
        self.assertIn("threshold_and_calibration", body["notes"])
        self.assertIn(
            "do not automatically recalibrate",
            body["notes"]["threshold_and_calibration"].lower(),
        )


if __name__ == "__main__":
    unittest.main()
