"""Phase 2 SHAP explainability automated test suite."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import shap
from fastapi.testclient import TestClient
from sklearn.model_selection import train_test_split

from backend.explainer import (
    ADDITIVITY_TOLERANCE,
    EXPLAINABILITY_DISCLAIMER,
    decode_raw_features,
    encode_raw_features,
)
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

BOUNDARY_SAMPLE_32_PAYLOAD = {
    "product_type": "L",
    "air_temp": 304.1,
    "process_temp": 313.6,
    "rotational_speed": 1382,
    "torque": 46.7,
    "tool_wear": 134,
}

EXPECTED_ORIGINAL_FEATURES = {
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
    "Type",
}


class Phase2ShapTests(unittest.TestCase):
    """Verify SHAP ExactExplainer correctness, strict additivity, errors, and contracts."""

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

    def test_health_reports_explainer_ready(self) -> None:
        resp = self.client.get("/health")
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertTrue(body["explainer_loaded"])
        self.assertIsNone(body["explainer_error"])
        self.assertIsNotNone(body["shap_version"])

    def test_explain_valid_failure_prediction_and_additivity(self) -> None:
        pred_resp = self.client.post("/predict", json=FAILURE_PAYLOAD)
        exp_resp = self.client.post("/explain", json=FAILURE_PAYLOAD)

        self.assertEqual(pred_resp.status_code, 200)
        self.assertEqual(exp_resp.status_code, 200)

        pred = pred_resp.json()
        exp = exp_resp.json()

        # Consistency with /predict
        self.assertEqual(exp["predicted_class"], pred["predicted_class"])
        self.assertEqual(exp["failure_probability"], pred["failure_probability"])
        self.assertEqual(exp["normal_probability"], pred["normal_probability"])
        self.assertEqual(exp["explained_class"], "Failure (1)")
        self.assertEqual(exp["output_scale"], "probability")
        self.assertEqual(exp["disclaimer"], EXPLAINABILITY_DISCLAIMER)

        # Six original features only, no raw encoded dummy names
        contributions = exp["contributions"]
        self.assertEqual(len(contributions), 6)
        feature_names = {c["feature"] for c in contributions}
        self.assertEqual(feature_names, EXPECTED_ORIGINAL_FEATURES)
        for name in feature_names:
            self.assertFalse(name.startswith("num__"))
            self.assertFalse(name.startswith("cat__"))

        # Sorted descending by |shap_value|
        abs_vals = [abs(c["shap_value"]) for c in contributions]
        self.assertEqual(abs_vals, sorted(abs_vals, reverse=True))

        # Verify exact input values preserved
        by_feature = {c["feature"]: c for c in contributions}
        self.assertEqual(by_feature["Type"]["input_value"], "L")
        self.assertEqual(by_feature["Torque [Nm]"]["input_value"], 65.2)
        self.assertEqual(by_feature["Tool wear [min]"]["input_value"], 209)

        # Verify strict machine-precision additivity: |base + sum - P(Failure)| <= 1e-9
        self.assertTrue(exp["additivity_verified"])
        self.assertEqual(exp["additivity_tolerance"], ADDITIVITY_TOLERANCE)
        self.assertLessEqual(exp["additivity_error"], ADDITIVITY_TOLERANCE)
        displayed_sum = exp["base_value"] + sum(c["shap_value"] for c in contributions)
        self.assertAlmostEqual(
            displayed_sum,
            exp["predicted_failure_probability_raw"],
            delta=1e-5,
        )

        self.assertGreater(len(exp["top_positive_drivers"]), 0)

    def test_boundary_sample_32_eliminates_previous_threshold_residual(self) -> None:
        resp = self.client.post("/explain", json=BOUNDARY_SAMPLE_32_PAYLOAD)
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertTrue(body["additivity_verified"])
        self.assertLessEqual(body["additivity_error"], 1e-12)

    def test_fifty_held_out_observations_strict_additivity(self) -> None:
        df = pd.read_csv(Path("data/ai4i2020.csv"))
        feature_cols = [
            "Air temperature [K]",
            "Process temperature [K]",
            "Rotational speed [rpm]",
            "Torque [Nm]",
            "Tool wear [min]",
            "Type",
        ]
        X = df[feature_cols]
        y = df["Machine failure"].astype(int).values
        _, X_test, _, y_test = train_test_split(
            X, y, test_size=0.20, stratify=y, random_state=42
        )
        _, X_eval, _, _ = train_test_split(
            X_test, y_test, test_size=50, stratify=y_test, random_state=42
        )

        svc = self.app.state.explainer
        probs = self.app.state.pipeline.predict_proba(X_eval)[:, svc.failure_idx]
        explanation = svc.explainer(encode_raw_features(X_eval), silent=True)
        reconstructed = np.asarray(explanation.base_values, dtype=np.float64) + np.sum(
            np.asarray(explanation.values, dtype=np.float64), axis=1
        )
        max_error = float(np.max(np.abs(probs - reconstructed)))
        self.assertLessEqual(max_error, ADDITIVITY_TOLERANCE)

    def test_explain_all_product_types_and_categorical_roundtrip(self) -> None:
        for ptype in ["H", "L", "M"]:
            with self.subTest(product_type=ptype):
                payload = {**NORMAL_PAYLOAD, "product_type": ptype}
                resp = self.client.post("/explain", json=payload)
                self.assertEqual(resp.status_code, 200)
                body = resp.json()
                self.assertEqual(body["product_type"], ptype)
                self.assertTrue(body["additivity_verified"])
                self.assertLessEqual(body["additivity_error"], ADDITIVITY_TOLERANCE)
                self.assertEqual(len(body["contributions"]), 6)

        sample_df = pd.DataFrame(
            [
                {
                    "Air temperature [K]": 298.1,
                    "Process temperature [K]": 308.6,
                    "Rotational speed [rpm]": 1500.0,
                    "Torque [Nm]": 40.0,
                    "Tool wear [min]": 100.0,
                    "Type": ptype,
                }
                for ptype in ["H", "L", "M"]
            ]
        )
        decoded = decode_raw_features(encode_raw_features(sample_df))
        pd.testing.assert_frame_equal(decoded, sample_df)

    def test_explain_rejects_invalid_inputs_cleanly(self) -> None:
        raw_nan = '{"product_type":"M","air_temp":NaN,"process_temp":308.6,"rotational_speed":1500,"torque":40,"tool_wear":100}'
        resp_nan = self.client.post(
            "/explain",
            content=raw_nan,
            headers={"Content-Type": "application/json"},
        )
        self.assertEqual(resp_nan.status_code, 422)

        for bad_payload in [
            {**NORMAL_PAYLOAD, "air_temp": True},
            {**NORMAL_PAYLOAD, "torque": -1},
            {**NORMAL_PAYLOAD, "tool_wear": ""},
            {**NORMAL_PAYLOAD, "product_type": "INVALID"},
        ]:
            resp = self.client.post("/explain", json=bad_payload)
            self.assertEqual(resp.status_code, 422)

    def test_explain_unavailable_when_shap_missing_or_dataset_missing(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_dir:
            with patch("backend.explainer.shap", None):
                degraded_app = create_app(storage_dir=Path(tmp_dir) / "s1")
                with TestClient(degraded_app) as client:
                    health = client.get("/health")
                    self.assertEqual(health.status_code, 200)
                    self.assertFalse(health.json()["explainer_loaded"])
                    self.assertEqual(
                        client.post("/predict", json=NORMAL_PAYLOAD).status_code, 200
                    )
                    exp_resp = client.post("/explain", json=NORMAL_PAYLOAD)
                    self.assertEqual(exp_resp.status_code, 503)
                    self.assertIn("unavailable", exp_resp.json()["detail"].lower())

            missing_csv_app = create_app(
                csv_path=Path("data/missing_ai4i.csv"),
                storage_dir=Path(tmp_dir) / "s2",
            )
            with TestClient(missing_csv_app) as client:
                exp_resp = client.post("/explain", json=NORMAL_PAYLOAD)
                self.assertEqual(exp_resp.status_code, 503)

    def test_explain_returns_500_on_shap_runtime_or_additivity_error(self) -> None:
        with patch.object(
            self.app.state.explainer,
            "explainer",
            side_effect=RuntimeError("simulated shap error"),
        ):
            resp = self.client.post("/explain", json=NORMAL_PAYLOAD)
            self.assertEqual(resp.status_code, 500)
            self.assertIn("computation failed", resp.json()["detail"].lower())

        # Corrupted SHAP values on failure sample must trigger additivity failure (HTTP 500)
        corrupted = shap.Explanation(
            values=np.zeros((1, 6), dtype=np.float64),
            base_values=np.array([0.069168], dtype=np.float64),
        )
        with patch.object(
            self.app.state.explainer,
            "explainer",
            return_value=corrupted,
        ):
            resp = self.client.post("/explain", json=FAILURE_PAYLOAD)
            self.assertEqual(resp.status_code, 500)
            self.assertIn("additivity", resp.json()["detail"].lower())


if __name__ == "__main__":
    unittest.main()
