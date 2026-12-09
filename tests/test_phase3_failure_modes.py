"""Phase 3 multi-label failure-mode prediction test suite."""

from __future__ import annotations

import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from backend.failure_modes import (
    EXPECTED_FEATURE_ORDER,
    FAILURE_MODE_CODES,
    FORBIDDEN_LEAKAGE_COLUMNS,
    FailureModeService,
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

MULTI_MODE_PWF_OSF_PAYLOAD = {
    "product_type": "L",
    "air_temp": 298.9,
    "process_temp": 309.0,
    "rotational_speed": 1410,
    "torque": 65.7,
    "tool_wear": 191,
}

TWF_HIGH_WEAR_PAYLOAD = {
    "product_type": "L",
    "air_temp": 298.6,
    "process_temp": 309.8,
    "rotational_speed": 1520,
    "torque": 38.0,
    "tool_wear": 235,
}


class Phase3FailureModeTests(unittest.TestCase):
    """Verify multi-label failure-mode models, leakage guards, thresholds, and API."""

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

    def test_all_five_artifacts_load_and_health_reports_ready(self) -> None:
        resp = self.client.get("/health")
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertTrue(body["failure_modes_loaded"])
        self.assertEqual(body["failure_modes_count"], 5)
        self.assertIsNone(body["failure_modes_error"])

        svc: FailureModeService = self.app.state.failure_modes
        self.assertEqual(set(svc.pipelines.keys()), set(FAILURE_MODE_CODES))

    def test_six_feature_order_and_leakage_prevention(self) -> None:
        svc: FailureModeService = self.app.state.failure_modes
        for code, pipe in svc.pipelines.items():
            with self.subTest(mode=code):
                feat_in = list(pipe.named_steps["preprocessor"].feature_names_in_)
                self.assertEqual(feat_in, EXPECTED_FEATURE_ORDER)
                self.assertTrue(set(feat_in).isdisjoint(FORBIDDEN_LEAKAGE_COLUMNS))

        # Verify leakage guard rejects a pipeline with forbidden target column
        class _FakePreprocessor:
            feature_names_in_ = [*EXPECTED_FEATURE_ORDER, "Machine failure"]

        class _FakePipeline:
            named_steps = {"preprocessor": _FakePreprocessor()}

        with self.assertRaises(ValueError):
            FailureModeService._validate_pipeline_features("HDF", _FakePipeline())

    def test_normal_observation_predicts_no_active_modes_and_unnormalized_sum(self) -> None:
        resp = self.client.post("/predict-failure-modes", json=NORMAL_PAYLOAD)
        self.assertEqual(resp.status_code, 200)
        body = resp.json()

        self.assertEqual(len(body["predictions"]), 5)
        self.assertEqual(body["predicted_modes"], [])
        self.assertEqual(body["active_predicted_count"], 0)
        prob_sum = sum(p["probability"] for p in body["predictions"])
        # Independent probabilities on a normal record sum far below 100%.
        self.assertLess(prob_sum, 20.0)
        self.assertIn("373", body["coexistence_note"])
        self.assertIn("339", body["coexistence_note"])

    def test_multilabel_coexistence_and_independent_probabilities(self) -> None:
        resp = self.client.post("/predict-failure-modes", json=MULTI_MODE_PWF_OSF_PAYLOAD)
        self.assertEqual(resp.status_code, 200)
        body = resp.json()

        self.assertIn("PWF", body["predicted_modes"])
        self.assertIn("OSF", body["predicted_modes"])
        self.assertGreaterEqual(body["active_predicted_count"], 2)

        # Simultaneous high probabilities prove probabilities are NOT normalized to 100%.
        prob_sum = sum(p["probability"] for p in body["predictions"])
        self.assertGreater(prob_sum, 150.0)

        for p in body["predictions"]:
            expected_pred = (p["probability"] / 100.0) >= p["threshold"]
            self.assertEqual(p["predicted"], expected_pred)

    def test_thresholds_reliability_and_weak_model_warnings(self) -> None:
        resp = self.client.post("/predict-failure-modes", json=TWF_HIGH_WEAR_PAYLOAD)
        self.assertEqual(resp.status_code, 200)
        by_code = {p["code"]: p for p in resp.json()["predictions"]}

        self.assertEqual(by_code["HDF"]["reliability"], "strong")
        self.assertEqual(by_code["PWF"]["reliability"], "strong")
        self.assertEqual(by_code["OSF"]["reliability"], "strong")
        self.assertEqual(by_code["TWF"]["reliability"], "weak")
        self.assertEqual(by_code["RNF"]["reliability"], "unreliable")

        # Verify OOF-selected thresholds including 0.10 for TWF
        self.assertEqual(by_code["TWF"]["threshold"], 0.10)
        self.assertEqual(by_code["RNF"]["threshold"], 0.50)

        self.assertIsNotNone(by_code["TWF"]["warning"])
        self.assertIn("false positive", by_code["TWF"]["warning"].lower())
        self.assertIsNotNone(by_code["RNF"]["warning"])
        self.assertIn("random", by_code["RNF"]["warning"].lower())

    def test_failure_modes_evaluation_endpoint_honest_metrics(self) -> None:
        resp = self.client.get("/failure-modes/evaluation")
        self.assertEqual(resp.status_code, 200)
        body = resp.json()

        self.assertEqual(body["feature_columns"], EXPECTED_FEATURE_ORDER)
        self.assertIn("Machine failure", body["excluded_columns"])
        self.assertEqual(
            body["dataset_label_facts"]["unique_machine_failure_records"], 339
        )
        self.assertEqual(
            body["dataset_label_facts"]["total_failure_mode_occurrences"], 373
        )
        self.assertEqual(
            body["dataset_label_facts"]["co_occurring_failure_mode_rows"], 24
        )

        modes = body["modes"]
        self.assertGreater(modes["HDF"]["pr_auc"], 0.80)
        self.assertGreater(modes["PWF"]["pr_auc"], 0.75)
        self.assertGreater(modes["OSF"]["pr_auc"], 0.85)
        self.assertLess(modes["TWF"]["pr_auc"], 0.25)
        self.assertLess(modes["RNF"]["pr_auc"], 0.05)

    def test_missing_artifact_returns_503_without_breaking_phase1_or_2(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            shutil.copytree(
                Path("models/failure_modes"), tmp_path / "fm", dirs_exist_ok=True
            )
            (tmp_path / "fm" / "rnf_pipeline.joblib").unlink()

            degraded_app = create_app(
                failure_modes_dir=tmp_path / "fm",
                storage_dir=tmp_path / "storage",
            )
            with TestClient(degraded_app) as client:
                health = client.get("/health")
                self.assertEqual(health.status_code, 200)
                self.assertFalse(health.json()["failure_modes_loaded"])
                self.assertEqual(health.json()["failure_modes_count"], 0)
                self.assertIn("rnf_pipeline.joblib", health.json()["failure_modes_error"])

                # Phase 1 and Phase 2 remain unaffected
                self.assertEqual(
                    client.post("/predict", json=NORMAL_PAYLOAD).status_code, 200
                )
                self.assertEqual(
                    client.post("/explain", json=NORMAL_PAYLOAD).status_code, 200
                )

                # Phase 3 endpoints fail gracefully with 503
                fm_resp = client.post("/predict-failure-modes", json=NORMAL_PAYLOAD)
                self.assertEqual(fm_resp.status_code, 503)
                eval_resp = client.get("/failure-modes/evaluation")
                self.assertEqual(eval_resp.status_code, 503)

    def test_invalid_inputs_rejected_and_runtime_error_returns_500(self) -> None:
        raw_nan = '{"product_type":"M","air_temp":NaN,"process_temp":308.6,"rotational_speed":1500,"torque":40,"tool_wear":100}'
        self.assertEqual(
            self.client.post(
                "/predict-failure-modes",
                content=raw_nan,
                headers={"Content-Type": "application/json"},
            ).status_code,
            422,
        )

        for bad in [
            {**NORMAL_PAYLOAD, "air_temp": True},
            {**NORMAL_PAYLOAD, "torque": -2},
            {**NORMAL_PAYLOAD, "tool_wear": ""},
            {**NORMAL_PAYLOAD, "product_type": "Z"},
        ]:
            self.assertEqual(
                self.client.post("/predict-failure-modes", json=bad).status_code,
                422,
            )

        with patch.object(
            self.app.state.failure_modes.pipelines["HDF"],
            "predict_proba",
            side_effect=RuntimeError("simulated failure mode crash"),
        ):
            resp = self.client.post("/predict-failure-modes", json=NORMAL_PAYLOAD)
            self.assertEqual(resp.status_code, 500)


if __name__ == "__main__":
    unittest.main()
