"""Phase 4 evaluation API contract and Phase 1-3 preservation tests."""

from __future__ import annotations

import json
import unittest

from fastapi.testclient import TestClient

from backend.main import create_app


class Phase4EvaluationContractTests(unittest.TestCase):
    """Verify live evaluation endpoints satisfy Model Evaluation dashboard requirements."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.app = create_app()
        cls._ctx = TestClient(cls.app)
        cls.client = cls._ctx.__enter__()

    @classmethod
    def tearDownClass(cls) -> None:
        cls._ctx.__exit__(None, None, None)

    def test_overall_evaluation_contract_and_threshold_invariants(self) -> None:
        resp = self.client.get("/evaluation")
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        json.dumps(body, allow_nan=False)

        self.assertEqual(body["dataset"]["total_rows"], 10000)
        self.assertEqual(body["dataset"]["test_rows"], 2000)
        self.assertEqual(body["dataset"]["test_failures"], 68)

        for key in ("logistic_regression", "random_forest"):
            model = body["models"][key]
            self.assertEqual(len(model["threshold_sweep"]), 91)
            self.assertGreater(len(model["roc_curve"]["points"]), 50)
            self.assertGreater(len(model["pr_curve"]["points"]), 50)
            for point in model["threshold_sweep"]:
                self.assertEqual(
                    point["tn"] + point["fp"] + point["fn"] + point["tp"], 2000
                )
                self.assertEqual(point["tp"] + point["fn"], 68)

        # Verify notes required by dashboard disclaimers exist
        self.assertIn("threshold_and_calibration", body["notes"])
        self.assertIn("error_tradeoff", body["notes"])
        self.assertIn("curve_computation", body["notes"])

    def test_failure_modes_evaluation_separation_and_completeness(self) -> None:
        resp = self.client.get("/failure-modes/evaluation")
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        json.dumps(body, allow_nan=False)

        self.assertEqual(body["split"]["test_rows"], 2000)
        self.assertEqual(set(body["modes"].keys()), {"HDF", "PWF", "OSF", "TWF", "RNF"})
        for code, entry in body["modes"].items():
            with self.subTest(mode=code):
                for key in ("metrics_at_selected_threshold", "metrics_at_default_threshold"):
                    m = entry[key]
                    self.assertEqual(m["tn"] + m["fp"] + m["fn"] + m["tp"], 2000)
                    self.assertEqual(
                        m["tp"] + m["fn"], entry["sample_counts"]["test_positive"]
                    )

    def test_existing_phase1_to_3_endpoints_remain_operational(self) -> None:
        self.assertEqual(self.client.get("/health").status_code, 200)
        self.assertEqual(self.client.get("/analytics").status_code, 200)

        sample = {
            "product_type": "M",
            "air_temp": 298.1,
            "process_temp": 308.6,
            "rotational_speed": 1500,
            "torque": 40,
            "tool_wear": 100,
        }
        self.assertEqual(self.client.post("/predict", json=sample).status_code, 200)
        self.assertEqual(self.client.post("/explain", json=sample).status_code, 200)
        self.assertEqual(
            self.client.post("/predict-failure-modes", json=sample).status_code, 200
        )


if __name__ == "__main__":
    unittest.main()
