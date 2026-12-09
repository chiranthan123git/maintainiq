"""Stage 3 tests for persistent prediction history, association guards, pagination, and fault tolerance."""

from __future__ import annotations

import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from backend.database import get_connection, init_database, resolve_managed_path
from backend.main import create_app
from backend.registry import BASELINE_DATASET_ID, BASELINE_MODEL_ID, get_model

AI4I_NORMAL_INPUT = {
    "product_type": "M",
    "air_temp": 298.1,
    "process_temp": 308.6,
    "rotational_speed": 1500,
    "torque": 40,
    "tool_wear": 100,
}

AI4I_FAILURE_INPUT = {
    "product_type": "L",
    "air_temp": 302.5,
    "process_temp": 310.5,
    "rotational_speed": 1220,
    "torque": 68.5,
    "tool_wear": 225,
}


def _make_custom_binary_df(rows: int = 160, seed: int = 42) -> pd.DataFrame:
    """Create a small supervised binary dataset with clean signal for custom model tests."""
    rng = np.random.default_rng(seed)
    target = np.array([1 if i < 45 else 0 for i in range(rows)])
    rng.shuffle(target)

    vib = rng.normal(2.0, 0.6, rows) + target * 2.8
    temp = rng.normal(310.0, 3.0, rows) + target * 8.0
    zone = np.where(
        target == 1,
        rng.choice(["Zone_A", "Zone_B"], size=rows, p=[0.8, 0.2]),
        rng.choice(["Zone_B", "Zone_A"], size=rows, p=[0.8, 0.2]),
    )
    status = np.where(target == 1, "fault", "healthy")

    return pd.DataFrame(
        {
            "vibration_mm_s": np.round(vib, 3),
            "bearing_temp_k": np.round(temp, 3),
            "zone": zone,
            "machine_status": status,
        }
    )


class Stage3HistoryTests(unittest.TestCase):
    """Comprehensive Stage 3 verification suite inside isolated temporary storage."""

    def _upload_train_and_activate(
        self,
        client: TestClient,
        *,
        dataset_name: str = "pump_sensors",
        model_name: str = "pump_rf",
    ) -> tuple[dict, dict]:
        df = _make_custom_binary_df()
        up = client.post(
            "/custom-lab/upload",
            files={
                "file": (
                    f"{dataset_name}.csv",
                    df.to_csv(index=False).encode("utf-8"),
                    "text/csv",
                )
            },
            data={"dataset_name": dataset_name},
        )
        self.assertEqual(up.status_code, 201, msg=up.text)
        ds = up.json()

        tr = client.post(
            "/custom-lab/train",
            json={
                "dataset_id": ds["dataset_id"],
                "target_column": "machine_status",
                "selected_features": ["vibration_mm_s", "bearing_temp_k", "zone"],
                "positive_label": "fault",
                "model_name": model_name,
                "n_estimators": 30,
                "min_samples_leaf": 2,
                "random_state": 42,
            },
        )
        self.assertEqual(tr.status_code, 201, msg=tr.text)
        model = tr.json()

        act = client.post(
            "/custom-lab/activate",
            json={"model_id": model["model_id"]},
        )
        self.assertEqual(act.status_code, 200, msg=act.text)
        return ds, model

    def test_baseline_autosave_and_detail_snapshot(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            app = create_app(storage_dir=Path(tmp))
            with TestClient(app) as client:
                pred = client.post(
                    "/predict",
                    json={**AI4I_NORMAL_INPUT, "threshold": 0.45},
                )
                self.assertEqual(pred.status_code, 200, msg=pred.text)
                body = pred.json()
                self.assertTrue(body["history_saved"])
                self.assertIsNone(body["history_error"])
                pred_id = body["prediction_id"]
                self.assertIsNotNone(pred_id)
                self.assertTrue(pred_id.startswith("pred_"))

                detail_resp = client.get(f"/history/{pred_id}")
                self.assertEqual(detail_resp.status_code, 200, msg=detail_resp.text)
                detail = detail_resp.json()
                self.assertEqual(detail["prediction_id"], pred_id)
                self.assertEqual(detail["model_id"], BASELINE_MODEL_ID)
                self.assertEqual(detail["model_version"], "v1.0-baseline")
                self.assertEqual(detail["dataset_id"], BASELINE_DATASET_ID)
                self.assertEqual(detail["dataset_version"], 1)
                self.assertEqual(detail["prediction_type"], "baseline_ai4i")
                self.assertEqual(detail["predicted_class"], body["predicted_class"])
                self.assertEqual(detail["failure_probability"], body["failure_probability"])
                self.assertEqual(detail["classification_threshold"], 0.45)
                self.assertEqual(detail["inputs"]["Type"], "M")
                self.assertEqual(detail["inputs"]["Air temperature [K]"], 298.1)
                self.assertIsNone(detail["shap_explanation"])
                self.assertIsNone(detail["failure_modes"])
                self.assertTrue(detail["model_is_currently_active"])
                self.assertTrue(detail["model_artifact_available"])

    def test_custom_autosave_survives_model_switch_restart_and_missing_artifact(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            storage_path = Path(tmp)
            app1 = create_app(storage_dir=storage_path)
            with TestClient(app1) as client1:
                ds, model = self._upload_train_and_activate(client1)
                pred_resp = client1.post(
                    "/predict",
                    json={
                        "inputs": {
                            "vibration_mm_s": 5.1,
                            "bearing_temp_k": 318.4,
                            "zone": "Zone_A",
                        },
                        "threshold": 0.4,
                    },
                )
                self.assertEqual(pred_resp.status_code, 200, msg=pred_resp.text)
                custom_body = pred_resp.json()
                self.assertTrue(custom_body["history_saved"])
                custom_pred_id = custom_body["prediction_id"]

                # Switch back to AI4I baseline; original custom snapshot must never recalculate
                sw = client1.post("/custom-lab/activate", json={"model_id": BASELINE_MODEL_ID})
                self.assertEqual(sw.status_code, 200, msg=sw.text)

                # Make one baseline prediction too
                base_pred = client1.post("/predict", json=AI4I_NORMAL_INPUT)
                self.assertEqual(base_pred.status_code, 200)
                base_pred_id = base_pred.json()["prediction_id"]

            # Remove custom model artifact file on disk to test graceful unavailable-model handling
            model_row = get_model(app1.state.db_path, model["model_id"])
            artifact_file = resolve_managed_path(storage_path, model_row["artifact_path"])
            artifact_file.unlink()

            # Simulate complete backend restart
            app2 = create_app(storage_dir=storage_path)
            with TestClient(app2) as client2:
                listed = client2.get("/history").json()
                self.assertEqual(listed["total"], 2)

                custom_detail = client2.get(f"/history/{custom_pred_id}").json()
                self.assertEqual(custom_detail["model_id"], model["model_id"])
                self.assertEqual(custom_detail["model_version"], model["version"])
                self.assertEqual(custom_detail["dataset_id"], ds["dataset_id"])
                self.assertEqual(custom_detail["dataset_version"], ds["version"])
                self.assertEqual(custom_detail["prediction_type"], "custom_binary")
                self.assertEqual(custom_detail["target_column"], "machine_status")
                self.assertEqual(custom_detail["positive_label"], "fault")
                self.assertEqual(custom_detail["failure_probability"], custom_body["failure_probability"])
                self.assertEqual(custom_detail["inputs"]["vibration_mm_s"], 5.1)
                self.assertFalse(custom_detail["model_is_currently_active"])
                self.assertFalse(custom_detail["model_artifact_available"])

                base_detail = client2.get(f"/history/{base_pred_id}").json()
                self.assertEqual(base_detail["model_id"], BASELINE_MODEL_ID)
                self.assertTrue(base_detail["model_is_currently_active"])

    def test_non_destructive_database_migration_preserves_existing_registry(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            storage_path = Path(tmp)
            app1 = create_app(storage_dir=storage_path)
            with TestClient(app1) as client1:
                ds, model = self._upload_train_and_activate(client1)
                db_path = app1.state.db_path

            # Simulate a pre-Stage-3 SQLite database with user_version=0 and no prediction_history table
            conn = get_connection(db_path)
            try:
                conn.execute("DROP TABLE prediction_history;")
                conn.execute("PRAGMA user_version = 0;")
                conn.commit()
            finally:
                conn.close()

            # Re-run init + create_app; registry must stay intact and prediction_history restored
            init_database(db_path)
            app2 = create_app(storage_dir=storage_path)
            with TestClient(app2) as client2:
                ds_resp = client2.get(f"/custom-lab/datasets/{ds['dataset_id']}")
                self.assertEqual(ds_resp.status_code, 200)
                mod_resp = client2.get(f"/custom-lab/models/{model['model_id']}")
                self.assertEqual(mod_resp.status_code, 200)
                hist_resp = client2.get("/history")
                self.assertEqual(hist_resp.status_code, 200)
                self.assertEqual(hist_resp.json()["total"], 0)

            conn = sqlite3.connect(str(db_path))
            try:
                version = conn.execute("PRAGMA user_version;").fetchone()[0]
                self.assertEqual(version, 2)
            finally:
                conn.close()

    def test_shap_and_failure_mode_attachment_deduplication_and_guards(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            app = create_app(storage_dir=Path(tmp))
            with TestClient(app) as client:
                # Plain /explain without prediction_id preserves Phase 2 stateless behavior
                plain_expl = client.post("/explain", json=AI4I_NORMAL_INPUT)
                self.assertEqual(plain_expl.status_code, 200)
                self.assertIsNone(plain_expl.json()["prediction_id"])
                self.assertFalse(plain_expl.json()["history_attached"])
                self.assertEqual(client.get("/history").json()["total"], 0)

                # Create one baseline prediction
                pred_resp = client.post(
                    "/predict",
                    json={**AI4I_FAILURE_INPUT, "threshold": 0.5},
                )
                self.assertEqual(pred_resp.status_code, 200)
                pred_id = pred_resp.json()["prediction_id"]

                # Association guard: mismatched input -> 409
                bad_input = client.post(
                    f"/explain?prediction_id={pred_id}",
                    json={**AI4I_FAILURE_INPUT, "torque": 12.0},
                )
                self.assertEqual(bad_input.status_code, 409)

                # Association guard: mismatched threshold -> 409
                bad_thresh = client.post(
                    f"/explain?prediction_id={pred_id}",
                    json={**AI4I_FAILURE_INPUT, "threshold": 0.75},
                )
                self.assertEqual(bad_thresh.status_code, 409)

                # Attach SHAP cleanly twice via /explain?prediction_id=... (no duplicates)
                expl1 = client.post(f"/explain?prediction_id={pred_id}", json=AI4I_FAILURE_INPUT)
                self.assertEqual(expl1.status_code, 200, msg=expl1.text)
                self.assertTrue(expl1.json()["history_attached"])
                self.assertEqual(expl1.json()["prediction_id"], pred_id)

                expl2 = client.post(f"/explain?prediction_id={pred_id}", json=AI4I_FAILURE_INPUT)
                self.assertEqual(expl2.status_code, 200)
                self.assertEqual(client.get("/history").json()["total"], 1)

                # Attach failure modes via /predict-failure-modes?prediction_id=...
                bad_fm = client.post(
                    f"/predict-failure-modes?prediction_id={pred_id}",
                    json={**AI4I_FAILURE_INPUT, "air_temp": 299.0},
                )
                self.assertEqual(bad_fm.status_code, 409)

                fm_ok = client.post(
                    f"/predict-failure-modes?prediction_id={pred_id}",
                    json=AI4I_FAILURE_INPUT,
                )
                self.assertEqual(fm_ok.status_code, 200, msg=fm_ok.text)
                self.assertTrue(fm_ok.json()["history_attached"])
                self.assertEqual(client.get("/history").json()["total"], 1)

                detail = client.get(f"/history/{pred_id}").json()
                self.assertTrue(detail["has_shap"])
                self.assertIsNotNone(detail["shap_explanation"])
                self.assertTrue(detail["has_failure_modes"])
                self.assertIsNotNone(detail["failure_modes"])

                # Now test dedicated POST /history/{id}/shap & /failure-modes + active-model mismatch
                pred2 = client.post("/predict", json=AI4I_NORMAL_INPUT).json()["prediction_id"]
                expl_direct = client.post(f"/history/{pred2}/shap")
                self.assertEqual(expl_direct.status_code, 200, msg=expl_direct.text)
                self.assertTrue(expl_direct.json()["history_attached"])

                fm_direct = client.post(f"/history/{pred2}/failure-modes")
                self.assertEqual(fm_direct.status_code, 200, msg=fm_direct.text)
                self.assertTrue(fm_direct.json()["history_attached"])

                # Train & activate custom model, verify baseline record cannot be modified while custom active
                _, custom_model = self._upload_train_and_activate(client)
                mismatch_attach = client.post(f"/history/{pred2}/shap")
                self.assertEqual(mismatch_attach.status_code, 409)
                mismatch_fm = client.post(f"/history/{pred2}/failure-modes")
                self.assertEqual(mismatch_fm.status_code, 409)

                # Create custom prediction and verify failure modes strictly rejected
                custom_pred_id = client.post(
                    "/predict",
                    json={
                        "inputs": {
                            "vibration_mm_s": 2.2,
                            "bearing_temp_k": 310.0,
                            "zone": "Zone_B",
                        }
                    },
                ).json()["prediction_id"]
                custom_fm_block = client.post(f"/history/{custom_pred_id}/failure-modes")
                self.assertEqual(custom_fm_block.status_code, 409)

                custom_shap_ok = client.post(f"/history/{custom_pred_id}/shap")
                self.assertEqual(custom_shap_ok.status_code, 200, msg=custom_shap_ok.text)
                self.assertTrue(custom_shap_ok.json()["history_attached"])

                # Train v2 of the same custom model name (different model_id & version), verify v1 attachment blocked!
                tr_v2 = client.post(
                    "/custom-lab/train",
                    json={
                        "dataset_id": custom_model["dataset_id"],
                        "target_column": "machine_status",
                        "selected_features": ["vibration_mm_s", "bearing_temp_k", "zone"],
                        "positive_label": "fault",
                        "model_name": "pump_rf",
                        "n_estimators": 25,
                        "min_samples_leaf": 2,
                        "random_state": 7,
                    },
                ).json()
                client.post("/custom-lab/activate", json={"model_id": tr_v2["model_id"]})
                version_mismatch = client.post(f"/history/{custom_pred_id}/shap")
                self.assertEqual(version_mismatch.status_code, 409)

    def test_failed_requests_not_saved_and_db_failure_fault_tolerant(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            app = create_app(storage_dir=Path(tmp))
            with TestClient(app) as client:
                # 1. Invalid inputs (422) must never create history records
                bad_nan = client.post(
                    "/predict",
                    content=json.dumps({**AI4I_NORMAL_INPUT, "air_temp": "nan"}),
                    headers={"Content-Type": "application/json"},
                )
                self.assertEqual(bad_nan.status_code, 422)
                self.assertEqual(client.get("/history").json()["total"], 0)

                bad_bool = client.post(
                    "/predict",
                    json={**AI4I_NORMAL_INPUT, "torque": True},
                )
                self.assertEqual(bad_bool.status_code, 422)
                self.assertEqual(client.get("/history").json()["total"], 0)

                # 2. Internal inference error (500) must never create history records
                with patch("backend.main.predict_observation", side_effect=RuntimeError("boom")):
                    fail_inf = client.post("/predict", json=AI4I_NORMAL_INPUT)
                self.assertEqual(fail_inf.status_code, 500)
                self.assertEqual(client.get("/history").json()["total"], 0)

                # 3. DB failure during /predict must NOT break prediction response
                with patch(
                    "backend.main.create_prediction_record",
                    side_effect=RuntimeError(f"sqlite write error at {tmp}/secret.db"),
                ):
                    ok_pred = client.post("/predict", json=AI4I_NORMAL_INPUT)
                self.assertEqual(ok_pred.status_code, 200, msg=ok_pred.text)
                body = ok_pred.json()
                self.assertEqual(body["predicted_class"], "Normal")
                self.assertFalse(body["history_saved"])
                self.assertIsNone(body["prediction_id"])
                self.assertIsNotNone(body["history_error"])
                self.assertNotIn(str(tmp), body["history_error"])

                # 4. DB failure during /explain?prediction_id=... still returns SHAP
                saved_pred_id = client.post("/predict", json=AI4I_NORMAL_INPUT).json()["prediction_id"]
                with patch(
                    "backend.main.attach_shap_to_record",
                    side_effect=RuntimeError("sqlite locked"),
                ):
                    expl_partial = client.post(
                        f"/explain?prediction_id={saved_pred_id}",
                        json=AI4I_NORMAL_INPUT,
                    )
                self.assertEqual(expl_partial.status_code, 200)
                expl_body = expl_partial.json()
                self.assertFalse(expl_body["history_attached"])
                self.assertIn("attaching to history failed", expl_body["history_error"])
                self.assertTrue(expl_body["additivity_verified"])

    def test_search_filters_pagination_and_deletion(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            app = create_app(storage_dir=Path(tmp))
            with TestClient(app) as client:
                created_ids: list[str] = []
                for idx in range(21):
                    payload = (
                        {**AI4I_FAILURE_INPUT, "torque": 65.0 + idx * 0.2}
                        if idx % 3 == 0
                        else {**AI4I_NORMAL_INPUT, "air_temp": 298.0 + idx * 0.05}
                    )
                    res = client.post("/predict", json=payload)
                    self.assertEqual(res.status_code, 200)
                    created_ids.append(res.json()["prediction_id"])

                # Attach SHAP to one record
                client.post(f"/history/{created_ids[0]}/shap")

                # Add 2 custom predictions
                _, custom_model = self._upload_train_and_activate(client)
                for val in (1.5, 5.2):
                    res = client.post(
                        "/predict",
                        json={
                            "inputs": {
                                "vibration_mm_s": val,
                                "bearing_temp_k": 312.0,
                                "zone": "Zone_A",
                            }
                        },
                    )
                    self.assertEqual(res.status_code, 200)
                    created_ids.append(res.json()["prediction_id"])

                # Switch back to baseline and check pagination across 23 records
                client.post("/custom-lab/activate", json={"model_id": BASELINE_MODEL_ID})

                page1 = client.get("/history?limit=10&offset=0").json()
                self.assertEqual(page1["total"], 23)
                self.assertEqual(len(page1["items"]), 10)
                self.assertTrue(page1["has_more"])
                # Chronological descending & lightweight list summary without heavy blobs
                self.assertEqual(page1["items"][0]["prediction_id"], created_ids[-1])
                self.assertNotIn("shap_explanation", page1["items"][0])
                self.assertNotIn("failure_modes", page1["items"][0])

                page3 = client.get("/history?limit=10&offset=20").json()
                self.assertEqual(len(page3["items"]), 3)
                self.assertFalse(page3["has_more"])

                # Filter checks
                only_custom = client.get("/history?prediction_type=custom_binary").json()
                self.assertEqual(only_custom["total"], 2)

                only_shap = client.get("/history?has_shap=true").json()
                self.assertEqual(only_shap["total"], 1)
                self.assertEqual(only_shap["items"][0]["prediction_id"], created_ids[0])

                # SQL LIKE wildcards in search query must not match everything
                wildcard_search = client.get("/history?q=%25_not_here").json()
                self.assertEqual(wildcard_search["total"], 0)

                by_model_filter = client.get(
                    f"/history?model_id={custom_model['model_id']}"
                ).json()
                self.assertEqual(by_model_filter["total"], 2)

                filters_meta = client.get("/history/filters").json()
                self.assertGreaterEqual(len(filters_meta["models"]), 2)

                # Invalid / missing record error codes
                self.assertEqual(client.get("/history/not$valid").status_code, 400)
                self.assertEqual(client.get("/history/pred_does_not_exist").status_code, 404)
                self.assertEqual(client.delete("/history/pred_does_not_exist").status_code, 404)

                # Individual deletion clears both prediction & attached SHAP consistently
                del_resp = client.delete(f"/history/{created_ids[0]}")
                self.assertEqual(del_resp.status_code, 200)
                self.assertTrue(del_resp.json()["deleted"])

                self.assertEqual(client.get(f"/history/{created_ids[0]}").status_code, 404)
                self.assertEqual(client.delete(f"/history/{created_ids[0]}").status_code, 404)
                self.assertEqual(client.post(f"/history/{created_ids[0]}/shap").status_code, 404)
                self.assertEqual(client.post(f"/history/{created_ids[0]}/failure-modes").status_code, 404)
                self.assertEqual(client.get("/history").json()["total"], 22)


if __name__ == "__main__":
    unittest.main()
