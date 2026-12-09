"""Stage 2A black-box tests for persistent storage, SQLite registry, versioning, integrity, and cleanup."""

from __future__ import annotations

import hashlib
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from backend.database import resolve_managed_path
from backend.main import PROJECT_ROOT, create_app
from backend.registry import (
    BASELINE_DATASET_ID,
    BASELINE_MODEL_ID,
    load_registered_model_artifact,
)

EXPECTED_RF_SHA256 = "b3adb0213dfb5aa7caaf76ff5d687df6421a9a28143d72dab55559aad2bf7cb9"
EXPECTED_CSV_SHA256 = "dc6630cd9b1f0f853922fad78a1b6436570d3f1ec863f1dd5c4340ac56bc8a8e"


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest().lower()


def _make_sample_df(rows: int = 120, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    y = np.array([1 if i < 30 else 0 for i in range(rows)])
    return pd.DataFrame(
        {
            "f1": rng.normal(10.0, 2.0, rows) + y * 2.5,
            "f2": rng.normal(40.0, 4.0, rows),
            "target": y,
        }
    )


class Stage2AStorageRegistryTests(unittest.TestCase):
    """Verify storage layout, versioning, persistence across restarts, integrity, and cleanup."""

    def test_env_var_storage_override_layout_and_baseline_seeding(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            env_storage = Path(tmp_dir) / "env_storage"
            with patch.dict(os.environ, {"PREDICTIVE_MAINTENANCE_STORAGE_DIR": str(env_storage)}):
                app = create_app()
                with TestClient(app) as client:
                    for sub in ("database", "datasets", "models", "reports"):
                        self.assertTrue((env_storage / sub).is_dir(), msg=f"Missing {sub}/")
                    self.assertTrue((env_storage / "database" / "app.db").is_file())

                    health = client.get("/health")
                    self.assertEqual(health.status_code, 200)
                    hbody = health.json()
                    self.assertTrue(hbody["storage_ready"])
                    self.assertTrue(hbody["database_ok"])
                    self.assertIsNone(hbody["storage_error"])
                    self.assertEqual(hbody["active_dataset_id"], BASELINE_DATASET_ID)
                    self.assertEqual(hbody["active_model_id"], BASELINE_MODEL_ID)

                    ds_list = client.get("/custom-lab/datasets")
                    self.assertEqual(ds_list.status_code, 200)
                    datasets = ds_list.json()["datasets"]
                    self.assertTrue(any(d["dataset_id"] == BASELINE_DATASET_ID and d["is_baseline"] for d in datasets))

                    mdl_list = client.get("/custom-lab/models")
                    self.assertEqual(mdl_list.status_code, 200)
                    models = mdl_list.json()["models"]
                    baseline_models = [m for m in models if m["model_id"] == BASELINE_MODEL_ID]
                    self.assertEqual(len(baseline_models), 1)
                    self.assertTrue(baseline_models[0]["is_baseline"])
                    self.assertEqual(baseline_models[0]["storage_scope"], "baseline")
                    self.assertTrue(baseline_models[0]["failure_modes_supported"])

                    baseline_detail = client.get(f"/custom-lab/models/{BASELINE_MODEL_ID}").json()
                    self.assertFalse(baseline_detail["has_shap_background"])

    def test_monotonic_dataset_and_model_versioning_and_filtering(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            storage_root = Path(tmp_dir) / "storage"
            app = create_app(storage_dir=storage_root)
            with TestClient(app) as client:
                df1 = _make_sample_df(120, seed=1)
                df2 = _make_sample_df(125, seed=2)

                up1 = client.post(
                    "/custom-lab/upload",
                    files={"file": ("batch.csv", df1.to_csv(index=False).encode("utf-8"), "text/csv")},
                    data={"dataset_name": "Sensor_Batch"},
                )
                self.assertEqual(up1.status_code, 201, msg=up1.text)
                ds1 = up1.json()
                self.assertEqual(ds1["name"], "sensor_batch")
                self.assertEqual(ds1["version"], 1)

                up2 = client.post(
                    "/custom-lab/upload",
                    files={"file": ("batch.csv", df2.to_csv(index=False).encode("utf-8"), "text/csv")},
                    data={"dataset_name": "Sensor_Batch"},
                )
                self.assertEqual(up2.status_code, 201, msg=up2.text)
                ds2 = up2.json()
                self.assertEqual(ds2["name"], "sensor_batch")
                self.assertEqual(ds2["version"], 2)
                self.assertNotEqual(ds1["dataset_id"], ds2["dataset_id"])

                # Train twice on ds1 -> v1, v2
                m1 = client.post(
                    "/custom-lab/train",
                    json={
                        "dataset_id": ds1["dataset_id"],
                        "target_column": "target",
                        "selected_features": ["f1", "f2"],
                        "n_estimators": 20,
                        "random_state": 42,
                    },
                )
                self.assertEqual(m1.status_code, 201, msg=m1.text)
                m1_body = m1.json()
                self.assertEqual(m1_body["version"], "v1")
                self.assertEqual(m1_body["version_num"], 1)

                m2 = client.post(
                    "/custom-lab/train",
                    json={
                        "dataset_id": ds1["dataset_id"],
                        "target_column": "target",
                        "selected_features": ["f1", "f2"],
                        "n_estimators": 25,
                        "random_state": 7,
                    },
                )
                self.assertEqual(m2.status_code, 201, msg=m2.text)
                m2_body = m2.json()
                self.assertEqual(m2_body["version"], "v2")
                self.assertEqual(m2_body["version_num"], 2)

                filtered = client.get("/custom-lab/models", params={"dataset_id": ds1["dataset_id"]})
                self.assertEqual(filtered.status_code, 200)
                filtered_ids = [m["model_id"] for m in filtered.json()["models"]]
                self.assertEqual(filtered_ids, [m2_body["model_id"], m1_body["model_id"]])

                all_models = client.get("/custom-lab/models").json()["models"]
                all_ids = {m["model_id"] for m in all_models}
                self.assertTrue({BASELINE_MODEL_ID, m1_body["model_id"], m2_body["model_id"]}.issubset(all_ids))

    def test_persistence_across_full_app_restart(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            storage_root = Path(tmp_dir) / "storage"
            df = _make_sample_df(120, seed=17)

            app1 = create_app(storage_dir=storage_root)
            with TestClient(app1) as client1:
                up = client1.post(
                    "/custom-lab/upload",
                    files={"file": ("persist.csv", df.to_csv(index=False).encode("utf-8"), "text/csv")},
                )
                self.assertEqual(up.status_code, 201)
                ds_payload = up.json()

                tr = client1.post(
                    "/custom-lab/train",
                    json={
                        "dataset_id": ds_payload["dataset_id"],
                        "target_column": "target",
                        "selected_features": ["f1", "f2"],
                        "n_estimators": 20,
                        "random_state": 42,
                    },
                )
                self.assertEqual(tr.status_code, 201)
                mdl_payload = tr.json()

            # Brand-new FastAPI app pointing at the same storage directory
            app2 = create_app(storage_dir=storage_root)
            with TestClient(app2) as client2:
                h = client2.get("/health").json()
                self.assertTrue(h["storage_ready"])
                self.assertEqual(h["active_dataset_id"], BASELINE_DATASET_ID)
                self.assertEqual(h["active_model_id"], BASELINE_MODEL_ID)

                ds_after = client2.get(f"/custom-lab/datasets/{ds_payload['dataset_id']}")
                self.assertEqual(ds_after.status_code, 200)
                self.assertEqual(ds_after.json(), ds_payload)

                mdl_after = client2.get(f"/custom-lab/models/{mdl_payload['model_id']}")
                self.assertEqual(mdl_after.status_code, 200)
                self.assertEqual(mdl_after.json(), mdl_payload)

                tr_after = client2.get(f"/custom-lab/training/{mdl_payload['model_id']}")
                self.assertEqual(tr_after.status_code, 200)
                self.assertEqual(tr_after.json()["metrics"], mdl_payload["metrics"])
                self.assertEqual(tr_after.json()["warnings"], mdl_payload["warnings"])
                self.assertTrue(tr_after.json()["artifact_available"])

    def test_artifact_integrity_sha256_and_managed_path_containment(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            storage_root = Path(tmp_dir) / "storage"
            db_path = storage_root / "database" / "app.db"
            df = _make_sample_df(120, seed=33)

            app = create_app(storage_dir=storage_root)
            with TestClient(app) as client:
                up = client.post(
                    "/custom-lab/upload",
                    files={"file": ("integrity.csv", df.to_csv(index=False).encode("utf-8"), "text/csv")},
                )
                self.assertEqual(up.status_code, 201)
                ds_id = up.json()["dataset_id"]

                tr = client.post(
                    "/custom-lab/train",
                    json={
                        "dataset_id": ds_id,
                        "target_column": "target",
                        "selected_features": ["f1", "f2"],
                        "n_estimators": 20,
                        "random_state": 42,
                    },
                )
                self.assertEqual(tr.status_code, 201)
                model_id = tr.json()["model_id"]

                # Valid custom artifact loads and predicts cleanly
                pipe = load_registered_model_artifact(db_path, storage_root, model_id)
                preds = pipe.predict(df[["f1", "f2"]].head(5))
                self.assertEqual(len(preds), 5)

                # Reject baseline & unregistered IDs
                with self.assertRaises(ValueError):
                    load_registered_model_artifact(db_path, storage_root, BASELINE_MODEL_ID)
                with self.assertRaises(FileNotFoundError):
                    load_registered_model_artifact(db_path, storage_root, "mdl_does_not_exist")

                # Tamper with pipeline.joblib -> SHA-256 mismatch raises ValueError
                artifact_path = storage_root / "models" / model_id / "pipeline.joblib"
                artifact_path.write_bytes(artifact_path.read_bytes() + b"tamper")
                with self.assertRaises(ValueError):
                    load_registered_model_artifact(db_path, storage_root, model_id)

            # Path containment helper checks
            unsafe_rel_paths = [
                "",
                "   ",
                "../escape.joblib",
                "models/../../escape.joblib",
                "models\\mdl_1\\pipeline.joblib",
                "C:models/mdl_1/pipeline.joblib",
                "C:\\models\\mdl_1\\pipeline.joblib",
                "/etc/passwd",
                "models/mdl_1\x00/pipeline.joblib",
                ".",
            ]
            for bad_path in unsafe_rel_paths:
                with self.subTest(bad_path=repr(bad_path)):
                    with self.assertRaises(ValueError):
                        resolve_managed_path(storage_root, bad_path)

    def test_upload_db_failure_cleans_up_dataset_dir_and_preserves_baseline_hashes(self) -> None:
        rf_path = PROJECT_ROOT / "models" / "rf_pipeline.joblib"
        csv_path = PROJECT_ROOT / "data" / "ai4i2020.csv"
        self.assertEqual(_sha256_file(rf_path), EXPECTED_RF_SHA256)
        self.assertEqual(_sha256_file(csv_path), EXPECTED_CSV_SHA256)

        with tempfile.TemporaryDirectory() as tmp_dir:
            storage_root = Path(tmp_dir) / "storage"
            app = create_app(storage_dir=storage_root)
            with TestClient(app) as client:
                df = _make_sample_df(120, seed=9)
                with patch(
                    "backend.dataset_service.register_dataset",
                    side_effect=RuntimeError("simulated sqlite failure"),
                ):
                    resp = client.post(
                        "/custom-lab/upload",
                        files={"file": ("db_fail.csv", df.to_csv(index=False).encode("utf-8"), "text/csv")},
                    )
                self.assertEqual(resp.status_code, 500)
                leftovers = list((storage_root / "datasets").iterdir())
                self.assertEqual(leftovers, [], msg=f"Leftover dataset dirs: {leftovers}")

                # Phase 1 baseline prediction still works normally
                pred = client.post(
                    "/predict",
                    json={
                        "product_type": "M",
                        "air_temp": 298.1,
                        "process_temp": 308.6,
                        "rotational_speed": 1500,
                        "torque": 40,
                        "tool_wear": 100,
                    },
                )
                self.assertEqual(pred.status_code, 200)
                self.assertEqual(pred.json()["predicted_class"], "Normal")

        self.assertEqual(_sha256_file(rf_path), EXPECTED_RF_SHA256)
        self.assertEqual(_sha256_file(csv_path), EXPECTED_CSV_SHA256)


if __name__ == "__main__":
    unittest.main()
