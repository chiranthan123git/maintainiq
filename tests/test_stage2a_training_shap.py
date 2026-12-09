"""Stage 2A black-box tests for leakage-safe training, evaluation, imbalance warnings, SHAP, and failure recovery."""

from __future__ import annotations

import json
import re
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

from backend.main import PROJECT_ROOT, create_app
from backend.registry import load_registered_model_artifact

_WINDOWS_PATH_RE = re.compile(r"[A-Za-z]:[\\/]")
_POSIX_ABS_RE = re.compile(r"/(?:home|Users|var|tmp|opt|srv|app|etc)/")


def _assert_no_os_paths(
    test_case: unittest.TestCase,
    payload: object,
    *,
    storage_root: Path,
) -> None:
    text = payload if isinstance(payload, str) else json.dumps(payload, allow_nan=False)
    for forbidden in (
        str(storage_root),
        storage_root.as_posix(),
        str(PROJECT_ROOT),
        PROJECT_ROOT.as_posix(),
    ):
        test_case.assertNotIn(forbidden, text, msg=f"Leaked path fragment: {forbidden}")
    test_case.assertIsNone(_WINDOWS_PATH_RE.search(text), msg=f"Leaked Windows path: {text}")
    test_case.assertIsNone(_POSIX_ABS_RE.search(text), msg=f"Leaked POSIX path: {text}")


def _upload_df(client: TestClient, df: pd.DataFrame, filename: str = "train.csv") -> str:
    resp = client.post(
        "/custom-lab/upload",
        files={"file": (filename, df.to_csv(index=False).encode("utf-8"), "text/csv")},
    )
    if resp.status_code != 201:
        raise AssertionError(f"Upload failed ({resp.status_code}): {resp.text}")
    return resp.json()["dataset_id"]


class Stage2ATrainingShapTests(unittest.TestCase):
    """Verify leakage-free splits, held-out evaluation, imbalance warnings, SHAP, and error recovery."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.storage_root = Path(self._tmp.name) / "storage"
        self.app = create_app(storage_dir=self.storage_root)
        self._ctx = TestClient(self.app)
        self.client = self._ctx.__enter__()
        self.db_path = self.storage_root / "database" / "app.db"

    def tearDown(self) -> None:
        self._ctx.__exit__(None, None, None)
        self._tmp.cleanup()

    def test_successful_training_and_status_retrieval_endpoints(self) -> None:
        rng = np.random.default_rng(101)
        rows = 150
        y = np.array([1 if i < 45 else 0 for i in range(rows)])
        df = pd.DataFrame(
            {
                "temp_k": np.where(y == 1, rng.normal(310, 2.0, rows), rng.normal(298, 2.0, rows)),
                "torque_nm": np.where(y == 1, rng.normal(58, 5.0, rows), rng.normal(38, 5.0, rows)),
                "machine_type": ["L" if i % 3 == 0 else ("M" if i % 3 == 1 else "H") for i in range(rows)],
                "failure": y,
            }
        )
        dataset_id = _upload_df(self.client, df, "plant_data.csv")

        train_resp = self.client.post(
            "/custom-lab/train",
            json={
                "dataset_id": dataset_id,
                "target_column": "failure",
                "selected_features": ["temp_k", "torque_nm", "machine_type"],
                "model_name": "Plant_RF",
                "test_size": 0.20,
                "n_estimators": 30,
                "min_samples_leaf": 2,
                "random_state": 42,
            },
        )
        self.assertEqual(train_resp.status_code, 201, msg=train_resp.text)
        body = train_resp.json()
        _assert_no_os_paths(self, body, storage_root=self.storage_root)

        self.assertEqual(body["status"], "completed")
        self.assertEqual(body["storage_scope"], "custom")
        self.assertFalse(body["is_baseline"])
        self.assertTrue(body["artifact_available"])
        self.assertTrue(body["shap_supported"])
        self.assertIsNone(body["shap_unsupported_reason"])
        self.assertTrue(body["has_shap_background"])
        self.assertLessEqual(body["encoded_feature_count"], 60)
        self.assertEqual(body["encoded_feature_count"], 5)  # 2 numeric + 3 one-hot categories
        self.assertFalse(body["failure_modes_supported"])
        self.assertEqual(body["positive_label"], "1")
        self.assertEqual(body["negative_label"], "0")

        split_meta = body["split_metadata"]
        self.assertEqual(split_meta["total_record_count"], 150)
        self.assertEqual(split_meta["train_record_count"], 120)
        self.assertEqual(split_meta["test_record_count"], 30)
        self.assertTrue(split_meta["stratified"])
        self.assertEqual(split_meta["train_class_distribution"], {"0": 84, "1": 36})
        self.assertEqual(split_meta["test_class_distribution"], {"0": 21, "1": 9})
        self.assertEqual(split_meta["test_minority_count"], 9)

        cm = body["confusion_matrix"]
        self.assertEqual(cm["tn"] + cm["fp"] + cm["fn"] + cm["tp"], 30)
        self.assertEqual(cm["matrix"], [[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]])

        model_id = body["model_id"]
        poll_resp = self.client.get(f"/custom-lab/training/{model_id}")
        self.assertEqual(poll_resp.status_code, 200)
        self.assertEqual(poll_resp.json(), body)

        detail_resp = self.client.get(f"/custom-lab/models/{model_id}")
        self.assertEqual(detail_resp.status_code, 200)
        self.assertEqual(detail_resp.json(), body)

    def test_stratified_split_and_in_pipeline_preprocessing_without_leakage(self) -> None:
        rows = 150
        y = np.array([1 if i < 45 else 0 for i in range(rows)])
        train_idx, test_idx = train_test_split(
            np.arange(rows), test_size=0.20, stratify=y, random_state=42
        )

        rng = np.random.default_rng(77)
        sensor_x = np.zeros(rows, dtype=float)
        # Moderate values in X_train (with 5 missing values), extreme outliers strictly in X_test
        train_vals = np.linspace(10.0, 40.0, len(train_idx))
        for pos, idx in enumerate(train_idx):
            sensor_x[idx] = np.nan if pos < 5 else float(train_vals[pos])
        for idx in test_idx:
            sensor_x[idx] = 1_000_000.0

        other_feat = rng.normal(50.0, 5.0, size=rows)
        df = pd.DataFrame(
            {
                "sensor_x": sensor_x,
                "other_feat": other_feat,
                "target": y,
            }
        )
        dataset_id = _upload_df(self.client, df, "no_leakage.csv")

        resp = self.client.post(
            "/custom-lab/train",
            json={
                "dataset_id": dataset_id,
                "target_column": "target",
                "selected_features": ["sensor_x", "other_feat"],
                "test_size": 0.20,
                "n_estimators": 20,
                "random_state": 42,
            },
        )
        self.assertEqual(resp.status_code, 201, msg=resp.text)
        body = resp.json()
        model_id = body["model_id"]

        pipeline = load_registered_model_artifact(self.db_path, self.storage_root, model_id)
        num_pipe = pipeline.named_steps["preprocessor"].named_transformers_["num"]
        fitted_imputer = num_pipe.named_steps["imputer"]
        fitted_scaler = num_pipe.named_steps["scaler"]

        x_train_sensor = sensor_x[train_idx]
        expected_train_median = float(np.nanmedian(x_train_sensor))
        imputed_train_sensor = np.where(np.isnan(x_train_sensor), expected_train_median, x_train_sensor)
        expected_train_mean = float(np.mean(imputed_train_sensor))
        full_dataset_mean = float(np.mean(np.where(np.isnan(sensor_x), np.nanmedian(sensor_x), sensor_x)))

        self.assertAlmostEqual(float(fitted_imputer.statistics_[0]), expected_train_median, places=9)
        self.assertAlmostEqual(float(fitted_scaler.mean_[0]), expected_train_mean, places=9)
        self.assertGreater(abs(full_dataset_mean - float(fitted_scaler.mean_[0])), 100_000.0)

        # feature_schema must also reflect X_train only, excluding the 1_000_000.0 test outliers
        sensor_schema = next(item for item in body["feature_schema"] if item["name"] == "sensor_x")
        self.assertLessEqual(sensor_schema["max"], 40.0 + 1e-9)

    def test_held_out_evaluation_metrics_match_x_test_not_x_train(self) -> None:
        rng = np.random.default_rng(2025)
        rows = 200
        # Deliberately noisy overlapping features so train accuracy (min_samples_leaf=1) >> test accuracy
        f1 = rng.normal(0.0, 1.0, size=rows)
        f2 = rng.normal(0.0, 1.0, size=rows)
        y = (rng.random(rows) < 0.35).astype(int)
        df = pd.DataFrame({"f1": f1, "f2": f2, "target": y})
        dataset_id = _upload_df(self.client, df, "noisy_eval.csv")

        resp = self.client.post(
            "/custom-lab/train",
            json={
                "dataset_id": dataset_id,
                "target_column": "target",
                "selected_features": ["f1", "f2"],
                "test_size": 0.25,
                "n_estimators": 50,
                "min_samples_leaf": 1,
                "random_state": 42,
            },
        )
        self.assertEqual(resp.status_code, 201, msg=resp.text)
        body = resp.json()
        model_id = body["model_id"]

        pipeline = load_registered_model_artifact(self.db_path, self.storage_root, model_id)
        X = df[["f1", "f2"]]
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.25, stratify=y, random_state=42
        )

        y_test_pred = pipeline.predict(X_test)
        pos_idx = list(pipeline.named_steps["classifier"].classes_).index(1)
        y_test_prob = pipeline.predict_proba(X_test)[:, pos_idx]

        expected_acc = float(accuracy_score(y_test, y_test_pred))
        expected_prec = float(precision_score(y_test, y_test_pred, zero_division=0))
        expected_rec = float(recall_score(y_test, y_test_pred, zero_division=0))
        expected_f1 = float(f1_score(y_test, y_test_pred, zero_division=0))
        expected_roc = float(roc_auc_score(y_test, y_test_prob))
        expected_pr = float(average_precision_score(y_test, y_test_prob))
        expected_cm = confusion_matrix(y_test, y_test_pred, labels=[0, 1]).tolist()

        metrics = body["metrics"]
        self.assertAlmostEqual(metrics["accuracy"], expected_acc, places=4)
        self.assertAlmostEqual(metrics["precision"], expected_prec, places=4)
        self.assertAlmostEqual(metrics["recall"], expected_rec, places=4)
        self.assertAlmostEqual(metrics["f1_score"], expected_f1, places=4)
        self.assertAlmostEqual(metrics["roc_auc"], expected_roc, places=4)
        self.assertAlmostEqual(metrics["pr_auc"], expected_pr, places=4)
        self.assertEqual(body["confusion_matrix"]["matrix"], expected_cm)

        # Confirm reported accuracy is NOT inflated training accuracy (~1.0 with min_samples_leaf=1)
        train_acc = float(accuracy_score(y_train, pipeline.predict(X_train)))
        self.assertGreater(train_acc, 0.95)
        self.assertLess(metrics["accuracy"], train_acc - 0.15)

    def test_imbalance_warnings_statistically_limited_and_severe_imbalance(self) -> None:
        rng = np.random.default_rng(11)

        # Case A: 120 rows, 25 minority samples (20.8% overall, 5 in 20% test split < 10)
        y_a = np.array([1 if i < 25 else 0 for i in range(120)])
        df_a = pd.DataFrame(
            {
                "f1": rng.normal(10, 2, 120) + y_a * 2.5,
                "f2": rng.normal(50, 5, 120),
                "target": y_a,
            }
        )
        ds_a = _upload_df(self.client, df_a, "limited_eval.csv")
        resp_a = self.client.post(
            "/custom-lab/train",
            json={
                "dataset_id": ds_a,
                "target_column": "target",
                "selected_features": ["f1", "f2"],
                "test_size": 0.20,
                "n_estimators": 20,
                "random_state": 42,
            },
        )
        self.assertEqual(resp_a.status_code, 201, msg=resp_a.text)
        body_a = resp_a.json()
        self.assertEqual(body_a["split_metadata"]["test_minority_count"], 5)
        codes_a = {w["code"] for w in body_a["warnings"]}
        self.assertIn("STATISTICALLY_LIMITED_EVALUATION", codes_a)
        self.assertNotIn("SEVERE_CLASS_IMBALANCE", codes_a)

        # Case B: 300 rows, 24 minority samples (8% < 10% severe imbalance, 5 in 20% test split < 10)
        y_b = np.array([1 if i < 24 else 0 for i in range(300)])
        df_b = pd.DataFrame(
            {
                "f1": rng.normal(10, 2, 300) + y_b * 3.0,
                "f2": rng.normal(50, 5, 300),
                "target": y_b,
            }
        )
        ds_b = _upload_df(self.client, df_b, "severe_imbalance.csv")
        resp_b = self.client.post(
            "/custom-lab/train",
            json={
                "dataset_id": ds_b,
                "target_column": "target",
                "selected_features": ["f1", "f2"],
                "test_size": 0.20,
                "n_estimators": 20,
                "random_state": 42,
            },
        )
        self.assertEqual(resp_b.status_code, 201, msg=resp_b.text)
        body_b = resp_b.json()
        self.assertEqual(body_b["split_metadata"]["test_minority_count"], 5)
        codes_b = {w["code"] for w in body_b["warnings"]}
        self.assertIn("STATISTICALLY_LIMITED_EVALUATION", codes_b)
        self.assertIn("SEVERE_CLASS_IMBALANCE", codes_b)

        # Verify warnings are persisted in SQLite and returned on subsequent GET
        persisted_b = self.client.get(f"/custom-lab/models/{body_b['model_id']}").json()
        self.assertEqual({w["code"] for w in persisted_b["warnings"]}, codes_b)

    def test_shap_unsupported_above_60_encoded_features_still_succeeds(self) -> None:
        rows = 180
        rng = np.random.default_rng(99)
        y = np.array([1 if i < 45 else 0 for i in range(rows)])
        # 4 categorical features * 18 categories each (coprime steps 1, 5, 7, 11) + 1 numeric = 73 (> 60)
        df = pd.DataFrame(
            {
                "c1": [f"c1_{i % 18}" for i in range(rows)],
                "c2": [f"c2_{(i * 5) % 18}" for i in range(rows)],
                "c3": [f"c3_{(i * 7) % 18}" for i in range(rows)],
                "c4": [f"c4_{(i * 11) % 18}" for i in range(rows)],
                "num1": rng.normal(0, 1, rows) + y * 1.2,
                "target": y,
            }
        )
        ds_id = _upload_df(self.client, df, "wide_ohe.csv")

        resp = self.client.post(
            "/custom-lab/train",
            json={
                "dataset_id": ds_id,
                "target_column": "target",
                "selected_features": ["c1", "c2", "c3", "c4", "num1"],
                "n_estimators": 20,
                "random_state": 42,
            },
        )
        self.assertEqual(resp.status_code, 201, msg=resp.text)
        body = resp.json()
        self.assertEqual(body["status"], "completed")
        self.assertTrue(body["artifact_available"])
        self.assertFalse(body["shap_supported"])
        self.assertFalse(body["has_shap_background"])
        self.assertGreater(body["encoded_feature_count"], 60)
        self.assertEqual(body["encoded_feature_count"], 73)
        self.assertIsNotNone(body["shap_unsupported_reason"])
        self.assertIn("60", body["shap_unsupported_reason"])

        model_dir = self.storage_root / "models" / body["model_id"]
        self.assertTrue((model_dir / "pipeline.joblib").is_file())
        self.assertTrue((model_dir / "eval.json").is_file())
        self.assertFalse((model_dir / "shap_bg.joblib").exists())

    def test_training_failure_marks_failed_sanitizes_paths_and_cleans_up(self) -> None:
        rng = np.random.default_rng(55)
        rows = 120
        y = np.array([1 if i < 30 else 0 for i in range(rows)])
        df = pd.DataFrame(
            {
                "f1": rng.normal(0, 1, rows) + y * 1.5,
                "f2": rng.normal(10, 2, rows),
                "target": y,
            }
        )
        ds_id = _upload_df(self.client, df, "fail_case.csv")

        leaked_exc = RuntimeError(
            f"Simulated disk write failure at {self.storage_root}\\models\\tmp\\pipeline.joblib"
        )
        with patch("backend.training_service.atomic_write_joblib", side_effect=leaked_exc):
            resp = self.client.post(
                "/custom-lab/train",
                json={
                    "dataset_id": ds_id,
                    "target_column": "target",
                    "selected_features": ["f1", "f2"],
                    "n_estimators": 20,
                    "random_state": 42,
                },
            )

        self.assertEqual(resp.status_code, 500, msg=resp.text)
        detail = resp.json()["detail"]
        _assert_no_os_paths(self, resp.json(), storage_root=self.storage_root)
        self.assertIn("model_id", detail)
        self.assertIn("[REDACTED_PATH]", detail["message"])

        failed_model_id = detail["model_id"]
        status_resp = self.client.get(f"/custom-lab/training/{failed_model_id}")
        self.assertEqual(status_resp.status_code, 200, msg=status_resp.text)
        status_body = status_resp.json()
        _assert_no_os_paths(self, status_body, storage_root=self.storage_root)
        self.assertEqual(status_body["status"], "failed")
        self.assertFalse(status_body["artifact_available"])
        self.assertIsNotNone(status_body["error_message"])
        self.assertIn("[REDACTED_PATH]", status_body["error_message"])

        # Model artifact directory must be completely cleaned up
        self.assertFalse((self.storage_root / "models" / failed_model_id).exists())


if __name__ == "__main__":
    unittest.main()
