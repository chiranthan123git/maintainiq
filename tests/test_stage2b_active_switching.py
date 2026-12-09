"""Stage 2B integration tests for active model switching, persistence, custom inference, and SHAP."""

from __future__ import annotations

import hashlib
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from backend.database import resolve_managed_path
from backend.main import create_app
from backend.registry import BASELINE_DATASET_ID, BASELINE_MODEL_ID, get_app_state, get_model, load_registered_model_artifact

AI4I_SAMPLE = {
    "product_type": "M",
    "air_temp": 298.1,
    "process_temp": 308.6,
    "rotational_speed": 1500,
    "torque": 40,
    "tool_wear": 100,
}


def _make_signed_custom_df(rows: int = 160, seed: int = 99) -> pd.DataFrame:
    """Create binary sensor CSV featuring negative signed floats and categorical shifts."""
    rng = np.random.default_rng(seed)
    target_bool = np.array([1 if i < 42 else 0 for i in range(rows)])
    rng.shuffle(target_bool)

    temp_delta = rng.normal(-4.0, 2.5, rows) + target_bool * 11.5
    pressure_bar = rng.normal(2.5, 0.7, rows) + target_bool * 1.4
    shift = np.where(
        target_bool == 1,
        rng.choice(["Night", "Swing", "Day"], size=rows, p=[0.6, 0.25, 0.15]),
        rng.choice(["Day", "Swing", "Night"], size=rows, p=[0.6, 0.25, 0.15]),
    )
    status_label = np.where(target_bool == 1, "fault", "healthy")

    return pd.DataFrame(
        {
            "temp_delta": np.round(temp_delta, 3),
            "pressure_bar": np.round(pressure_bar, 3),
            "shift": shift,
            "equipment_state": status_label,
        }
    )


def _make_wide_encoded_df(rows: int = 150, seed: int = 7) -> pd.DataFrame:
    """Create binary CSV producing > 60 one-hot encoded features so SHAP is unsupported."""
    rng = np.random.default_rng(seed)
    y = np.array([1 if i < 35 else 0 for i in range(rows)])
    rng.shuffle(y)

    cats = [f"cat_{idx:02d}" for idx in range(18)]
    data: dict[str, object] = {
        "num_sensor": np.round(rng.normal(0.0, 1.0, rows) + y * 1.8, 3),
        "c1": rng.choice(cats, size=rows),
        "c2": rng.choice(cats, size=rows),
        "c3": rng.choice(cats, size=rows),
        "c4": rng.choice(cats, size=rows),
        "label": y,
    }
    return pd.DataFrame(data)


class Stage2BActiveSwitchingTests(unittest.TestCase):
    """Verify Stage 2B activation, persistence, fallback, custom /predict, custom SHAP, and guards."""

    def _upload_and_train(
        self,
        client: TestClient,
        *,
        df: pd.DataFrame,
        dataset_name: str,
        target_column: str,
        positive_label: str | None,
        selected_features: list[str],
        model_name: str,
    ) -> tuple[dict, dict]:
        up = client.post(
            "/custom-lab/upload",
            files={"file": (f"{dataset_name}.csv", df.to_csv(index=False).encode("utf-8"), "text/csv")},
            data={"dataset_name": dataset_name},
        )
        self.assertEqual(up.status_code, 201, msg=up.text)
        ds = up.json()

        tr = client.post(
            "/custom-lab/train",
            json={
                "dataset_id": ds["dataset_id"],
                "target_column": target_column,
                "positive_label": positive_label,
                "selected_features": selected_features,
                "model_name": model_name,
                "n_estimators": 30,
                "random_state": 42,
            },
        )
        self.assertEqual(tr.status_code, 201, msg=tr.text)
        return ds, tr.json()

    def test_baseline_context_overview_and_activation_persistence_across_restart(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_dir:
            storage_root = Path(tmp_dir) / "storage"
            df = _make_signed_custom_df()

            app1 = create_app(storage_dir=storage_root)
            with TestClient(app1) as client1:
                ctx = client1.get("/active-model")
                self.assertEqual(ctx.status_code, 200)
                cbody = ctx.json()
                self.assertTrue(cbody["is_baseline"])
                self.assertEqual(cbody["model_id"], BASELINE_MODEL_ID)
                self.assertTrue(cbody["shap_supported"])
                self.assertTrue(cbody["failure_modes_supported"])

                ov = client1.get("/overview")
                self.assertEqual(ov.status_code, 200)
                ov_body = ov.json()
                self.assertTrue(ov_body["is_baseline"])
                self.assertEqual(ov_body["total_records"], 10000)
                self.assertEqual(ov_body["positive_records"], 339)

                ds, mdl = self._upload_and_train(
                    client1,
                    df=df,
                    dataset_name="pump_signed",
                    target_column="equipment_state",
                    positive_label="fault",
                    selected_features=["temp_delta", "pressure_bar", "shift"],
                    model_name="pump_rf_model",
                )

                act = client1.post("/custom-lab/activate", json={"model_id": mdl["model_id"]})
                self.assertEqual(act.status_code, 200, msg=act.text)
                act_ctx = act.json()["active_context"]
                self.assertFalse(act_ctx["is_baseline"])
                self.assertEqual(act_ctx["model_id"], mdl["model_id"])
                self.assertEqual(act_ctx["dataset_id"], ds["dataset_id"])
                self.assertTrue(act_ctx["shap_supported"])
                self.assertFalse(act_ctx["failure_modes_supported"])

                ov_custom = client1.get("/overview").json()
                self.assertFalse(ov_custom["is_baseline"])
                self.assertEqual(ov_custom["total_records"], 160)
                self.assertEqual(ov_custom["positive_records"], 42)
                self.assertEqual(ov_custom["negative_records"], 118)
                self.assertEqual(ov_custom["positive_label"], "fault")
                self.assertEqual(ov_custom["negative_label"], "healthy")
                self.assertEqual(ov_custom["metrics"]["accuracy"], mdl["metrics"]["accuracy"])
                self.assertEqual(ov_custom["confusion_matrix"]["matrix"], mdl["confusion_matrix"]["matrix"])

            # Restart backend pointing at same storage_root -> active custom model persists
            app2 = create_app(storage_dir=storage_root)
            with TestClient(app2) as client2:
                restarted_ctx = client2.get("/active-model").json()
                self.assertEqual(restarted_ctx["model_id"], mdl["model_id"])
                self.assertEqual(restarted_ctx["dataset_id"], ds["dataset_id"])
                self.assertFalse(restarted_ctx["is_baseline"])
                self.assertEqual(client2.get("/overview").json()["total_records"], 160)

                # Restore baseline
                restore = client2.post("/custom-lab/activate", json={"model_id": BASELINE_MODEL_ID})
                self.assertEqual(restore.status_code, 200, msg=restore.text)
                self.assertTrue(restore.json()["active_context"]["is_baseline"])
                self.assertEqual(client2.get("/overview").json()["total_records"], 10000)
                self.assertEqual(
                    client2.post("/predict-failure-modes", json=AI4I_SAMPLE).status_code,
                    200,
                )

    def test_custom_predict_negative_bounds_ood_unseen_category_and_exact_pipeline(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_dir:
            storage_root = Path(tmp_dir) / "storage"
            df = _make_signed_custom_df()

            app = create_app(storage_dir=storage_root)
            with TestClient(app) as client:
                _, mdl = self._upload_and_train(
                    client,
                    df=df,
                    dataset_name="pump_signed",
                    target_column="equipment_state",
                    positive_label="fault",
                    selected_features=["temp_delta", "pressure_bar", "shift"],
                    model_name="pump_rf_model",
                )
                client.post("/custom-lab/activate", json={"model_id": mdl["model_id"]})

                # Negative sensor value must be accepted cleanly and match registered pipeline
                valid_resp = client.post(
                    "/predict",
                    json={"inputs": {"temp_delta": -10.5, "pressure_bar": 2.2, "shift": "Day"}, "threshold": 0.5},
                )
                self.assertEqual(valid_resp.status_code, 200, msg=valid_resp.text)
                vbody = valid_resp.json()
                self.assertFalse(vbody["is_baseline"])
                self.assertEqual(vbody["model_id"], mdl["model_id"])
                self.assertIn(vbody["predicted_label"], ("fault", "healthy"))

                reg_pipe = load_registered_model_artifact(app.state.db_path, storage_root, mdl["model_id"])
                sample_df = pd.DataFrame(
                    [{"temp_delta": -10.5, "pressure_bar": 2.2, "shift": "Day"}]
                )
                expected_proba = reg_pipe.predict_proba(sample_df)[0]
                classes = list(reg_pipe.named_steps["classifier"].classes_)
                pos_prob = round(float(expected_proba[classes.index(1)]) * 100.0, 2)
                self.assertEqual(vbody["failure_probability"], pos_prob)

                # Unseen category & extreme negative numeric OOD -> warnings emitted without crashing
                ood_resp = client.post(
                    "/predict",
                    json={"inputs": {"temp_delta": -999.0, "pressure_bar": 2.5, "shift": "Weekend"}, "threshold": 0.5},
                )
                self.assertEqual(ood_resp.status_code, 200)
                ood_body = ood_resp.json()
                self.assertTrue(ood_body["out_of_distribution"])
                self.assertEqual(ood_body["input_status"], "out_of_distribution")
                codes = {w["code"] for w in ood_body["warnings"]}
                self.assertIn("OUT_OF_OBSERVED_RANGE", codes)
                self.assertIn("UNSEEN_CATEGORY_INPUT", codes)

                # Invalid inputs rejected (422) and flat AI4I payload rejected (409)
                self.assertEqual(client.post("/predict", json=AI4I_SAMPLE).status_code, 409)
                for bad_val in ["", "  ", "NaN", "Infinity", True, None, "abc"]:
                    bad_resp = client.post(
                        "/predict",
                        json={"inputs": {"temp_delta": bad_val, "pressure_bar": 2.5, "shift": "Day"}},
                    )
                    self.assertEqual(bad_resp.status_code, 422, msg=f"{bad_val}: {bad_resp.text}")

    def test_custom_shap_explain_unsupported_shap_and_failure_modes_restriction(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_dir:
            storage_root = Path(tmp_dir) / "storage"
            df_shap = _make_signed_custom_df()
            df_wide = _make_wide_encoded_df()

            app = create_app(storage_dir=storage_root)
            with TestClient(app) as client:
                _, mdl_shap = self._upload_and_train(
                    client,
                    df=df_shap,
                    dataset_name="pump_shap",
                    target_column="equipment_state",
                    positive_label="fault",
                    selected_features=["temp_delta", "pressure_bar", "shift"],
                    model_name="pump_shap_rf",
                )
                _, mdl_wide = self._upload_and_train(
                    client,
                    df=df_wide,
                    dataset_name="wide_cats",
                    target_column="label",
                    positive_label="1",
                    selected_features=["num_sensor", "c1", "c2", "c3", "c4"],
                    model_name="wide_rf",
                )
                self.assertTrue(mdl_shap["shap_supported"])
                self.assertFalse(mdl_wide["shap_supported"])

                # Activate SHAP-supported custom model
                client.post("/custom-lab/activate", json={"model_id": mdl_shap["model_id"]})
                exp_resp = client.post(
                    "/explain",
                    json={"inputs": {"temp_delta": 6.5, "pressure_bar": 3.8, "shift": "Night"}, "threshold": 0.5},
                )
                self.assertEqual(exp_resp.status_code, 200, msg=exp_resp.text)
                exp = exp_resp.json()
                self.assertFalse(exp["is_baseline"])
                self.assertEqual(exp["output_scale"], "probability")
                self.assertTrue(exp["additivity_verified"])
                self.assertEqual(
                    {c["feature"] for c in exp["contributions"]},
                    {"temp_delta", "pressure_bar", "shift"},
                )

                # Failure modes restricted while custom active
                fm_blocked = client.post("/predict-failure-modes", json=AI4I_SAMPLE)
                self.assertEqual(fm_blocked.status_code, 409)

                # Switch to wide model (>60 encoded features) -> SHAP returns 409 clearly
                client.post("/custom-lab/activate", json={"model_id": mdl_wide["model_id"]})
                ctx_wide = client.get("/active-model").json()
                self.assertFalse(ctx_wide["shap_supported"])
                shap_blocked = client.post(
                    "/explain",
                    json={
                        "inputs": {
                            "num_sensor": 1.2,
                            "c1": "cat_01",
                            "c2": "cat_02",
                            "c3": "cat_03",
                            "c4": "cat_04",
                        }
                    },
                )
                self.assertEqual(shap_blocked.status_code, 409)
                self.assertIn("60", shap_blocked.json()["detail"])

    def test_atomic_activation_retains_previous_model_on_failure_and_startup_fallback(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_dir:
            storage_root = Path(tmp_dir) / "storage"
            df = _make_signed_custom_df()

            app1 = create_app(storage_dir=storage_root)
            with TestClient(app1) as client1:
                _, mdl_a = self._upload_and_train(
                    client1,
                    df=df,
                    dataset_name="pump_a",
                    target_column="equipment_state",
                    positive_label="fault",
                    selected_features=["temp_delta", "pressure_bar", "shift"],
                    model_name="model_a",
                )
                _, mdl_b = self._upload_and_train(
                    client1,
                    df=df,
                    dataset_name="pump_b",
                    target_column="equipment_state",
                    positive_label="fault",
                    selected_features=["temp_delta", "pressure_bar", "shift"],
                    model_name="model_b",
                )

                # Activate A cleanly
                self.assertEqual(
                    client1.post("/custom-lab/activate", json={"model_id": mdl_a["model_id"]}).status_code,
                    200,
                )

                # Corrupt B artifact on disk -> activating B must fail & RETAIN A
                rec_b = get_model(app1.state.db_path, mdl_b["model_id"])
                artifact_b = resolve_managed_path(storage_root, rec_b["artifact_path"])
                artifact_b.write_bytes(b"corrupted joblib bytes")

                fail_b = client1.post("/custom-lab/activate", json={"model_id": mdl_b["model_id"]})
                self.assertEqual(fail_b.status_code, 409)
                self.assertEqual(client1.get("/active-model").json()["model_id"], mdl_a["model_id"])
                self.assertEqual(get_app_state(app1.state.db_path)["active_model_id"], mdl_a["model_id"])

                # Unknown / malformed model IDs retain A
                self.assertEqual(
                    client1.post("/custom-lab/activate", json={"model_id": "mdl_missing999"}).status_code,
                    404,
                )
                self.assertEqual(
                    client1.post("/custom-lab/activate", json={"model_id": "../bad"}).status_code,
                    400,
                )
                self.assertEqual(client1.get("/active-model").json()["model_id"], mdl_a["model_id"])

                # Delete A artifact on disk -> restart falls back safely to AI4I baseline
                rec_a = get_model(app1.state.db_path, mdl_a["model_id"])
                artifact_a = resolve_managed_path(storage_root, rec_a["artifact_path"])
                artifact_a.unlink()

            app2 = create_app(storage_dir=storage_root)
            with TestClient(app2) as client2:
                ctx_fallback = client2.get("/active-model").json()
                self.assertTrue(ctx_fallback["is_baseline"])
                self.assertEqual(ctx_fallback["model_id"], BASELINE_MODEL_ID)
                self.assertEqual(ctx_fallback["dataset_id"], BASELINE_DATASET_ID)
                self.assertIsNotNone(ctx_fallback["active_model_error"])


if __name__ == "__main__":
    unittest.main()
