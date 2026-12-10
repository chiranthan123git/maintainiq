"""Stage 5 tests for on-demand analytics generation, caching, custom labels, and error guards."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from backend.main import create_app
from backend.registry import BASELINE_DATASET_ID, BASELINE_MODEL_ID


def _make_mixed_custom_df(
    rows: int = 160,
    *,
    pos_count: int = 44,
    pos_label: str = "fault",
    neg_label: str = "healthy",
    seed: int = 13,
) -> pd.DataFrame:
    """Create mixed numeric + 4 categorical columns to test top-3 panel cap and class shifts."""
    rng = np.random.default_rng(seed)
    is_pos = np.array([1 if i < pos_count else 0 for i in range(rows)])
    rng.shuffle(is_pos)

    vib = rng.normal(2.0, 0.5, rows) + is_pos * 3.0
    temp = rng.normal(40.0, 2.0, rows) + is_pos * 10.0
    constant_col = np.full(rows, 50.0)

    c_high = np.where(
        is_pos == 1,
        rng.choice(["Crit", "Base"], rows, p=[0.80, 0.20]),
        rng.choice(["Base", "Crit"], rows, p=[0.85, 0.15]),
    )
    c_mid = np.where(
        is_pos == 1,
        rng.choice(["Shift_A", "Shift_B"], rows, p=[0.65, 0.35]),
        rng.choice(["Shift_B", "Shift_A"], rows, p=[0.70, 0.30]),
    )
    c_low1 = rng.choice(["Bay_1", "Bay_2", "Bay_3"], rows)
    c_low2 = rng.choice(["Line_X", "Line_Y"], rows)

    labels = np.where(is_pos == 1, pos_label, neg_label)

    return pd.DataFrame(
        {
            "vibration": np.round(vib, 3),
            "temperature": np.round(temp, 3),
            "const_sensor": constant_col,
            "zone_severity": c_high,
            "shift": c_mid,
            "bay": c_low1,
            "line": c_low2,
            "state": labels,
        }
    )


def _make_numeric_only_df(rows: int = 130, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    target = np.array([1 if i < 32 else 0 for i in range(rows)])
    rng.shuffle(target)
    return pd.DataFrame(
        {
            "pressure_bar": np.round(rng.normal(4.0, 0.6, rows) + target * 2.1, 3),
            "flow_rate": np.round(rng.normal(20.0, 3.0, rows) - target * 4.5, 3),
            "status_code": target,
        }
    )


class Stage5OnDemandAnalyticsTests(unittest.TestCase):
    """Verify Stage 5 on-demand analytics, dynamic computations, cache keys, and guards."""

    def _upload_train_activate(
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
                "target_column": target_column,
                "selected_features": selected_features,
                "positive_label": positive_label,
                "model_name": model_name,
                "n_estimators": 25,
                "min_samples_leaf": 2,
                "random_state": 42,
            },
        )
        self.assertEqual(tr.status_code, 201, msg=tr.text)
        model = tr.json()

        act = client.post("/custom-lab/activate", json={"model_id": model["model_id"]})
        self.assertEqual(act.status_code, 200, msg=act.text)
        return ds, model

    def test_baseline_on_demand_generation_values_and_caching(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            app = create_app(storage_dir=Path(tmp))
            with TestClient(app) as client:
                # 1. Start state: on-demand analytics cache is empty (not pre-computed)
                client.get("/health")
                self.assertEqual(app.state.generated_analytics_cache, {})

                # 2. First explicit generate computes dynamically
                gen1 = client.post("/analytics/generate", json={"force_refresh": False})
                self.assertEqual(gen1.status_code, 200, msg=gen1.text)
                body1 = gen1.json()
                json.dumps(body1, allow_nan=False)

                self.assertFalse(body1["cached"])
                self.assertTrue(body1["is_baseline"])
                self.assertEqual(body1["dataset_id"], BASELINE_DATASET_ID)
                self.assertEqual(body1["model_id"], BASELINE_MODEL_ID)
                self.assertEqual(body1["total_records"], 10000)
                self.assertEqual(body1["usable_records"], 10000)
                self.assertEqual(body1["normal_records"], 9661)
                self.assertEqual(body1["failure_records"], 339)
                self.assertEqual(body1["failure_percentage"], 3.39)
                self.assertEqual(body1["positive_label"], "Failure")
                self.assertEqual(body1["negative_label"], "Normal")

                # Dynamic numeric histograms (5 features, 8 bins each, summing to 10,000)
                self.assertEqual(len(body1["numeric_features"]), 5)
                for nf in body1["numeric_features"]:
                    self.assertEqual(len(nf["bins"]), 8)
                    self.assertEqual(sum(b["count"] for b in nf["bins"]), 10000)
                    self.assertIsNotNone(nf["normal_average"])
                    self.assertIsNotNone(nf["failure_average"])

                # Categorical Type breakdown
                self.assertEqual(len(body1["categorical_breakdowns"]), 1)
                type_cats = {c["value"]: c for c in body1["categorical_breakdowns"][0]["categories"]}
                self.assertEqual(type_cats["L"]["total"], 6000)
                self.assertEqual(type_cats["M"]["total"], 2997)
                self.assertEqual(type_cats["H"]["total"], 1003)

                # Dynamic AI4I failure modes
                self.assertIsNotNone(body1["failure_modes"])
                self.assertEqual(body1["total_mode_events"], 373)
                mode_map = {m["code"]: m["count"] for m in body1["failure_modes"]}
                self.assertEqual(mode_map, {"HDF": 115, "OSF": 98, "PWF": 95, "TWF": 46, "RNF": 19})

                # 3. Second request without force_refresh uses cache without re-reading CSV
                with patch("backend.analytics_service.pd.read_csv", side_effect=AssertionError("must hit cache")):
                    gen2 = client.post("/analytics/generate", json={"force_refresh": False})
                self.assertEqual(gen2.status_code, 200)
                self.assertTrue(gen2.json()["cached"])

                # 4. Explicit force_refresh recomputes cleanly
                gen3 = client.post("/analytics/generate", json={"force_refresh": True})
                self.assertEqual(gen3.status_code, 200)
                self.assertFalse(gen3.json()["cached"])

                # 5. Legacy Phase 1 GET /analytics endpoint remains intact
                legacy = client.get("/analytics")
                self.assertEqual(legacy.status_code, 200)
                self.assertEqual(legacy.json()["failure_records"], 339)

    def test_custom_dataset_labels_zero_ai4i_leakage_and_cache_switching(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            app = create_app(storage_dir=Path(tmp))
            with TestClient(app) as client:
                # Test custom numeric flipped labels: explicitly 0 = Positive, 1 = Negative!
                df_num = _make_numeric_only_df(rows=130)
                pos_zero_count = int((df_num["status_code"] == 0).sum())
                neg_one_count = int((df_num["status_code"] == 1).sum())

                ds_num, mdl_num = self._upload_train_activate(
                    client,
                    df=df_num,
                    dataset_name="flipped_numeric",
                    target_column="status_code",
                    positive_label="0",
                    selected_features=["pressure_bar", "flow_rate"],
                    model_name="flipped_rf",
                )

                res_num = client.post("/analytics/generate")
                self.assertEqual(res_num.status_code, 200, msg=res_num.text)
                num_body = res_num.json()
                json.dumps(num_body, allow_nan=False)

                self.assertFalse(num_body["is_baseline"])
                self.assertEqual(num_body["dataset_id"], ds_num["dataset_id"])
                self.assertEqual(num_body["model_id"], mdl_num["model_id"])
                self.assertEqual(num_body["positive_label"], "0")
                self.assertEqual(num_body["negative_label"], "1")
                self.assertEqual(num_body["failure_records"], pos_zero_count)
                self.assertEqual(num_body["normal_records"], neg_one_count)
                self.assertEqual(num_body["categorical_breakdowns"], [])
                self.assertIsNone(num_body["failure_modes"])
                self.assertIsNone(num_body["total_mode_events"])
                self.assertEqual(len(num_body["numeric_features"]), 2)

                # Now upload mixed dataset with 4 categorical columns + constant numeric feature
                df_mix = _make_mixed_custom_df(
                    rows=160,
                    pos_count=44,
                    pos_label="fault",
                    neg_label="healthy",
                )
                ds_mix, mdl_mix = self._upload_train_activate(
                    client,
                    df=df_mix,
                    dataset_name="plant_sensors",
                    target_column="state",
                    positive_label="fault",
                    selected_features=[
                        "vibration",
                        "temperature",
                        "const_sensor",
                        "zone_severity",
                        "shift",
                        "bay",
                        "line",
                    ],
                    model_name="plant_rf",
                )

                res_mix = client.post("/analytics/generate", json={"force_refresh": False})
                self.assertEqual(res_mix.status_code, 200, msg=res_mix.text)
                mix_body = res_mix.json()
                json.dumps(mix_body, allow_nan=False)

                self.assertFalse(mix_body["cached"])
                self.assertEqual(mix_body["positive_label"], "fault")
                self.assertEqual(mix_body["negative_label"], "healthy")
                self.assertEqual(mix_body["failure_records"], 44)
                self.assertEqual(mix_body["normal_records"], 116)
                self.assertEqual(mix_body["failure_percentage"], round((44 / 160) * 100.0, 2))
                self.assertIsNone(mix_body["failure_modes"])
                # Max 3 low-cardinality categorical panels enforced
                self.assertLessEqual(len(mix_body["categorical_breakdowns"]), 3)
                # Constant numeric feature produces 1 clean bin without crashing
                const_nf = next(
                    nf for nf in mix_body["numeric_features"] if nf["feature"] == "const_sensor"
                )
                self.assertEqual(len(const_nf["bins"]), 1)
                self.assertEqual(const_nf["bins"][0]["count"], 160)
                self.assertIsNone(const_nf["target_correlation"])

                # Re-upload a replacement version of plant_sensors with different failure count -> new SHA -> no stale cache
                df_mix_v2 = _make_mixed_custom_df(
                    rows=150,
                    pos_count=30,
                    pos_label="fault",
                    neg_label="healthy",
                    seed=99,
                )
                self._upload_train_activate(
                    client,
                    df=df_mix_v2,
                    dataset_name="plant_sensors",
                    target_column="state",
                    positive_label="fault",
                    selected_features=["vibration", "temperature", "zone_severity"],
                    model_name="plant_rf",
                )
                res_v2 = client.post("/analytics/generate")
                self.assertEqual(res_v2.status_code, 200)
                self.assertFalse(res_v2.json()["cached"])
                self.assertEqual(res_v2.json()["usable_records"], 150)
                self.assertEqual(res_v2.json()["failure_records"], 30)

                # Switch back to AI4I baseline -> context cleanly restores baseline dataset
                client.post("/custom-lab/activate", json={"model_id": BASELINE_MODEL_ID})
                res_base = client.post("/analytics/generate")
                self.assertEqual(res_base.status_code, 200)
                self.assertTrue(res_base.json()["is_baseline"])
                self.assertEqual(res_base.json()["total_records"], 10000)
                self.assertIsNotNone(res_base.json()["failure_modes"])

                # Also test categorical-only dataset (numeric_features cleanly omitted)
                rng_cat = np.random.default_rng(77)
                n_cat = 120
                y_c = np.array([1 if i < 36 else 0 for i in range(n_cat)])
                rng_cat.shuffle(y_c)
                df_cat = pd.DataFrame(
                    {
                        "shift_band": np.where(
                            y_c == 1,
                            rng_cat.choice(["Night", "Day"], n_cat, p=[0.8, 0.2]),
                            rng_cat.choice(["Day", "Night"], n_cat, p=[0.8, 0.2]),
                        ),
                        "mode_flag": np.where(y_c == 1, "yes", "no"),
                    }
                )
                self._upload_train_activate(
                    client,
                    df=df_cat,
                    dataset_name="categorical_only",
                    target_column="mode_flag",
                    positive_label="yes",
                    selected_features=["shift_band"],
                    model_name="cat_only_rf",
                )
                res_cat = client.post("/analytics/generate")
                self.assertEqual(res_cat.status_code, 200, msg=res_cat.text)
                cat_body = res_cat.json()
                self.assertEqual(cat_body["numeric_features"], [])
                self.assertEqual(len(cat_body["categorical_breakdowns"]), 1)
                self.assertEqual(cat_body["positive_label"], "yes")
                self.assertEqual(cat_body["negative_label"], "no")
                self.assertIsNone(cat_body["failure_modes"])

    def test_missing_and_empty_dataset_error_handling(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            storage_path = Path(tmp)
            app = create_app(storage_dir=storage_path)
            with TestClient(app) as client:
                df = _make_numeric_only_df(rows=130)
                ds, _ = self._upload_train_activate(
                    client,
                    df=df,
                    dataset_name="replaceable_ds",
                    target_column="status_code",
                    positive_label="1",
                    selected_features=["pressure_bar", "flow_rate"],
                    model_name="replaceable_rf",
                )

                # Warm cache first
                warm = client.post("/analytics/generate")
                self.assertEqual(warm.status_code, 200)

                # 1. Remove CSV on disk -> must return 404 (not stale cache)
                csv_file = storage_path / "datasets" / ds["dataset_id"] / "raw.csv"
                csv_file.unlink()
                missing_resp = client.post("/analytics/generate")
                self.assertEqual(missing_resp.status_code, 404)

                # 2. Override baseline CSV path with empty CSV file -> returns 422
                empty_csv = storage_path / "empty_baseline.csv"
                empty_csv.write_text("UDI,Product ID,Type,Machine failure\n", encoding="utf-8")

                app_empty = create_app(
                    csv_path=empty_csv,
                    storage_dir=storage_path / "empty_storage",
                )
                with TestClient(app_empty) as empty_client:
                    empty_client.post("/custom-lab/activate", json={"model_id": BASELINE_MODEL_ID})
                    res_empty = empty_client.post("/analytics/generate")
                    self.assertEqual(res_empty.status_code, 422)


if __name__ == "__main__":
    unittest.main()
