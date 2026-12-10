"""Stage 4 tests for PDF report generation, historical immutability, and error handling."""

from __future__ import annotations

import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient
from pypdf import PdfReader

from backend.database import resolve_managed_path
from backend.main import create_app
from backend.registry import BASELINE_MODEL_ID, get_model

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


def _extract_pdf_text(pdf_bytes: bytes) -> str:
    """Parse generated PDF bytes with pypdf and return whitespace-normalized text."""
    reader = PdfReader(io.BytesIO(pdf_bytes))
    raw = "\n".join(page.extract_text() or "" for page in reader.pages)
    return " ".join(raw.split())


def _make_custom_binary_df(rows: int = 150, seed: int = 19) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    target = np.array([1 if i < 42 else 0 for i in range(rows)])
    rng.shuffle(target)

    vib = rng.normal(1.8, 0.5, rows) + target * 3.1
    coolant = rng.normal(35.0, 2.5, rows) + target * 9.0
    zone = np.where(
        target == 1,
        rng.choice(["North", "South"], size=rows, p=[0.8, 0.2]),
        rng.choice(["South", "North"], size=rows, p=[0.8, 0.2]),
    )
    status = np.where(target == 1, "fault", "healthy")

    return pd.DataFrame(
        {
            "spindle_vibration_mm_s": np.round(vib, 3),
            "coolant_temp_c": np.round(coolant, 2),
            "line_zone": zone,
            "spindle_health": status,
        }
    )


def _make_wide_encoded_df(rows: int = 140, seed: int = 23) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    target = np.array([1 if i < 36 else 0 for i in range(rows)])
    rng.shuffle(target)
    cats = [f"cat_{idx:02d}" for idx in range(18)]
    return pd.DataFrame(
        {
            "vibration": np.round(rng.normal(0.0, 1.0, rows) + target * 2.0, 3),
            "c1": rng.choice(cats, size=rows),
            "c2": rng.choice(cats, size=rows),
            "c3": rng.choice(cats, size=rows),
            "c4": rng.choice(cats, size=rows),
            "label": target,
        }
    )


class Stage4ReportGenerationTests(unittest.TestCase):
    """Verify Stage 4 PDF structure, immutability, content fidelity, and security guards."""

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

    def test_baseline_new_prediction_and_attached_analyses_pdf(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            storage_path = Path(tmp)
            app = create_app(storage_dir=storage_path)
            with TestClient(app) as client:
                # 1. Prediction without SHAP or failure modes yet
                pred_resp = client.post(
                    "/predict",
                    json={**AI4I_FAILURE_INPUT, "threshold": 0.4},
                )
                self.assertEqual(pred_resp.status_code, 200, msg=pred_resp.text)
                pred_body = pred_resp.json()
                pred_id = pred_body["prediction_id"]
                self.assertTrue(pred_body["history_saved"])

                rpt_plain = client.get(f"/history/{pred_id}/report")
                self.assertEqual(rpt_plain.status_code, 200, msg=rpt_plain.text)
                self.assertEqual(rpt_plain.headers["content-type"], "application/pdf")
                self.assertIn(
                    f'filename="prediction_report_{pred_id}.pdf"',
                    rpt_plain.headers["content-disposition"],
                )
                report_id_1 = rpt_plain.headers.get("x-report-id", "")
                self.assertTrue(report_id_1.startswith("rpt_"))
                self.assertTrue(rpt_plain.content.startswith(b"%PDF-"))

                plain_text = _extract_pdf_text(rpt_plain.content)
                self.assertIn("Predictive Maintenance System", plain_text)
                self.assertIn(report_id_1, plain_text)
                self.assertIn(pred_id, plain_text)
                self.assertIn("ai4i2020 (v1)", plain_text)
                self.assertIn("ai4i_rf_baseline (v1.0-baseline)", plain_text)
                self.assertIn("302.5", plain_text)
                self.assertIn("310.5", plain_text)
                self.assertIn("1,220", plain_text)
                self.assertIn("68.5", plain_text)
                self.assertIn("225", plain_text)
                self.assertIn("40.0%", plain_text)
                self.assertIn("SHAP explanation was not generated", plain_text)
                self.assertIn("failure-mode analysis (HDF, PWF, OSF, TWF, RNF) was not generated", plain_text)
                self.assertIn("synthetic predictive maintenance benchmark dataset", plain_text)
                self.assertIn("do not establish physical root causes", plain_text)

                # 2. Attach SHAP & Failure Modes to the same prediction and download updated PDF
                expl = client.post(
                    f"/explain?prediction_id={pred_id}",
                    json={**AI4I_FAILURE_INPUT, "threshold": 0.4},
                )
                self.assertEqual(expl.status_code, 200, msg=expl.text)

                fm = client.post(
                    f"/predict-failure-modes?prediction_id={pred_id}",
                    json={**AI4I_FAILURE_INPUT, "threshold": 0.4},
                )
                self.assertEqual(fm.status_code, 200, msg=fm.text)

                rpt_full = client.get(f"/history/{pred_id}/report")
                self.assertEqual(rpt_full.status_code, 200)
                report_id_2 = rpt_full.headers.get("x-report-id", "")
                self.assertNotEqual(report_id_1, report_id_2)

                full_text = _extract_pdf_text(rpt_full.content)
                self.assertIn("ExactExplainer", full_text)
                self.assertIn("Decreases Failure Est.", full_text)
                self.assertIn("Increases Failure Est.", full_text)
                self.assertIn("HDF -", full_text)
                self.assertIn("PWF -", full_text)
                self.assertIn("OSF -", full_text)
                self.assertIn("TWF -", full_text)
                self.assertIn("RNF -", full_text)
                for mode in fm.json()["predictions"]:
                    self.assertLessEqual(mode["probability"], 100.0)
                    self.assertIn(f"{mode['probability']:.2f}%", full_text)
                self.assertIn("Page 1 of", full_text)

                # 3. Ensure zero duplicate PDF files were written into storage/reports
                reports_dir = storage_path / "reports"
                self.assertEqual(list(reports_dir.glob("*.pdf")), [])

    def test_custom_historical_report_immutable_across_model_switch_and_missing_artifact(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            storage_path = Path(tmp)
            app1 = create_app(storage_dir=storage_path)
            with TestClient(app1) as client1:
                ds, model = self._upload_train_activate(
                    client1,
                    df=_make_custom_binary_df(),
                    dataset_name="spindle_telemetry",
                    target_column="spindle_health",
                    positive_label="fault",
                    selected_features=["spindle_vibration_mm_s", "coolant_temp_c", "line_zone"],
                    model_name="spindle_rf",
                )

                custom_pred = client1.post(
                    "/predict",
                    json={
                        "inputs": {
                            "spindle_vibration_mm_s": 5.15,
                            "coolant_temp_c": 44.8,
                            "line_zone": "North",
                        },
                        "threshold": 0.35,
                    },
                )
                self.assertEqual(custom_pred.status_code, 200, msg=custom_pred.text)
                custom_body = custom_pred.json()
                custom_pred_id = custom_body["prediction_id"]

                # Attach custom SHAP while custom model is active
                custom_shap = client1.post(
                    f"/explain?prediction_id={custom_pred_id}",
                    json={
                        "inputs": {
                            "spindle_vibration_mm_s": 5.15,
                            "coolant_temp_c": 44.8,
                            "line_zone": "North",
                        },
                        "threshold": 0.35,
                    },
                )
                self.assertEqual(custom_shap.status_code, 200, msg=custom_shap.text)

                baseline_pdf_before = client1.get(f"/history/{custom_pred_id}/report").content
                text_before = _extract_pdf_text(baseline_pdf_before)

                # Switch active model back to AI4I baseline
                sw = client1.post("/custom-lab/activate", json={"model_id": BASELINE_MODEL_ID})
                self.assertEqual(sw.status_code, 200, msg=sw.text)

            # Delete the custom model artifact file on disk cleanly and restart app
            model_row = get_model(app1.state.db_path, model["model_id"])
            resolve_managed_path(storage_path, model_row["artifact_path"]).unlink()

            app2 = create_app(storage_dir=storage_path)
            with TestClient(app2) as client2:
                rpt_after = client2.get(f"/history/{custom_pred_id}/report")
                self.assertEqual(rpt_after.status_code, 200, msg=rpt_after.text)
                text_after = _extract_pdf_text(rpt_after.content)

                # Verify exact historical dataset/model identity, custom features, & probabilities preserved
                self.assertIn(ds["dataset_id"], text_after)
                self.assertIn(f"spindle_telemetry (v{ds['version']})", text_after)
                self.assertIn(model["model_id"], text_after)
                self.assertIn(f"spindle_rf ({model['version']})", text_after)
                self.assertIn("spindle_vibration_mm_s", text_after)
                self.assertIn("5.15", text_after)
                self.assertIn("coolant_temp_c", text_after)
                self.assertIn("44.8", text_after)
                self.assertIn("North", text_after)
                self.assertIn(f"{custom_body['failure_probability']:.2f}%", text_after)
                self.assertIn("restricted strictly to the preserved AI4I 2020", text_after)
                self.assertNotIn("ai4i_rf_baseline", text_after)
                # Ensure probabilities & core section content did not change after switching back to baseline
                self.assertIn(f"{custom_body['failure_probability']:.2f}%", text_before)

    def test_shap_unsupported_custom_model_and_warnings_pdf(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            app = create_app(storage_dir=Path(tmp))
            with TestClient(app) as client:
                # 1. Baseline physically inconsistent input warning preserved inside PDF
                inconsistent = client.post(
                    "/predict",
                    json={
                        "product_type": "M",
                        "air_temp": 315.0,
                        "process_temp": 305.0,
                        "rotational_speed": 1500,
                        "torque": 40,
                        "tool_wear": 100,
                    },
                )
                self.assertEqual(inconsistent.status_code, 200)
                inc_id = inconsistent.json()["prediction_id"]
                inc_pdf = client.get(f"/history/{inc_id}/report")
                self.assertEqual(inc_pdf.status_code, 200)
                inc_text = _extract_pdf_text(inc_pdf.content)
                self.assertIn("INCONSISTENT_TEMPERATURE_RELATION", inc_text)
                self.assertIn("OUT_OF_OBSERVED_RANGE", inc_text)

                # 2. Custom model with >60 encoded features where SHAP is unsupported
                self._upload_train_activate(
                    client,
                    df=_make_wide_encoded_df(),
                    dataset_name="wide_cats",
                    target_column="label",
                    positive_label="1",
                    selected_features=["vibration", "c1", "c2", "c3", "c4"],
                    model_name="wide_rf",
                )
                wide_pred = client.post(
                    "/predict",
                    json={
                        "inputs": {
                            "vibration": 0.4,
                            "c1": "cat_01",
                            "c2": "cat_02",
                            "c3": "cat_03",
                            "c4": "cat_04",
                        }
                    },
                )
                self.assertEqual(wide_pred.status_code, 200, msg=wide_pred.text)
                wide_id = wide_pred.json()["prediction_id"]
                wide_pdf = client.get(f"/history/{wide_id}/report")
                self.assertEqual(wide_pdf.status_code, 200)
                wide_text = _extract_pdf_text(wide_pdf.content)
                self.assertIn("SHAP explanation is unsupported for this model configuration", wide_text)

    def test_invalid_deleted_id_and_internal_error_handling(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            app = create_app(storage_dir=Path(tmp))
            with TestClient(app) as client:
                # Invalid ID format -> 400
                self.assertEqual(client.get("/history/bad$id/report").status_code, 400)
                # Unknown ID -> 404
                self.assertEqual(client.get("/history/pred_nonexistent000/report").status_code, 404)

                # Create, verify 200, delete, verify 404
                pred_id = client.post("/predict", json=AI4I_NORMAL_INPUT).json()["prediction_id"]
                self.assertEqual(client.get(f"/history/{pred_id}/report").status_code, 200)
                self.assertEqual(client.delete(f"/history/{pred_id}").status_code, 200)
                self.assertEqual(client.get(f"/history/{pred_id}/report").status_code, 404)

                # Internal PDF error returns sanitized HTTP 500 without exposing local paths
                pred_id_2 = client.post("/predict", json=AI4I_NORMAL_INPUT).json()["prediction_id"]
                with patch(
                    "backend.main.generate_prediction_report_pdf",
                    side_effect=RuntimeError(f"font crash in {tmp}\\secret.ttf"),
                ):
                    err_resp = client.get(f"/history/{pred_id_2}/report")
                self.assertEqual(err_resp.status_code, 500)
                detail = err_resp.json()["detail"]
                self.assertIn("PDF report generation failed", detail)
                self.assertNotIn(str(tmp), detail)


if __name__ == "__main__":
    unittest.main()
