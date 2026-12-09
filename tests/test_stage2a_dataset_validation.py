"""Stage 2A black-box tests for custom CSV upload, inspection, validation, leakage, and security."""

from __future__ import annotations

import json
import os
import re
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from backend.dataset_service import DatasetUploadError, validate_upload_filename
from backend.main import PROJECT_ROOT, create_app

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
    test_case.assertIsNone(
        _WINDOWS_PATH_RE.search(text),
        msg=f"Leaked Windows drive path in response: {text}",
    )
    test_case.assertIsNone(
        _POSIX_ABS_RE.search(text),
        msg=f"Leaked POSIX absolute path in response: {text}",
    )


def _make_valid_csv_bytes(rows: int = 120, *, bom: bool = False) -> bytes:
    rng = np.random.default_rng(42)
    records: list[dict[str, object]] = []
    for i in range(rows - 2):
        target = 1 if (i % 4 == 0) else 0
        records.append(
            {
                "temp_k": round(295.0 + (i % 15) * 0.4 + rng.normal(0, 0.2), 3),
                "pressure_bar": np.nan if i % 10 == 0 else round(10.0 + i * 0.05, 3),
                "mode_cat": ["L", "M", "H"][i % 3],
                "target": target,
            }
        )
    # Inject 2 exact duplicate rows of records[1] (target=0)
    records.append(dict(records[1]))
    records.append(dict(records[1]))
    csv_text = pd.DataFrame(records).to_csv(index=False)
    raw = csv_text.encode("utf-8")
    return (b"\xef\xbb\xbf" + raw) if bom else raw


class Stage2ADatasetValidationTests(unittest.TestCase):
    """Verify CSV upload, inspection, validation rules, leakage guards, and security."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.storage_root = Path(self._tmp.name) / "storage"
        self.app = create_app(storage_dir=self.storage_root)
        self._ctx = TestClient(self.app)
        self.client = self._ctx.__enter__()

    def tearDown(self) -> None:
        self._ctx.__exit__(None, None, None)
        self._tmp.cleanup()

    def test_valid_csv_upload_with_bom_and_inspection_stats(self) -> None:
        raw_bytes = _make_valid_csv_bytes(120, bom=True)
        resp = self.client.post(
            "/custom-lab/upload",
            files={"file": ("Sensor Data.csv", raw_bytes, "text/csv")},
            data={"dataset_name": "Plant_Alpha"},
        )
        self.assertEqual(resp.status_code, 201, msg=resp.text)
        body = resp.json()
        _assert_no_os_paths(self, body, storage_root=self.storage_root)

        self.assertEqual(body["name"], "plant_alpha")
        self.assertEqual(body["original_filename"], "Sensor Data.csv")
        self.assertEqual(body["version"], 1)
        self.assertFalse(body["is_baseline"])
        self.assertEqual(body["storage_scope"], "custom")
        self.assertEqual(body["row_count"], 120)
        self.assertEqual(body["column_count"], 4)
        self.assertEqual(body["duplicate_count"], 2)

        inspection = body["inspection"]
        self.assertEqual(inspection["record_count"], 120)
        self.assertEqual(inspection["column_count"], 4)
        self.assertEqual(inspection["duplicate_rows"], 2)
        self.assertIn("target", inspection["target_candidates"])
        self.assertTrue(
            {"temp_k", "pressure_bar", "mode_cat"}.issubset(set(inspection["suggested_features"]))
        )

        cols_by_name = {col["name"]: col for col in inspection["columns"]}
        self.assertEqual(cols_by_name["temp_k"]["kind"], "numeric")
        self.assertIsNotNone(cols_by_name["temp_k"]["numeric_stats"])
        self.assertEqual(cols_by_name["pressure_bar"]["missing_count"], 12)
        self.assertAlmostEqual(cols_by_name["pressure_bar"]["missing_pct"], 10.0, places=2)
        self.assertEqual(cols_by_name["mode_cat"]["kind"], "categorical")
        self.assertEqual(cols_by_name["mode_cat"]["cardinality"], 3)
        self.assertEqual(len(cols_by_name["mode_cat"]["top_categories"]), 3)
        self.assertTrue(cols_by_name["target"]["is_binary_candidate"])

        dataset_id = body["dataset_id"]
        detail_resp = self.client.get(f"/custom-lab/datasets/{dataset_id}")
        self.assertEqual(detail_resp.status_code, 200)
        self.assertEqual(detail_resp.json()["dataset_id"], dataset_id)
        _assert_no_os_paths(self, detail_resp.json(), storage_root=self.storage_root)

        inspect_no_target = self.client.get(f"/custom-lab/datasets/{dataset_id}/inspect")
        self.assertEqual(inspect_no_target.status_code, 200)
        self.assertIsNone(inspect_no_target.json()["target_distribution"])

        inspect_with_target = self.client.get(
            f"/custom-lab/datasets/{dataset_id}/inspect",
            params={"target_column": "target"},
        )
        self.assertEqual(inspect_with_target.status_code, 200)
        dist = inspect_with_target.json()["target_distribution"]
        self.assertEqual(dist["total_rows"], 120)
        self.assertEqual(dist["usable_rows"], 120)
        self.assertEqual(dist["missing_target_rows"], 0)
        self.assertEqual(dist["class_count"], 2)
        self.assertTrue(dist["is_binary"])
        self.assertEqual(dist["minority_class"], "1")
        self.assertEqual(dist["minority_count"], 30)
        _assert_no_os_paths(self, inspect_with_target.json(), storage_root=self.storage_root)

    def test_invalid_file_extensions_and_mime_types_return_400(self) -> None:
        valid_bytes = _make_valid_csv_bytes(100)
        bad_cases = [
            ("notes.txt", valid_bytes, "text/plain"),
            ("sheet.xlsx", valid_bytes, "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"),
            ("report.pdf", valid_bytes, "application/pdf"),
            ("data.csv", valid_bytes, "application/pdf"),
            ("data.csv", valid_bytes, "application/json"),
            ("data.csv", valid_bytes, "image/png"),
        ]
        for filename, content, mime in bad_cases:
            with self.subTest(filename=filename, mime=mime):
                resp = self.client.post(
                    "/custom-lab/upload",
                    files={"file": (filename, content, mime)},
                )
                self.assertEqual(resp.status_code, 400, msg=resp.text)
                _assert_no_os_paths(self, resp.json(), storage_root=self.storage_root)

    def test_file_size_over_10mb_413_and_empty_or_null_bytes_400(self) -> None:
        oversized = b"a,b\n" + (b"1,2\n" * ((10 * 1024 * 1024) // 4 + 10))
        resp_413 = self.client.post(
            "/custom-lab/upload",
            files={"file": ("huge.csv", oversized, "text/csv")},
        )
        self.assertEqual(resp_413.status_code, 413, msg=resp_413.text)
        _assert_no_os_paths(self, resp_413.json(), storage_root=self.storage_root)

        resp_empty = self.client.post(
            "/custom-lab/upload",
            files={"file": ("empty.csv", b"", "text/csv")},
        )
        self.assertEqual(resp_empty.status_code, 400, msg=resp_empty.text)

        resp_nul = self.client.post(
            "/custom-lab/upload",
            files={"file": ("binary.csv", b"a,b\n1,\x00\n", "text/csv")},
        )
        self.assertEqual(resp_nul.status_code, 400, msg=resp_nul.text)

    def test_csv_row_column_and_raw_header_guards_return_422(self) -> None:
        too_many_rows = ("a,b\n" + ("1,0\n" * 50_001)).encode("utf-8")
        too_few_rows = ("a,b\n" + ("1,0\n" * 99)).encode("utf-8")
        one_column = ("a\n" + ("1\n" * 120)).encode("utf-8")
        empty_header = ("a,,target\n" + ("1,2,0\n" * 120)).encode("utf-8")
        duplicate_header = ("feat,target,feat\n" + ("1,0,2\n" * 120)).encode("utf-8")

        cases = [
            ("over_50000_rows", too_many_rows),
            ("under_100_rows", too_few_rows),
            ("under_2_columns", one_column),
            ("empty_raw_header", empty_header),
            ("duplicate_raw_header", duplicate_header),
        ]
        for label, payload in cases:
            with self.subTest(case=label):
                resp = self.client.post(
                    "/custom-lab/upload",
                    files={"file": (f"{label}.csv", payload, "text/csv")},
                )
                self.assertEqual(resp.status_code, 422, msg=f"{label}: {resp.text}")
                _assert_no_os_paths(self, resp.json(), storage_root=self.storage_root)

    def test_validation_errors_target_features_cardinality_and_non_finite_json_safety(self) -> None:
        rows = 120
        lines = [
            "num_ok,partial_nan_inf,all_nan,all_inf,high_card_cat,dt_col,"
            "target,single_class,multi_class,sparse_target,low_minority"
        ]
        for i in range(rows):
            num_ok = f"{10.0 + (i % 15) * 0.5}"
            if i == 0:
                partial_nan_inf = ""
            elif i == 1:
                partial_nan_inf = "inf"
            elif i == 2:
                partial_nan_inf = "-inf"
            else:
                partial_nan_inf = f"{100.0 + i * 0.1}"

            all_nan = ""
            all_inf = "inf" if i % 2 == 0 else "-inf"
            high_card_cat = f"cat_{i % 25}"
            dt_col = f"2025-01-{(i % 28) + 1:02d} 08:00:00"
            target = "1" if i < 30 else "0"
            single_class = "1"
            multi_class = str(i % 3)
            sparse_target = "" if i < 80 else ("1" if i < 100 else "0")
            low_minority = "1" if i < 10 else "0"
            lines.append(
                ",".join(
                    [
                        num_ok,
                        partial_nan_inf,
                        all_nan,
                        all_inf,
                        high_card_cat,
                        dt_col,
                        target,
                        single_class,
                        multi_class,
                        sparse_target,
                        low_minority,
                    ]
                )
            )
        csv_bytes = ("\n".join(lines) + "\n").encode("utf-8")

        up_resp = self.client.post(
            "/custom-lab/upload",
            files={"file": ("edge_cases.csv", csv_bytes, "text/csv")},
        )
        self.assertEqual(up_resp.status_code, 201, msg=up_resp.text)
        dataset_id = up_resp.json()["dataset_id"]

        # Ensure JSON serialization safety even with NaN and +/-inf in dataset
        json.dumps(up_resp.json(), allow_nan=False)
        _assert_no_os_paths(self, up_resp.json(), storage_root=self.storage_root)

        # /inspect?target_column=missing -> 422
        missing_inspect = self.client.get(
            f"/custom-lab/datasets/{dataset_id}/inspect",
            params={"target_column": "missing_col"},
        )
        self.assertEqual(missing_inspect.status_code, 422)

        def _validate(target_col: str, features: list[str]) -> dict:
            resp = self.client.post(
                f"/custom-lab/datasets/{dataset_id}/validate",
                json={"target_column": target_col, "selected_features": features},
            )
            self.assertEqual(resp.status_code, 200, msg=resp.text)
            body = resp.json()
            json.dumps(body, allow_nan=False)
            _assert_no_os_paths(self, body, storage_root=self.storage_root)
            return body

        # Partial NaN / +/-inf -> valid with imputation warning
        res_ok = _validate("target", ["num_ok", "partial_nan_inf"])
        self.assertTrue(res_ok["valid"])
        self.assertIn("MISSING_VALUES_WILL_BE_IMPUTED", {w["code"] for w in res_ok["warnings"]})

        error_cases = [
            ("missing_target", "does_not_exist", ["num_ok"], "TARGET_NOT_FOUND"),
            ("single_class", "single_class", ["num_ok"], "SINGLE_CLASS_TARGET"),
            ("multi_class", "multi_class", ["num_ok"], "NON_BINARY_TARGET"),
            ("sparse_target", "sparse_target", ["num_ok"], "INSUFFICIENT_USABLE_ROWS"),
            ("low_minority", "low_minority", ["num_ok"], "INSUFFICIENT_MINORITY_SAMPLES"),
            ("high_cardinality", "target", ["high_card_cat"], "EXCESSIVE_CARDINALITY"),
            ("all_nan", "target", ["all_nan"], "ALL_NULL_FEATURE"),
            ("all_inf", "target", ["all_inf"], "ALL_NULL_FEATURE"),
            ("empty_features", "target", [], "EMPTY_FEATURE_SELECTION"),
            ("duplicate_features", "target", ["num_ok", "num_ok"], "DUPLICATE_FEATURE_SELECTION"),
            ("unknown_feature", "target", ["unknown_col"], "UNKNOWN_FEATURE"),
            ("target_in_features", "target", ["target", "num_ok"], "TARGET_IN_FEATURES"),
            ("datetime_feature", "target", ["dt_col"], "UNSUPPORTED_FEATURE_TYPE"),
        ]
        for label, tgt, feats, expected_code in error_cases:
            with self.subTest(case=label):
                res = _validate(tgt, feats)
                self.assertFalse(res["valid"], msg=f"{label}: {res}")
                codes = {err["code"] for err in res["errors"]}
                self.assertIn(expected_code, codes, msg=f"{label}: got {codes}")

        res_sparse = _validate("sparse_target", ["num_ok"])
        self.assertIn("MISSING_TARGET_ROWS", {w["code"] for w in res_sparse["warnings"]})

    def test_target_leakage_guards_vs_identifier_warning(self) -> None:
        rows = 150
        rng = np.random.default_rng(7)
        target = np.array([1 if i < 35 else 0 for i in range(rows)])
        df = pd.DataFrame(
            {
                "UDI": np.arange(1, rows + 1),
                "leaky_num": target.astype(float) * 100.0 + 5.0,
                "leaky_cat": ["FAIL_A" if y == 1 and i % 2 == 0 else ("FAIL_B" if y == 1 else ("OK_C" if i % 2 == 0 else "OK_D")) for i, y in enumerate(target)],
                "clean_num": rng.normal(50.0, 5.0, size=rows),
                "target": target,
            }
        )
        up = self.client.post(
            "/custom-lab/upload",
            files={"file": ("leakage_test.csv", df.to_csv(index=False).encode("utf-8"), "text/csv")},
        )
        self.assertEqual(up.status_code, 201, msg=up.text)
        dataset_id = up.json()["dataset_id"]

        # Numeric correlation >= 0.995 -> TARGET_LEAKAGE_DETECTED
        res_num_leak = self.client.post(
            f"/custom-lab/datasets/{dataset_id}/validate",
            json={"target_column": "target", "selected_features": ["leaky_num", "clean_num"]},
        ).json()
        self.assertFalse(res_num_leak["valid"])
        self.assertIn("TARGET_LEAKAGE_DETECTED", {e["code"] for e in res_num_leak["errors"]})

        # Deterministic categorical mapping H(Y|X)==0 -> TARGET_LEAKAGE_DETECTED
        res_cat_leak = self.client.post(
            f"/custom-lab/datasets/{dataset_id}/validate",
            json={"target_column": "target", "selected_features": ["leaky_cat", "clean_num"]},
        ).json()
        self.assertFalse(res_cat_leak["valid"])
        self.assertIn("TARGET_LEAKAGE_DETECTED", {e["code"] for e in res_cat_leak["errors"]})

        # Unique numeric ID -> IDENTIFIER_COLUMN_SELECTED warning, NOT falsely flagged as leakage
        res_id = self.client.post(
            f"/custom-lab/datasets/{dataset_id}/validate",
            json={"target_column": "target", "selected_features": ["UDI", "clean_num"]},
        ).json()
        self.assertTrue(res_id["valid"], msg=res_id)
        self.assertEqual(res_id["errors"], [])
        warn_codes = {w["code"] for w in res_id["warnings"]}
        self.assertIn("IDENTIFIER_COLUMN_SELECTED", warn_codes)
        self.assertNotIn("TARGET_LEAKAGE_DETECTED", warn_codes)

    def test_security_path_traversal_filenames_and_invalid_ids_return_400(self) -> None:
        valid_bytes = _make_valid_csv_bytes(100)
        unsafe_http_filenames = [
            "../evil.csv",
            "..\\evil.csv",
            "subdir/evil.csv",
            "C:evil.csv",
            ".csv",
            "   ",
        ]
        for bad_name in unsafe_http_filenames:
            with self.subTest(http_filename=repr(bad_name)):
                resp = self.client.post(
                    "/custom-lab/upload",
                    files={"file": (bad_name, valid_bytes, "text/csv")},
                )
                self.assertEqual(resp.status_code, 400, msg=f"{bad_name!r}: {resp.text}")
                _assert_no_os_paths(self, resp.json(), storage_root=self.storage_root)

        # Also test validate_upload_filename directly for filenames that HTTP clients/parsers normalize
        for direct_bad_name in (
            "../evil.csv",
            "..\\evil.csv",
            "subdir/evil.csv",
            "C:\\temp\\evil.csv",
            "evil\x00.csv",
            ".csv",
            "",
            "   ",
        ):
            with self.subTest(direct_filename=repr(direct_bad_name)):
                with self.assertRaises(DatasetUploadError) as ctx:
                    validate_upload_filename(direct_bad_name)
                self.assertEqual(ctx.exception.status_code, 400)

        bad_ids = ["x", "bad!id", "has space", "a" * 65]
        for bad_id in bad_ids:
            with self.subTest(bad_id=bad_id):
                r1 = self.client.get(f"/custom-lab/datasets/{bad_id}")
                self.assertEqual(r1.status_code, 400)
                r2 = self.client.get(f"/custom-lab/datasets/{bad_id}/inspect")
                self.assertEqual(r2.status_code, 400)
                r3 = self.client.post(
                    f"/custom-lab/datasets/{bad_id}/validate",
                    json={"target_column": "target", "selected_features": ["x"]},
                )
                self.assertEqual(r3.status_code, 400)
                r4 = self.client.get(f"/custom-lab/models/{bad_id}")
                self.assertEqual(r4.status_code, 400)
                r5 = self.client.get(f"/custom-lab/training/{bad_id}")
                self.assertEqual(r5.status_code, 400)
                r6 = self.client.get("/custom-lab/models", params={"dataset_id": bad_id})
                self.assertEqual(r6.status_code, 400)
                r7 = self.client.post(
                    "/custom-lab/train",
                    json={
                        "dataset_id": bad_id,
                        "target_column": "target",
                        "selected_features": ["x"],
                    },
                )
                self.assertEqual(r7.status_code, 400)

        # Ensure traversal strings in query/body also yield 400
        r_trav_query = self.client.get("/custom-lab/models", params={"dataset_id": "../secret"})
        self.assertEqual(r_trav_query.status_code, 400)
        r_trav_body = self.client.post(
            "/custom-lab/train",
            json={
                "dataset_id": "..\\secret",
                "target_column": "target",
                "selected_features": ["x"],
            },
        )
        self.assertEqual(r_trav_body.status_code, 400)
        self.assertFalse((self.storage_root / "datasets" / "evil.csv").exists())
        self.assertFalse((Path(os.path.dirname(self.storage_root)) / "evil.csv").exists())


if __name__ == "__main__":
    unittest.main()
