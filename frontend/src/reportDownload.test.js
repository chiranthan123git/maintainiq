import test from "node:test";
import assert from "node:assert/strict";

import { parseReportFilename } from "./reportDownload.js";

test("extracts sanitized filename from Content-Disposition header", () => {
  assert.equal(
    parseReportFilename('attachment; filename="prediction_report_pred_abc123.pdf"', "pred_abc123"),
    "prediction_report_pred_abc123.pdf"
  );
});

test("falls back cleanly and sanitizes traversal characters in header filenames", () => {
  assert.equal(
    parseReportFilename(null, "pred_xyz"),
    "prediction_report_pred_xyz.pdf"
  );
  assert.equal(
    parseReportFilename('attachment; filename="../bad:name?.pdf"', "pred_xyz"),
    ".._bad_name_.pdf"
  );
});
