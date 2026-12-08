import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

import {
  computeOperatingPoint,
  findSweepPoint,
  formatMetricComparison,
  formatPrSeries,
  formatRocSeries,
  formatTradeoffSeries,
  getFailureModeRows,
} from "./evaluationUtils.js";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const repoRoot = path.resolve(__dirname, "..", "..");
const evalData = JSON.parse(
  fs.readFileSync(path.join(repoRoot, "models", "evaluation_summary.json"), "utf8")
);
const fmEvalData = JSON.parse(
  fs.readFileSync(
    path.join(repoRoot, "models", "failure_modes", "evaluation.json"),
    "utf8"
  )
);

test("findSweepPoint matches exact thresholds and falls back to nearest", () => {
  const rfSweep = evalData.models.random_forest.threshold_sweep;
  assert.equal(rfSweep.length, 91);

  const at05 = findSweepPoint(rfSweep, 0.5);
  assert.equal(at05.threshold, 0.5);
  assert.equal(at05.tp, 53);
  assert.equal(at05.fp, 38);
  assert.equal(at05.fn, 15);
  assert.equal(at05.tn, 1894);

  const atBest = findSweepPoint(rfSweep, 0.61);
  assert.equal(atBest.threshold, 0.61);
  assert.equal(atBest.f1_score, 0.7015);

  const clampedLow = findSweepPoint(rfSweep, 0.01);
  assert.equal(clampedLow.threshold, 0.05);
});

test("confusion matrix invariants hold across all 91 thresholds for both models", () => {
  for (const key of ["random_forest", "logistic_regression"]) {
    const sweep = evalData.models[key].threshold_sweep;
    for (const point of sweep) {
      assert.equal(point.tn + point.fp + point.fn + point.tp, 2000);
      assert.equal(point.tp + point.fn, 68);
      assert.equal(point.tn + point.fp, 1932);
      assert.equal(point.predicted_positives, point.tp + point.fp);
    }
  }
});

test("formatRocSeries and formatPrSeries produce monotonically ordered coordinates", () => {
  const rfRoc = formatRocSeries(evalData.models.random_forest.roc_curve);
  assert.equal(rfRoc.length, 156);
  for (let i = 1; i < rfRoc.length; i++) {
    assert.ok(rfRoc[i].x >= rfRoc[i - 1].x);
  }

  const rfPr = formatPrSeries(evalData.models.random_forest.pr_curve);
  assert.equal(rfPr.length, 200);
  assert.equal(rfPr[0].x, 0);
  assert.equal(rfPr[rfPr.length - 1].x, 1);
  for (let i = 1; i < rfPr.length; i++) {
    assert.ok(rfPr[i].x >= rfPr[i - 1].x);
  }
});

test("formatMetricComparison and computeOperatingPoint synchronize with active threshold", () => {
  const rows05 = formatMetricComparison(evalData, 0.5);
  assert.equal(rows05.length, 8);

  const f1Row05 = rows05.find((r) => r.key === "f1_score");
  assert.equal(f1Row05.rf, 0.6667);
  assert.equal(f1Row05.lr, 0.2419);

  const rows07 = formatMetricComparison(evalData, 0.7);
  const precRow07 = rows07.find((r) => r.key === "precision");
  const rfAt07 = findSweepPoint(evalData.models.random_forest.threshold_sweep, 0.7);
  assert.equal(precRow07.rf, rfAt07.precision);

  const op = computeOperatingPoint(rfAt07);
  assert.equal(op.fpr, rfAt07.false_positive_rate);
  assert.equal(op.tpr, rfAt07.recall);
  assert.equal(op.precision, rfAt07.precision);

  const series = formatTradeoffSeries(evalData.models.logistic_regression);
  assert.equal(series.length, 91);
});

test("getFailureModeRows preserves all 5 modes and reliability separation", () => {
  const selectedRows = getFailureModeRows(fmEvalData, "selected");
  assert.equal(selectedRows.length, 5);
  assert.deepEqual(
    selectedRows.map((r) => r.code),
    ["HDF", "PWF", "OSF", "TWF", "RNF"]
  );

  const twf = selectedRows.find((r) => r.code === "TWF");
  assert.equal(twf.reliability, "weak");
  assert.equal(twf.metrics.threshold, 0.1);
  assert.equal(twf.sample_counts.test_positive, 9);

  const rnf = selectedRows.find((r) => r.code === "RNF");
  assert.equal(rnf.reliability, "unreliable");
  assert.equal(rnf.sample_counts.test_positive, 4);

  const defaultRows = getFailureModeRows(fmEvalData, "default");
  const twfDefault = defaultRows.find((r) => r.code === "TWF");
  assert.equal(twfDefault.metrics.threshold, 0.5);
});
