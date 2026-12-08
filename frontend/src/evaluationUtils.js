export const FAILURE_MODE_DISPLAY_ORDER = ["HDF", "PWF", "OSF", "TWF", "RNF"];

export function findSweepPoint(thresholdSweep, targetThreshold) {
  if (!Array.isArray(thresholdSweep) || thresholdSweep.length === 0) {
    return null;
  }

  const target = Number(targetThreshold);
  if (!Number.isFinite(target)) {
    return thresholdSweep[0];
  }

  const rounded = Math.round(target * 100) / 100;
  const exact = thresholdSweep.find(
    (point) => Math.abs(Number(point.threshold) - rounded) < 1e-6
  );
  if (exact) {
    return exact;
  }

  let best = thresholdSweep[0];
  let bestDist = Math.abs(Number(best.threshold) - target);
  for (const point of thresholdSweep) {
    const dist = Math.abs(Number(point.threshold) - target);
    if (dist < bestDist) {
      best = point;
      bestDist = dist;
    }
  }
  return best;
}

export function formatRocSeries(rocCurve) {
  const points = Array.isArray(rocCurve?.points) ? rocCurve.points : [];
  return points
    .map((point) => ({
      x: Number(point.fpr),
      y: Number(point.tpr),
      threshold: point.threshold ?? null,
    }))
    .sort((a, b) => a.x - b.x || a.y - b.y);
}

export function formatPrSeries(prCurve) {
  const points = Array.isArray(prCurve?.points) ? prCurve.points : [];
  return points
    .map((point) => ({
      x: Number(point.recall),
      y: Number(point.precision),
      threshold: point.threshold ?? null,
    }))
    .sort((a, b) => a.x - b.x || b.y - a.y);
}

export function computeOperatingPoint(sweepPoint) {
  if (!sweepPoint) {
    return null;
  }
  return {
    threshold: Number(sweepPoint.threshold),
    fpr: Number(sweepPoint.false_positive_rate),
    tpr: Number(sweepPoint.recall),
    recall: Number(sweepPoint.recall),
    precision: Number(sweepPoint.precision),
  };
}

export function formatMetricComparison(evalData, activeThreshold) {
  const rf = evalData?.models?.random_forest;
  const lr = evalData?.models?.logistic_regression;
  if (!rf || !lr) {
    return [];
  }

  const rfPoint = findSweepPoint(rf.threshold_sweep, activeThreshold);
  const lrPoint = findSweepPoint(lr.threshold_sweep, activeThreshold);
  if (!rfPoint || !lrPoint) {
    return [];
  }

  return [
    {
      key: "accuracy",
      label: "Accuracy",
      scope: "Threshold-dependent",
      lr: lrPoint.accuracy,
      rf: rfPoint.accuracy,
      format: "percent",
    },
    {
      key: "precision",
      label: "Precision",
      scope: "Threshold-dependent",
      lr: lrPoint.precision,
      rf: rfPoint.precision,
      format: "percent",
    },
    {
      key: "recall",
      label: "Recall (Sensitivity)",
      scope: "Threshold-dependent",
      lr: lrPoint.recall,
      rf: rfPoint.recall,
      format: "percent",
    },
    {
      key: "f1_score",
      label: "F1-Score",
      scope: "Threshold-dependent",
      lr: lrPoint.f1_score,
      rf: rfPoint.f1_score,
      format: "percent",
    },
    {
      key: "false_positive_rate",
      label: "False Positive Rate",
      scope: "Lower is better",
      lr: lrPoint.false_positive_rate,
      rf: rfPoint.false_positive_rate,
      format: "percent",
      lowerIsBetter: true,
    },
    {
      key: "false_negative_rate",
      label: "False Negative Rate",
      scope: "Lower is better",
      lr: lrPoint.false_negative_rate,
      rf: rfPoint.false_negative_rate,
      format: "percent",
      lowerIsBetter: true,
    },
    {
      key: "roc_auc",
      label: "ROC-AUC",
      scope: "Threshold-independent",
      lr: lr.metrics?.roc_auc,
      rf: rf.metrics?.roc_auc,
      format: "score",
    },
    {
      key: "pr_auc",
      label: "PR-AUC (Avg Precision)",
      scope: "Threshold-independent",
      lr: lr.metrics?.pr_auc,
      rf: rf.metrics?.pr_auc,
      format: "score",
    },
  ];
}

export function formatTradeoffSeries(modelData) {
  const sweep = Array.isArray(modelData?.threshold_sweep)
    ? modelData.threshold_sweep
    : [];
  return sweep.map((point) => ({
    threshold: Number(point.threshold),
    precision: Number(point.precision),
    recall: Number(point.recall),
    f1_score: Number(point.f1_score),
  }));
}

export function getFailureModeRows(fmEvalData, thresholdMode = "selected") {
  const modes = fmEvalData?.modes;
  if (!modes || typeof modes !== "object") {
    return [];
  }

  const orderedCodes = FAILURE_MODE_DISPLAY_ORDER.filter((code) => code in modes);
  for (const code of Object.keys(modes)) {
    if (!orderedCodes.includes(code)) {
      orderedCodes.push(code);
    }
  }

  return orderedCodes.map((code) => {
    const entry = modes[code];
    const metrics =
      thresholdMode === "default"
        ? entry.metrics_at_default_threshold
        : entry.metrics_at_selected_threshold;

    return {
      code: entry.code || code,
      name: entry.name,
      reliability: entry.reliability,
      evidence_note: entry.evidence_note,
      selected_threshold: Number(entry.selected_threshold),
      oof_best_f1: Number(entry.oof_best_f1),
      threshold_selection_note: entry.threshold_selection_note,
      pr_auc: Number(entry.pr_auc),
      roc_auc: entry.roc_auc !== null && entry.roc_auc !== undefined ? Number(entry.roc_auc) : null,
      roc_auc_note: entry.roc_auc_note,
      sample_counts: entry.sample_counts,
      metrics,
    };
  });
}
