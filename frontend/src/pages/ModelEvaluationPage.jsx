import { useState, useEffect, useMemo } from "react";
import {
  Activity,
  AlertTriangle,
  GitCompareArrows,
  Grid2x2,
  Info,
  Layers,
  SlidersHorizontal,
  TrendingUp,
} from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  LabelList,
  Legend,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

import { readApiErrorMessage } from "../validation.js";
import {
  computeOperatingPoint,
  findSweepPoint,
  formatMetricComparison,
  formatPrSeries,
  formatRocSeries,
  formatTradeoffSeries,
  getFailureModeRows,
} from "../evaluationUtils.js";

const tooltipStyle = {
  backgroundColor: "var(--surface)",
  borderColor: "var(--border)",
  borderRadius: "8px",
  color: "var(--text)",
  fontSize: "12.5px",
  boxShadow: "var(--shadow)",
  padding: "8px 12px",
};

const RELIABILITY_LABELS = {
  strong: { label: "Strong Signal", className: "fm-reliability--strong" },
  weak: { label: "Weak · High FP", className: "fm-reliability--weak" },
  unreliable: { label: "Unreliable", className: "fm-reliability--unreliable" },
};

function formatMetricValue(val, format) {
  if (val === null || val === undefined || !Number.isFinite(Number(val))) {
    return "N/A";
  }
  const num = Number(val);
  if (format === "percent") {
    return `${(num * 100).toFixed(2)}%`;
  }
  return num.toFixed(4);
}

function formatDelta(rfVal, lrVal, format, lowerIsBetter = false) {
  if (
    rfVal === null ||
    lrVal === null ||
    !Number.isFinite(Number(rfVal)) ||
    !Number.isFinite(Number(lrVal))
  ) {
    return { text: "—", tone: "neutral" };
  }
  const diff = Number(rfVal) - Number(lrVal);
  const absFormatted =
    format === "percent"
      ? `${diff >= 0 ? "+" : ""}${(diff * 100).toFixed(2)} pts`
      : `${diff >= 0 ? "+" : ""}${diff.toFixed(4)}`;

  if (Math.abs(diff) < 1e-6) {
    return { text: absFormatted, tone: "neutral" };
  }
  const improved = lowerIsBetter ? diff < 0 : diff > 0;
  return { text: absFormatted, tone: improved ? "better" : "worse" };
}

function DynamicConfusionMatrixCard({ title, subtitle, sweepPoint, accent }) {
  if (!sweepPoint) {
    return null;
  }

  return (
    <div className={`eval-cm-card eval-cm-card--${accent}`}>
      <div className="eval-cm-header">
        <div>
          <h4>{title}</h4>
          <span>{subtitle}</span>
        </div>
        <span className="eval-cm-badge">
          Threshold {Number(sweepPoint.threshold).toFixed(2)}
        </span>
      </div>

      <div className="confusion-matrix eval-cm-grid">
        <div className="matrix-corner" />
        <div className="matrix-axis">Pred: Normal</div>
        <div className="matrix-axis">Pred: Failure</div>

        <div className="matrix-row-label">Actual: Normal</div>
        <div className="matrix-cell true-value">
          <strong>{sweepPoint.tn.toLocaleString("en-IN")}</strong>
          <span>True Negative</span>
        </div>
        <div className="matrix-cell false-value">
          <strong>{sweepPoint.fp.toLocaleString("en-IN")}</strong>
          <span>False Positive</span>
        </div>

        <div className="matrix-row-label">Actual: Failure</div>
        <div className="matrix-cell false-value">
          <strong>{sweepPoint.fn.toLocaleString("en-IN")}</strong>
          <span>False Negative</span>
        </div>
        <div className="matrix-cell true-value">
          <strong>{sweepPoint.tp.toLocaleString("en-IN")}</strong>
          <span>True Positive</span>
        </div>
      </div>

      <div className="eval-cm-stats">
        <div>
          <span>Predicted Failures</span>
          <strong>{sweepPoint.predicted_positives.toLocaleString("en-IN")}</strong>
        </div>
        <div>
          <span>False Positive Rate</span>
          <strong>{(sweepPoint.false_positive_rate * 100).toFixed(2)}%</strong>
        </div>
        <div>
          <span>False Negative Rate</span>
          <strong>{(sweepPoint.false_negative_rate * 100).toFixed(2)}%</strong>
        </div>
      </div>

      <p className="eval-cm-footnote">
        Caught <strong>{sweepPoint.tp}</strong> of {sweepPoint.tp + sweepPoint.fn} failures;
        missed <strong>{sweepPoint.fn}</strong> (FN) and triggered{" "}
        <strong>{sweepPoint.fp}</strong> false alarms (FP).
      </p>
    </div>
  );
}

const invisiblePointShape = () => <g />;

export default function ModelEvaluationPage({ apiBaseUrl }) {
  const [evalData, setEvalData] = useState(null);
  const [fmEvalData, setFmEvalData] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [fmError, setFmError] = useState("");

  const [threshold, setThreshold] = useState(0.5);
  const [tradeoffModel, setTradeoffModel] = useState("random_forest");
  const [fmThresholdMode, setFmThresholdMode] = useState("selected");
  const [reloadTick, setReloadTick] = useState(0);

  useEffect(() => {
    let cancelled = false;

    const load = async () => {
      try {
        const [evalRes, fmRes] = await Promise.all([
          fetch(`${apiBaseUrl}/evaluation`),
          fetch(`${apiBaseUrl}/failure-modes/evaluation`),
        ]);

        if (!evalRes.ok) {
          const message = await readApiErrorMessage(
            evalRes,
            "Failed to load model evaluation summary"
          );
          throw new Error(message);
        }
        const parsedEval = await evalRes.json();
        if (cancelled) return;
        setEvalData(parsedEval);

        if (fmRes.ok) {
          const parsedFm = await fmRes.json();
          if (!cancelled) {
            setFmEvalData(parsedFm);
            setFmError("");
          }
        } else {
          const fmMsg = await readApiErrorMessage(
            fmRes,
            "Failure-mode evaluation summary unavailable"
          );
          if (!cancelled) {
            setFmEvalData(null);
            setFmError(fmMsg);
          }
        }
      } catch (err) {
        if (!cancelled) {
          setError(
            err instanceof TypeError
              ? "Unable to connect to the evaluation API. Make sure FastAPI is running on port 8000."
              : err instanceof Error && err.message
                ? err.message
                : "Unable to load evaluation metrics."
          );
        }
      } finally {
        if (!cancelled) {
          setLoading(false);
        }
      }
    };

    load();
    return () => {
      cancelled = true;
    };
  }, [apiBaseUrl, reloadTick]);

  const handleRetry = () => {
    setLoading(true);
    setError("");
    setFmError("");
    setReloadTick((n) => n + 1);
  };

  const rfModel = evalData?.models?.random_forest;
  const lrModel = evalData?.models?.logistic_regression;

  const rfSweep = useMemo(
    () => findSweepPoint(rfModel?.threshold_sweep, threshold),
    [rfModel, threshold]
  );
  const lrSweep = useMemo(
    () => findSweepPoint(lrModel?.threshold_sweep, threshold),
    [lrModel, threshold]
  );

  const comparisonRows = useMemo(
    () => formatMetricComparison(evalData, threshold),
    [evalData, threshold]
  );

  const rfRocData = useMemo(() => formatRocSeries(rfModel?.roc_curve), [rfModel]);
  const lrRocData = useMemo(() => formatRocSeries(lrModel?.roc_curve), [lrModel]);
  const rfPrData = useMemo(() => formatPrSeries(rfModel?.pr_curve), [rfModel]);
  const lrPrData = useMemo(() => formatPrSeries(lrModel?.pr_curve), [lrModel]);

  const rfOperating = useMemo(() => computeOperatingPoint(rfSweep), [rfSweep]);
  const lrOperating = useMemo(() => computeOperatingPoint(lrSweep), [lrSweep]);

  const tradeoffSeries = useMemo(() => {
    const selected = tradeoffModel === "logistic_regression" ? lrModel : rfModel;
    return formatTradeoffSeries(selected);
  }, [tradeoffModel, rfModel, lrModel]);

  const failureModeRows = useMemo(
    () => getFailureModeRows(fmEvalData, fmThresholdMode),
    [fmEvalData, fmThresholdMode]
  );

  if (loading) {
    return (
      <section className="panel analytics-loading-panel">
        <Activity size={22} className="spin-indicator" style={{ color: "var(--blue)" }} />
        <p>Loading held-out model evaluation metrics and curves...</p>
      </section>
    );
  }

  if (error || !evalData || !rfModel || !lrModel) {
    return (
      <section className="panel prediction-error eval-error-panel">
        <div>
          <AlertTriangle size={20} />
          <span>{error || "Model evaluation payload is incomplete."}</span>
        </div>
        <button type="button" className="explain-button" onClick={handleRetry}>
          Retry Evaluation Fetch
        </button>
      </section>
    );
  }

  const datasetMeta = evalData.dataset;
  const baselinePrevalence = Number(
    (datasetMeta.test_failures / datasetMeta.test_rows).toFixed(4)
  );
  const rfBestThreshold = Number(rfModel.best_f1_threshold?.threshold ?? 0.61);
  const lrBestThreshold = Number(lrModel.best_f1_threshold?.threshold ?? 0.82);

  return (
    <div className="eval-page">
      {/* ================================================================
          PART A: OVERALL BINARY MACHINE FAILURE EVALUATION
         ================================================================ */}
      <section className="panel eval-section-panel">
        <div className="panel-heading">
          <div>
            <div className="eval-section-tag">PART A · OVERALL BINARY FAILURE MODEL (MACHINE FAILURE: 0 vs 1)</div>
            <h3>Logistic Regression vs. Random Forest Evaluation</h3>
            <p>
              {datasetMeta.split_strategy} · {datasetMeta.test_rows.toLocaleString("en-IN")} held-out
              test records ({datasetMeta.test_failures} failures, {(baselinePrevalence * 100).toFixed(2)}%)
            </p>
          </div>
          <span className="panel-icon"><GitCompareArrows size={19} /></span>
        </div>

        <div className="eval-meta-strip">
          <div className="eval-meta-item">
            <span>INPUT FEATURES (6)</span>
            <strong>{datasetMeta.feature_columns.join(", ")}</strong>
          </div>
          <div className="eval-meta-item">
            <span>EXCLUDED COLUMNS ({datasetMeta.excluded_columns.length})</span>
            <strong>{datasetMeta.excluded_columns.join(", ")}</strong>
          </div>
          <div className="eval-meta-item">
            <span>ARTIFACTS EVALUATED</span>
            <strong>Preserved rf_pipeline.joblib vs. reconstructed LogisticRegression baseline</strong>
          </div>
        </div>

        {/* Interactive Classification Threshold Controller */}
        <div className="eval-threshold-card">
          <div className="eval-threshold-header">
            <div className="eval-threshold-title">
              <SlidersHorizontal size={17} />
              <div>
                <strong>Shared Classification Threshold Analysis</strong>
                <span>
                  Moves the decision boundary P(Failure) &ge; {threshold.toFixed(2)} simultaneously across both models
                </span>
              </div>
            </div>
            <div className="eval-threshold-readout">{threshold.toFixed(2)}</div>
          </div>

          <div className="eval-slider-row">
            <span className="eval-slider-bound">0.05 (High Recall)</span>
            <input
              type="range"
              min="0.05"
              max="0.95"
              step="0.01"
              value={threshold}
              onChange={(e) => setThreshold(Number(e.target.value))}
              aria-label="Classification probability threshold"
              className="eval-threshold-slider"
            />
            <span className="eval-slider-bound">0.95 (High Precision)</span>
          </div>

          <div className="eval-preset-row">
            <button
              type="button"
              className={`param-tab ${Math.abs(threshold - 0.5) < 1e-6 ? "param-tab--active" : ""}`}
              onClick={() => setThreshold(0.5)}
            >
              Default Threshold (0.50)
            </button>
            <button
              type="button"
              className={`param-tab ${Math.abs(threshold - rfBestThreshold) < 1e-6 ? "param-tab--active" : ""}`}
              onClick={() => setThreshold(rfBestThreshold)}
            >
              RF Best F1 ({rfBestThreshold.toFixed(2)})
            </button>
            <button
              type="button"
              className={`param-tab ${Math.abs(threshold - lrBestThreshold) < 1e-6 ? "param-tab--active" : ""}`}
              onClick={() => setThreshold(lrBestThreshold)}
            >
              LogReg Best F1 ({lrBestThreshold.toFixed(2)})
            </button>
          </div>

          <div className="eval-calibration-note">
            <Info size={15} />
            <span>{evalData.notes?.threshold_and_calibration}</span>
          </div>
        </div>

        {/* Side-by-Side Metric Comparison Table */}
        <div className="eval-subsection">
          <div className="eval-subsection-heading">
            <h4>Side-by-Side Metric Comparison (Threshold {threshold.toFixed(2)})</h4>
            <span>Held-out test set ({datasetMeta.test_rows.toLocaleString("en-IN")} records)</span>
          </div>

          <div className="eval-table-wrap">
            <table className="eval-table">
              <thead>
                <tr>
                  <th>Metric</th>
                  <th>Scope</th>
                  <th>Logistic Regression (Baseline)</th>
                  <th>Random Forest (Primary)</th>
                  <th>RF vs. LogReg</th>
                </tr>
              </thead>
              <tbody>
                {comparisonRows.map((row) => {
                  const delta = formatDelta(
                    row.rf,
                    row.lr,
                    row.format,
                    row.lowerIsBetter
                  );
                  return (
                    <tr key={row.key}>
                      <td><strong>{row.label}</strong></td>
                      <td className="eval-muted-cell">{row.scope}</td>
                      <td>{formatMetricValue(row.lr, row.format)}</td>
                      <td className="eval-strong-cell">
                        {formatMetricValue(row.rf, row.format)}
                      </td>
                      <td>
                        <span className={`eval-delta eval-delta--${delta.tone}`}>
                          {delta.text}
                        </span>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </div>

        {/* Side-by-Side Dynamic Confusion Matrices */}
        <div className="eval-subsection">
          <div className="eval-subsection-heading">
            <h4>Side-by-Side Confusion Matrices (Threshold {threshold.toFixed(2)})</h4>
            <span><Grid2x2 size={15} /> Updates dynamically for both models</span>
          </div>

          <div className="eval-cm-grid-2col">
            <DynamicConfusionMatrixCard
              title="Random Forest Classifier (Primary)"
              subtitle="Preserved models/rf_pipeline.joblib"
              sweepPoint={rfSweep}
              accent="cyan"
            />
            <DynamicConfusionMatrixCard
              title="Logistic Regression (Baseline)"
              subtitle="Reconstructed class-balanced linear model"
              sweepPoint={lrSweep}
              accent="amber"
            />
          </div>

          <div className="analytics-advisory-box">
            <AlertTriangle size={17} className="warning-icon" />
            <div>
              <strong>Understanding False Positives vs. False Negatives</strong>
              <p>{evalData.notes?.error_tradeoff}</p>
            </div>
          </div>
        </div>

        {/* Threshold Trade-off LineChart */}
        <div className="eval-subsection">
          <div className="eval-subsection-heading">
            <h4>Precision, Recall &amp; F1 Trade-Off Across Thresholds (0.05 – 0.95)</h4>
            <div className="eval-toggle-group">
              <button
                type="button"
                className={`param-tab ${tradeoffModel === "random_forest" ? "param-tab--active" : ""}`}
                onClick={() => setTradeoffModel("random_forest")}
              >
                Random Forest
              </button>
              <button
                type="button"
                className={`param-tab ${tradeoffModel === "logistic_regression" ? "param-tab--active" : ""}`}
                onClick={() => setTradeoffModel("logistic_regression")}
              >
                Logistic Regression
              </button>
            </div>
          </div>

          <div className="eval-chart-card">
            <ResponsiveContainer width="100%" height={275}>
              <LineChart
                data={tradeoffSeries}
                margin={{ top: 14, right: 20, bottom: 10, left: 0 }}
              >
                <CartesianGrid strokeDasharray="3 3" stroke="var(--border)" />
                <XAxis
                  dataKey="threshold"
                  type="number"
                  domain={[0.05, 0.95]}
                  tickCount={10}
                  tickFormatter={(v) => Number(v).toFixed(2)}
                  stroke="var(--muted)"
                  tick={{ fill: "var(--muted)", fontSize: 12 }}
                />
                <YAxis
                  domain={[0, 1]}
                  tickFormatter={(v) => `${Math.round(v * 100)}%`}
                  stroke="var(--muted)"
                  tick={{ fill: "var(--muted)", fontSize: 12 }}
                />
                <Tooltip
                  labelFormatter={(val) => `Threshold: ${Number(val).toFixed(2)}`}
                  formatter={(val, name) => [`${(Number(val) * 100).toFixed(2)}%`, name]}
                  contentStyle={tooltipStyle}
                  itemStyle={{ color: "var(--text)" }}
                  labelStyle={{ color: "var(--text)", fontWeight: 600 }}
                />
                <Legend />
                <ReferenceLine
                  x={threshold}
                  stroke="var(--text)"
                  strokeDasharray="4 4"
                  strokeWidth={1.5}
                />
                <Line
                  type="monotone"
                  dataKey="precision"
                  name="Precision"
                  stroke="var(--blue)"
                  strokeWidth={2.2}
                  dot={false}
                  isAnimationActive={false}
                />
                <Line
                  type="monotone"
                  dataKey="recall"
                  name="Recall"
                  stroke="var(--amber)"
                  strokeWidth={2.2}
                  dot={false}
                  isAnimationActive={false}
                />
                <Line
                  type="monotone"
                  dataKey="f1_score"
                  name="F1-Score"
                  stroke="var(--green)"
                  strokeWidth={2.4}
                  dot={false}
                  isAnimationActive={false}
                />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>

        {/* ROC & Precision-Recall Curves */}
        <div className="eval-curves-grid">
          <div className="eval-chart-card">
            <div className="eval-chart-title">
              <div>
                <h4>ROC Curve (Receiver Operating Characteristic)</h4>
                <p>
                  RF AUC: <strong>{rfModel.metrics.roc_auc.toFixed(4)}</strong> · LogReg AUC:{" "}
                  <strong>{lrModel.metrics.roc_auc.toFixed(4)}</strong> · Dashed line: random chance (0.50)
                </p>
              </div>
              <TrendingUp size={17} />
            </div>

            <ResponsiveContainer width="100%" height={280}>
              <ScatterChart margin={{ top: 14, right: 18, bottom: 18, left: 0 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="var(--border)" />
                <XAxis
                  type="number"
                  dataKey="x"
                  domain={[0, 1]}
                  tickCount={6}
                  name="False Positive Rate"
                  stroke="var(--muted)"
                  tick={{ fill: "var(--muted)", fontSize: 11.5 }}
                  label={{
                    value: "False Positive Rate",
                    position: "insideBottom",
                    offset: -10,
                    fill: "var(--muted)",
                    fontSize: 12,
                  }}
                />
                <YAxis
                  type="number"
                  dataKey="y"
                  domain={[0, 1]}
                  tickCount={6}
                  name="True Positive Rate"
                  stroke="var(--muted)"
                  tick={{ fill: "var(--muted)", fontSize: 11.5 }}
                />
                <Tooltip
                  cursor={{ strokeDasharray: "3 3" }}
                  formatter={(val, name) => [Number(val).toFixed(4), name]}
                  contentStyle={tooltipStyle}
                  itemStyle={{ color: "var(--text)" }}
                  labelStyle={{ color: "var(--text)", fontWeight: 600 }}
                />
                <Legend verticalAlign="top" height={32} />
                <ReferenceLine
                  segment={[{ x: 0, y: 0 }, { x: 1, y: 1 }]}
                  stroke="var(--muted)"
                  strokeDasharray="4 4"
                />
                <Scatter
                  name={`Random Forest (${rfModel.metrics.roc_auc.toFixed(4)})`}
                  data={rfRocData}
                  fill="var(--blue)"
                  line={{ stroke: "var(--blue)", strokeWidth: 2.3 }}
                  lineType="joint"
                  shape={invisiblePointShape}
                  isAnimationActive={false}
                />
                <Scatter
                  name={`Logistic Regression (${lrModel.metrics.roc_auc.toFixed(4)})`}
                  data={lrRocData}
                  fill="var(--amber)"
                  line={{ stroke: "var(--amber)", strokeWidth: 2 }}
                  lineType="joint"
                  shape={invisiblePointShape}
                  isAnimationActive={false}
                />
                {rfOperating && (
                  <Scatter
                    name={`RF @ ${rfOperating.threshold.toFixed(2)}`}
                    data={[{ x: rfOperating.fpr, y: rfOperating.tpr }]}
                    fill="var(--green)"
                    isAnimationActive={false}
                  />
                )}
                {lrOperating && (
                  <Scatter
                    name={`LogReg @ ${lrOperating.threshold.toFixed(2)}`}
                    data={[{ x: lrOperating.fpr, y: lrOperating.tpr }]}
                    fill="var(--red)"
                    isAnimationActive={false}
                  />
                )}
              </ScatterChart>
            </ResponsiveContainer>
          </div>

          <div className="eval-chart-card">
            <div className="eval-chart-title">
              <div>
                <h4>Precision-Recall Curve</h4>
                <p>
                  RF PR-AUC: <strong>{rfModel.metrics.pr_auc.toFixed(4)}</strong> · LogReg PR-AUC:{" "}
                  <strong>{lrModel.metrics.pr_auc.toFixed(4)}</strong> · Baseline:{" "}
                  {(baselinePrevalence * 100).toFixed(2)}% prevalence
                </p>
              </div>
              <Activity size={17} />
            </div>

            <ResponsiveContainer width="100%" height={280}>
              <ScatterChart margin={{ top: 14, right: 18, bottom: 18, left: 0 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="var(--border)" />
                <XAxis
                  type="number"
                  dataKey="x"
                  domain={[0, 1]}
                  tickCount={6}
                  name="Recall"
                  stroke="var(--muted)"
                  tick={{ fill: "var(--muted)", fontSize: 11.5 }}
                  label={{
                    value: "Recall",
                    position: "insideBottom",
                    offset: -10,
                    fill: "var(--muted)",
                    fontSize: 12,
                  }}
                />
                <YAxis
                  type="number"
                  dataKey="y"
                  domain={[0, 1]}
                  tickCount={6}
                  name="Precision"
                  stroke="var(--muted)"
                  tick={{ fill: "var(--muted)", fontSize: 11.5 }}
                />
                <Tooltip
                  cursor={{ strokeDasharray: "3 3" }}
                  formatter={(val, name) => [Number(val).toFixed(4), name]}
                  contentStyle={tooltipStyle}
                  itemStyle={{ color: "var(--text)" }}
                  labelStyle={{ color: "var(--text)", fontWeight: 600 }}
                />
                <Legend verticalAlign="top" height={32} />
                <ReferenceLine
                  y={baselinePrevalence}
                  stroke="var(--muted)"
                  strokeDasharray="4 4"
                />
                <Scatter
                  name={`Random Forest (${rfModel.metrics.pr_auc.toFixed(4)})`}
                  data={rfPrData}
                  fill="var(--blue)"
                  line={{ stroke: "var(--blue)", strokeWidth: 2.3 }}
                  lineType="joint"
                  shape={invisiblePointShape}
                  isAnimationActive={false}
                />
                <Scatter
                  name={`Logistic Regression (${lrModel.metrics.pr_auc.toFixed(4)})`}
                  data={lrPrData}
                  fill="var(--amber)"
                  line={{ stroke: "var(--amber)", strokeWidth: 2 }}
                  lineType="joint"
                  shape={invisiblePointShape}
                  isAnimationActive={false}
                />
                {rfOperating && (
                  <Scatter
                    name={`RF @ ${rfOperating.threshold.toFixed(2)}`}
                    data={[{ x: rfOperating.recall, y: rfOperating.precision }]}
                    fill="var(--green)"
                    isAnimationActive={false}
                  />
                )}
                {lrOperating && (
                  <Scatter
                    name={`LogReg @ ${lrOperating.threshold.toFixed(2)}`}
                    data={[{ x: lrOperating.recall, y: lrOperating.precision }]}
                    fill="var(--red)"
                    isAnimationActive={false}
                  />
                )}
              </ScatterChart>
            </ResponsiveContainer>
          </div>
        </div>

        <p className="eval-curve-footnote">{evalData.notes?.curve_computation}</p>
      </section>

      {/* ================================================================
          PART B: INDIVIDUAL FAILURE-MODE CLASSIFIERS EVALUATION
         ================================================================ */}
      <section className="panel eval-section-panel">
        <div className="panel-heading">
          <div>
            <div className="eval-section-tag eval-section-tag--modes">
              PART B · INDIVIDUAL FAILURE-MODE EVALUATIONS (5 INDEPENDENT CLASSIFIERS)
            </div>
            <h3>Multi-Label Failure-Mode Benchmark (HDF, PWF, OSF, TWF, RNF)</h3>
            <p>
              Evaluated separately from Part A on a shared multi-label stratified 80/20 split (2,000 test rows)
            </p>
          </div>
          <span className="panel-icon"><Layers size={19} /></span>
        </div>

        {fmError || !fmEvalData ? (
          <div className="prediction-error">{fmError || "Failure-mode evaluation unavailable."}</div>
        ) : (
          <>
            <div className="fm-coexistence-note">
              <Info size={16} />
              <div>
                <strong>Distinct Evaluation Scope:</strong>{" "}
                {fmEvalData.split?.strategy}. {fmEvalData.notes?.non_exclusivity}{" "}
                {fmEvalData.notes?.synthetic_labels}
              </div>
            </div>

            <div className="eval-subsection-heading" style={{ marginTop: 18 }}>
              <h4>Held-Out PR-AUC Comparison Across Failure Modes</h4>
              <div className="eval-toggle-group">
                <button
                  type="button"
                  className={`param-tab ${fmThresholdMode === "selected" ? "param-tab--active" : ""}`}
                  onClick={() => setFmThresholdMode("selected")}
                >
                  OOF Selected Thresholds
                </button>
                <button
                  type="button"
                  className={`param-tab ${fmThresholdMode === "default" ? "param-tab--active" : ""}`}
                  onClick={() => setFmThresholdMode("default")}
                >
                  Default 0.50 Threshold
                </button>
              </div>
            </div>

            <div className="eval-chart-card">
              <ResponsiveContainer width="100%" height={235}>
                <BarChart
                  data={failureModeRows}
                  margin={{ top: 18, right: 20, left: -5, bottom: 8 }}
                >
                  <CartesianGrid strokeDasharray="3 3" stroke="var(--border)" vertical={false} />
                  <XAxis
                    dataKey="code"
                    stroke="var(--muted)"
                    tick={{ fill: "var(--text)", fontSize: 13, fontWeight: 700 }}
                  />
                  <YAxis
                    domain={[0, 1]}
                    stroke="var(--muted)"
                    tick={{ fill: "var(--muted)", fontSize: 12 }}
                  />
                  <Tooltip
                    formatter={(val) => [Number(val).toFixed(4), "Held-Out PR-AUC"]}
                    contentStyle={tooltipStyle}
                    itemStyle={{ color: "var(--text)" }}
                    labelStyle={{ color: "var(--text)", fontWeight: 600 }}
                  />
                  <Bar dataKey="pr_auc" radius={[4, 4, 0, 0]} maxBarSize={52} isAnimationActive={false}>
                    {failureModeRows.map((row) => (
                      <Cell
                        key={row.code}
                        fill={
                          row.reliability === "strong"
                            ? "var(--blue)"
                            : row.reliability === "weak"
                              ? "var(--amber)"
                              : "var(--muted)"
                        }
                      />
                    ))}
                    <LabelList
                      dataKey="pr_auc"
                      position="top"
                      formatter={(v) => Number(v).toFixed(3)}
                      fill="var(--text)"
                      fontSize={12}
                      fontWeight={700}
                    />
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>

            <div className="eval-table-wrap" style={{ marginTop: 18 }}>
              <table className="eval-table">
                <thead>
                  <tr>
                    <th>Mode</th>
                    <th>Reliability</th>
                    <th>Test+ / Total+</th>
                    <th>Threshold</th>
                    <th>Precision</th>
                    <th>Recall</th>
                    <th>F1-Score</th>
                    <th>PR-AUC</th>
                    <th>ROC-AUC</th>
                    <th>Confusion (TP / FP / FN / TN)</th>
                  </tr>
                </thead>
                <tbody>
                  {failureModeRows.map((row) => {
                    const rel =
                      RELIABILITY_LABELS[row.reliability] || RELIABILITY_LABELS.weak;
                    const m = row.metrics || {};
                    return (
                      <tr key={row.code}>
                        <td>
                          <strong>{row.code}</strong>
                          <div className="eval-table-sub">{row.name}</div>
                        </td>
                        <td>
                          <span className={`fm-reliability-badge ${rel.className}`}>
                            {rel.label}
                          </span>
                        </td>
                        <td>
                          {row.sample_counts.test_positive} / {row.sample_counts.total_positive}
                        </td>
                        <td>{Number(m.threshold).toFixed(2)}</td>
                        <td>{Number(m.precision).toFixed(4)}</td>
                        <td>{Number(m.recall).toFixed(4)}</td>
                        <td>{Number(m.f1_score).toFixed(4)}</td>
                        <td className="eval-strong-cell">{row.pr_auc.toFixed(4)}</td>
                        <td>{row.roc_auc !== null ? row.roc_auc.toFixed(4) : "N/A"}</td>
                        <td className="eval-cm-compact">
                          {m.tp} / {m.fp} / {m.fn} / {m.tn}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>

            <div className="analytics-advisory-box">
              <AlertTriangle size={18} className="warning-icon" />
              <div>
                <strong>Important Limitations on TWF &amp; RNF Generalization</strong>
                <p>
                  {failureModeRows
                    .filter((r) => r.reliability !== "strong")
                    .map((r) => `${r.code}: ${r.evidence_note}`)
                    .join(" ")}
                </p>
              </div>
            </div>
          </>
        )}
      </section>
    </div>
  );
}
