
import { useState, useEffect } from "react";
import {
  Activity, LayoutDashboard, Cpu, ShieldAlert, ChartNoAxesCombined,
  Sun, Moon, Menu, Factory,
  Gauge, CircleCheck, AlertTriangle, Zap,
  Database, BrainCircuit, Wrench, Layers, SlidersHorizontal
} from "lucide-react";

import {
  PieChart, Pie, Cell, ResponsiveContainer, Tooltip,
  BarChart, Bar, XAxis, YAxis, CartesianGrid, Legend, LabelList
} from "recharts";

import "./App.css";
import { validatePredictionForm, readApiErrorMessage } from "./validation.js";
import ShapExplanationPanel from "./components/ShapExplanationPanel.jsx";
import FailureModePanel from "./components/FailureModePanel.jsx";
import ModelEvaluationPage from "./pages/ModelEvaluationPage.jsx";
const API_BASE_URL = import.meta.env.VITE_API_URL || "http://127.0.0.1:8000";
const navigation = [
  { name: "Overview", icon: LayoutDashboard },
  { name: "Predictions", icon: Cpu },
  { name: "Risk Assessment", icon: ShieldAlert },
  { name: "Data Analytics", icon: ChartNoAxesCombined },
  { name: "Model Evaluation", icon: SlidersHorizontal },
];

const dataset = [
  { name: "Normal", value: 9661, color: "#10b981" },
  { name: "Failure", value: 339, color: "#f59e0b" },
];

const metrics = [
  { name: "Accuracy", value: "97.35%" },
  { name: "Precision", value: "58.24%" },
  { name: "Recall", value: "77.94%" },
  { name: "F1 Score", value: "66.67%" },
  { name: "ROC-AUC", value: "96.69%" },
  { name: "PR-AUC", value: "75.43%" },
];


function InputWarningsBanner({ warnings, inputStatus }) {
  if (!Array.isArray(warnings) || warnings.length === 0) {
    return null;
  }

  const heading =
    inputStatus === "physically_inconsistent"
      ? "Outside Expected Dataset Relationship (Physically Inconsistent Input):"
      : "Out-of-Distribution Input Notice:";

  return (
    <div className="risk-advisory-panel" role="alert">
      <AlertTriangle size={17} />
      <div>
        <strong>{heading}</strong>
        {warnings.map((warning, idx) => (
          <div key={`${warning.field}-${warning.code}-${idx}`}>
            {warning.message}
          </div>
        ))}
      </div>
    </div>
  );
}

function PredictionPage() {
  const [form, setForm] = useState({
    product_type: "M",
    air_temp: 298.1,
    process_temp: 308.6,
    rotational_speed: 1500,
    torque: 40,
    tool_wear: 100,
  });

  const [result, setResult] = useState(null);
  const [predictedPayload, setPredictedPayload] = useState(null);
  const [explanation, setExplanation] = useState(null);
  const [explainLoading, setExplainLoading] = useState(false);
  const [explainError, setExplainError] = useState("");
  const [failureModes, setFailureModes] = useState(null);
  const [failureModesLoading, setFailureModesLoading] = useState(false);
  const [failureModesError, setFailureModesError] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  const handleChange = (e) => {
    const { name, value } = e.target;

    setForm((previous) => ({
      ...previous,
      [name]: value,
    }));
    // Clear prior prediction, SHAP explanation, and failure-mode results
    // immediately so stale outputs cannot remain visible for edited inputs.
    setResult(null);
    setPredictedPayload(null);
    setExplanation(null);
    setExplainError("");
    setFailureModes(null);
    setFailureModesError("");
  };

  const handlePredict = async (e) => {
    e.preventDefault();
    setError("");
    setResult(null);
    setPredictedPayload(null);
    setExplanation(null);
    setExplainError("");
    setFailureModes(null);
    setFailureModesError("");

    const { payload, error: validationError } = validatePredictionForm(form);
    if (validationError) {
      setError(validationError);
      return;
    }

    setLoading(true);
    try {
      const response = await fetch(`${API_BASE_URL}/predict`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify(payload),
      });

      if (!response.ok) {
        const message = await readApiErrorMessage(
          response,
          "Prediction request failed"
        );
        throw new Error(message);
      }

      const data = await response.json();
      setResult(data);
      setPredictedPayload(payload);
    } catch (err) {
      if (err instanceof TypeError) {
        setError(
          "Unable to connect to the prediction server. Make sure FastAPI is running on port 8000."
        );
      } else {
        setError(
          err instanceof Error && err.message
            ? err.message
            : "Prediction request failed."
        );
      }
    } finally {
      setLoading(false);
    }
  };

  const handleExplain = async () => {
    if (!predictedPayload) {
      return;
    }
    setExplainLoading(true);
    setExplainError("");

    try {
      const response = await fetch(`${API_BASE_URL}/explain`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify(predictedPayload),
      });

      if (!response.ok) {
        const message = await readApiErrorMessage(
          response,
          "SHAP explanation request failed"
        );
        throw new Error(message);
      }

      const data = await response.json();
      setExplanation(data);
    } catch (err) {
      if (err instanceof TypeError) {
        setExplainError(
          "Unable to reach the explanation endpoint. Make sure FastAPI is running on port 8000."
        );
      } else {
        setExplainError(
          err instanceof Error && err.message
            ? err.message
            : "SHAP explanation request failed."
        );
      }
    } finally {
      setExplainLoading(false);
    }
  };

  const handleAnalyzeFailureModes = async () => {
    if (!predictedPayload) {
      return;
    }
    setFailureModesLoading(true);
    setFailureModesError("");

    try {
      const response = await fetch(`${API_BASE_URL}/predict-failure-modes`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify(predictedPayload),
      });

      if (!response.ok) {
        const message = await readApiErrorMessage(
          response,
          "Failure-mode analysis request failed"
        );
        throw new Error(message);
      }

      const data = await response.json();
      setFailureModes(data);
    } catch (err) {
      if (err instanceof TypeError) {
        setFailureModesError(
          "Unable to reach the failure-mode analysis endpoint. Make sure FastAPI is running on port 8000."
        );
      } else {
        setFailureModesError(
          err instanceof Error && err.message
            ? err.message
            : "Failure-mode analysis request failed."
        );
      }
    } finally {
      setFailureModesLoading(false);
    }
  };

  return (
    <section className="panel prediction-panel">
      <div className="panel-heading">
        <div>
          <h3>Machine Failure Prediction</h3>
          <p>Enter machine operating parameters to assess equipment health</p>
        </div>
        <span className="panel-icon"><Cpu size={20} /></span>
      </div>

      <form onSubmit={handlePredict}>
        <div className="prediction-form-grid">

          <label className="prediction-field">
            Product Type
            <select name="product_type" value={form.product_type} onChange={handleChange}>
              <option value="L">Low (L)</option>
              <option value="M">Medium (M)</option>
              <option value="H">High (H)</option>
            </select>
          </label>

          <label className="prediction-field">
            Air Temperature (K)
            <input type="number" step="0.1" name="air_temp"
              value={form.air_temp} onChange={handleChange} required />
          </label>

          <label className="prediction-field">
            Process Temperature (K)
            <input type="number" step="0.1" name="process_temp"
              value={form.process_temp} onChange={handleChange} required />
          </label>

          <label className="prediction-field">
            Rotational Speed (RPM)
            <input type="number" name="rotational_speed"
              value={form.rotational_speed} onChange={handleChange} required />
          </label>

          <label className="prediction-field">
            Torque (Nm)
            <input type="number" step="0.1" name="torque"
              value={form.torque} onChange={handleChange} required />
          </label>

          <label className="prediction-field">
            Tool Wear (minutes)
            <input type="number" name="tool_wear"
              value={form.tool_wear} onChange={handleChange} required />
          </label>

        </div>

        <button className="prediction-button" type="submit" disabled={loading}>
          {loading ? "Analyzing Machine..." : "Run Prediction"}
        </button>
      </form>

      {error && (
        <div className="prediction-error">{error}</div>
      )}

      {result && (
        <div className="prediction-result">

          <div className="result-heading">
            <div>
              <h3>Prediction Result</h3>
              <p>Random Forest model analysis</p>
            </div>
            <span className="panel-icon"><Activity size={19} /></span>
          </div>

          <div className={`result-status ${result.predicted_class === "Failure" || result.input_status === "physically_inconsistent" ? "failure" : "normal"}`}>
            <div className="result-status-icon">
              {result.predicted_class === "Failure" || result.input_status === "physically_inconsistent"
                ? <AlertTriangle size={23} />
                : <CircleCheck size={23} />}
            </div>

            <div>
              <h2>
                {result.predicted_class === "Failure"
                  ? "Potential Machine Failure Detected"
                  : result.input_status === "physically_inconsistent"
                    ? "Normal Model Output — Outside Expected Dataset Relationship"
                    : result.input_status === "out_of_distribution"
                      ? "Machine Operating Normally (Out-of-Distribution Input)"
                      : "Machine Operating Normally"}
              </h2>
              <span>
                {result.predicted_class === "Failure"
                  ? "The model has identified a potential failure condition."
                  : result.input_status === "physically_inconsistent"
                    ? "Raw model prediction is Normal, but inputs violate the expected temperature relationship in the AI4I 2020 dataset."
                    : result.input_status === "out_of_distribution"
                      ? "The model predicts normal operation, though one or more inputs fall outside observed AI4I 2020 ranges."
                      : "The model predicts normal machine operation."}
              </span>
            </div>
          </div>

          <div className="probability-section">

            <div className="probability-item">
              <div className="probability-label">
                <span>Normal Probability</span>
                <strong>{result.normal_probability}%</strong>
              </div>
              <div className="probability-track">
                <div className="probability-fill normal"
                  style={{ width: `${result.normal_probability}%` }} />
              </div>
            </div>

            <div className="probability-item">
              <div className="probability-label">
                <span>Failure Probability</span>
                <strong>{result.failure_probability}%</strong>
              </div>
              <div className="probability-track">
                <div className="probability-fill failure"
                  style={{ width: `${result.failure_probability}%` }} />
              </div>
            </div>

          </div>

          <div className="result-footer">
            <span>Product Type: <strong>{result.product_type}</strong></span>
            <span>Model: <strong>Random Forest</strong></span>
          </div>

          <InputWarningsBanner
            warnings={result.warnings}
            inputStatus={result.input_status}
          />

          <div className="explain-action-bar">
            <button
              type="button"
              className="explain-button"
              onClick={handleExplain}
              disabled={explainLoading || !predictedPayload}
            >
              <BrainCircuit size={16} />
              {explainLoading
                ? "Computing SHAP Explanation..."
                : explanation
                  ? "Refresh SHAP Explanation"
                  : "Explain Prediction (SHAP)"}
            </button>

            <button
              type="button"
              className="explain-button explain-button--secondary"
              onClick={handleAnalyzeFailureModes}
              disabled={failureModesLoading || !predictedPayload}
            >
              <Layers size={16} />
              {failureModesLoading
                ? "Analyzing Failure Modes..."
                : failureModes
                  ? "Refresh Failure Modes"
                  : "Analyze Failure Modes"}
            </button>
          </div>

          {explainError && (
            <div className="prediction-error">{explainError}</div>
          )}

          {explanation && (
            <ShapExplanationPanel explanation={explanation} />
          )}

          {failureModesError && (
            <div className="prediction-error">{failureModesError}</div>
          )}

          {failureModes && (
            <FailureModePanel data={failureModes} />
          )}

        </div>
      )}
    </section>
  );
}

function RiskAssessmentPage() {
  const [form, setForm] = useState({
    product_type: "M",
    air_temp: 298.1,
    process_temp: 308.6,
    rotational_speed: 1500,
    torque: 40,
    tool_wear: 100,
  });

  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  const handleChange = (e) => {
    const { name, value } = e.target;
    setForm((prev) => ({ ...prev, [name]: value }));
  };

  const assessRisk = async (e) => {
    e.preventDefault();
    setError("");
    setResult(null);

    const { payload, error: validationError } = validatePredictionForm(form);
    if (validationError) {
      setError(validationError);
      return;
    }

    setLoading(true);
    try {
      const response = await fetch(`${API_BASE_URL}/predict`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });

      if (!response.ok) {
        const message = await readApiErrorMessage(
          response,
          "Prediction request failed"
        );
        throw new Error(message);
      }

      setResult(await response.json());
    } catch (err) {
      if (err instanceof TypeError) {
        setError("Could not connect to the prediction server. Check that FastAPI is running.");
      } else {
        setError(
          err instanceof Error && err.message
            ? err.message
            : "Prediction request failed."
        );
      }
    } finally {
      setLoading(false);
    }
  };

  return (
    <section className="panel prediction-panel">
      <div className="panel-heading">
        <div>
          <h3>Equipment Risk Assessment</h3>
          <p>Evaluate machine operating conditions using the Random Forest model</p>
        </div>
        <span className="panel-icon"><ShieldAlert size={20} /></span>
      </div>

      <form onSubmit={assessRisk}>
        <div className="prediction-form-grid">
          <label className="prediction-field">
            Product Type
            <select name="product_type" value={form.product_type} onChange={handleChange}>
              <option value="L">Low (L)</option>
              <option value="M">Medium (M)</option>
              <option value="H">High (H)</option>
            </select>
          </label>

          <label className="prediction-field">
            Air Temperature (K)
            <input type="number" step="0.1" name="air_temp" value={form.air_temp} onChange={handleChange} required />
          </label>

          <label className="prediction-field">
            Process Temperature (K)
            <input type="number" step="0.1" name="process_temp" value={form.process_temp} onChange={handleChange} required />
          </label>

          <label className="prediction-field">
            Rotational Speed (RPM)
            <input type="number" name="rotational_speed" value={form.rotational_speed} onChange={handleChange} required />
          </label>

          <label className="prediction-field">
            Torque (Nm)
            <input type="number" step="0.1" name="torque" value={form.torque} onChange={handleChange} required />
          </label>

          <label className="prediction-field">
            Tool Wear (minutes)
            <input type="number" name="tool_wear" value={form.tool_wear} onChange={handleChange} required />
          </label>
        </div>

        <button className="prediction-button" type="submit" disabled={loading}>
          {loading ? "Assessing Risk..." : "Assess Equipment Risk"}
        </button>
      </form>

      {error && <div className="prediction-error">{error}</div>}

      {result && (
        <div className="prediction-result risk-result">
          <div className="result-heading">
            <div>
              <h3>Risk Assessment Result</h3>
              <p>Based on the model's prediction</p>
            </div>
            <span className="panel-icon"><ShieldAlert size={19} /></span>
          </div>

          <div className="risk-console-card">
            <div className="risk-console-header">
              <div className="risk-console-title">
                <span>FAILURE PROBABILITY</span>
                <div className="risk-primary-value">
                  {result.failure_probability}%
                </div>
                <div className={`risk-status-text ${result.predicted_class === "Failure" || result.input_status === "physically_inconsistent" ? "failure" : "normal"}`}>
                  {result.predicted_class === "Failure" ? (
                    <>
                      <AlertTriangle size={17} className="warning-icon" />
                      <span>Potential Failure Detected</span>
                    </>
                  ) : result.input_status === "physically_inconsistent" ? (
                    <>
                      <AlertTriangle size={17} className="warning-icon" />
                      <span>Outside Expected Dataset Relationship (Inconsistent Temperatures)</span>
                    </>
                  ) : result.input_status === "out_of_distribution" ? (
                    <>
                      <AlertTriangle size={17} className="warning-icon" />
                      <span>Normal Model Output (Out-of-Distribution Input)</span>
                    </>
                  ) : (
                    <>
                      <CircleCheck size={17} className="success-icon" />
                      <span>Normal Operating Condition</span>
                    </>
                  )}
                </div>
              </div>

              <div className="risk-secondary-stat">
                <span>NORMAL PROBABILITY</span>
                <div className="risk-secondary-value">
                  {result.normal_probability}%
                </div>
              </div>
            </div>

            <div className="risk-track">
              <div
                className="risk-fill failure"
                style={{ width: `${result.failure_probability}%` }}
              />
            </div>
          </div>

          <div className="result-footer">
            <span>Product Type: <strong>{result.product_type}</strong></span>
            <span>Model: <strong>Random Forest</strong></span>
          </div>

          <div className="risk-advisory-panel">
            <AlertTriangle size={17} />
            <span>This is a model-based estimate, not a guarantee of actual equipment condition.</span>
          </div>

          <InputWarningsBanner
            warnings={result.warnings}
            inputStatus={result.input_status}
          />
        </div>
      )}
    </section>
  );
}


// Pre-computed verified parameter distribution histograms (8 bins each) directly derived from AI4I 2020 dataset
const PARAMETER_DISTRIBUTIONS = {
  "Air Temperature": {
    unit: "K",
    bins: [
      { range: "295.3–296.4 K", count: 198 },
      { range: "296.4–297.6 K", count: 1048 },
      { range: "297.6–298.8 K", count: 1863 },
      { range: "298.8–299.9 K", count: 1602 },
      { range: "299.9–301.1 K", count: 2215 },
      { range: "301.1–302.2 K", count: 1293 },
      { range: "302.2–303.4 K", count: 1146 },
      { range: "303.4–304.5 K", count: 635 },
    ]
  },
  "Process Temperature": {
    unit: "K",
    bins: [
      { range: "305.7–306.7 K", count: 116 },
      { range: "306.7–307.7 K", count: 397 },
      { range: "307.7–308.7 K", count: 1873 },
      { range: "308.7–309.8 K", count: 2025 },
      { range: "309.8–310.8 K", count: 2307 },
      { range: "310.8–311.8 K", count: 2063 },
      { range: "311.8–312.8 K", count: 881 },
      { range: "312.8–313.8 K", count: 338 },
    ]
  },
  "Rotational Speed": {
    unit: "rpm",
    bins: [
      { range: "1,168–1,383 rpm", count: 1415 },
      { range: "1,383–1,598 rpm", count: 5834 },
      { range: "1,598–1,812 rpm", count: 2077 },
      { range: "1,812–2,027 rpm", count: 476 },
      { range: "2,027–2,242 rpm", count: 117 },
      { range: "2,242–2,456 rpm", count: 44 },
      { range: "2,457–2,671 rpm", count: 21 },
      { range: "2,671–2,886 rpm", count: 16 },
    ]
  },
  "Torque": {
    unit: "Nm",
    bins: [
      { range: "3.8–12.9 Nm", count: 28 },
      { range: "12.9–22.0 Nm", count: 344 },
      { range: "22.0–31.1 Nm", count: 1509 },
      { range: "31.1–40.2 Nm", count: 3146 },
      { range: "40.2–49.3 Nm", count: 3227 },
      { range: "49.3–58.4 Nm", count: 1419 },
      { range: "58.4–67.5 Nm", count: 289 },
      { range: "67.5–76.6 Nm", count: 38 },
    ]
  },
  "Tool Wear": {
    unit: "min",
    bins: [
      { range: "0–32 min", count: 1526 },
      { range: "32–63 min", count: 1462 },
      { range: "63–95 min", count: 1410 },
      { range: "95–127 min", count: 1463 },
      { range: "127–158 min", count: 1459 },
      { range: "158–190 min", count: 1409 },
      { range: "190–221 min", count: 1159 },
      { range: "221–253 min", count: 112 },
    ]
  }
};

const tooltipStyle = {
  backgroundColor: "var(--surface)",
  borderColor: "var(--border)",
  borderRadius: "8px",
  color: "var(--text)",
  fontSize: "13px",
  boxShadow: "var(--shadow)",
  padding: "8px 12px",
};

function DataAnalyticsPage() {
  const [data, setData] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [activeParam, setActiveParam] = useState("Air Temperature");

  useEffect(() => {
    const fetchAnalytics = async () => {
      try {
        const response = await fetch(`${API_BASE_URL}/analytics`);

        if (!response.ok) {
          const message = await readApiErrorMessage(
            response,
            "Analytics API request failed"
          );
          throw new Error(message);
        }

        const result = await response.json();
        setData(result);
      } catch (err) {
        if (err instanceof TypeError) {
          setError("Unable to load analytics. Check whether FastAPI is running.");
        } else {
          setError(
            err instanceof Error && err.message
              ? err.message
              : "Unable to load analytics. Check whether FastAPI is running."
          );
        }
      } finally {
        setLoading(false);
      }
    };

    fetchAnalytics();
  }, []);

  if (loading) {
    return (
      <section className="panel analytics-loading-panel">
        <Activity size={22} className="spin-indicator" style={{ color: "var(--blue)" }} />
        <p>Loading dataset analytics...</p>
      </section>
    );
  }

  if (error) {
    return (
      <section className="panel prediction-error">
        <AlertTriangle size={20} />
        <span>{error}</span>
      </section>
    );
  }

  // Failure rate by product type
  const orderMap = { H: 1, M: 2, L: 3 };
  const sortedProductData = [...(data?.product_analysis || [])].sort(
    (a, b) => (orderMap[a.type] || 99) - (orderMap[b.type] || 99)
  );

  const productRates = sortedProductData.map((item) => ({
    type: `Type ${item.type}`,
    code: item.type,
    rate: item.failure_rate,
    total: item.total,
    failures: item.failures,
    quality: item.type === "H" ? "High Quality Variant" : item.type === "M" ? "Medium Quality Variant" : "Low Quality Variant"
  }));

  // Normal vs Failure by Product Type (Grouped Bar Chart)
  const productGroupedData = sortedProductData.map((item) => ({
    type: `Type ${item.type}`,
    normal: item.total - item.failures,
    failures: item.failures,
    total: item.total,
    failure_rate: item.failure_rate
  }));

  // Failure Mode Distribution
  const failureModeMeta = [
    { key: "Heat Dissipation Failure", code: "HDF", shortName: "Heat Dissipation" },
    { key: "Overstrain Failure", code: "OSF", shortName: "Overstrain" },
    { key: "Power Failure", code: "PWF", shortName: "Power Failure" },
    { key: "Tool Wear Failure", code: "TWF", shortName: "Tool Wear" },
    { key: "Random Failure", code: "RNF", shortName: "Random Failure" },
  ];

  const failureModeData = failureModeMeta.map((mode) => ({
    name: mode.key,
    code: mode.code,
    displayName: `${mode.code} (${mode.shortName})`,
    shortName: mode.shortName,
    count: data?.failure_modes?.[mode.key] ?? 0
  })).sort((a, b) => b.count - a.count);

  // Active parameter histogram data & statistics
  const currentParamStats = data?.operating_parameters?.[activeParam] || { average: 0, minimum: 0, maximum: 0 };
  const currentUnit = PARAMETER_DISTRIBUTIONS[activeParam]?.unit || "";
  const currentBins = data?.parameter_distributions?.[activeParam] || PARAMETER_DISTRIBUTIONS[activeParam]?.bins || [];
  const maxBinCount = Math.max(...currentBins.map(b => b.count), 1);
  const peakBin = currentBins.find(b => b.count === maxBinCount);

  return (
    <div className="analytics-page">

      <section className="kpi-grid">
        <div className="kpi-card kpi-card--cyan">
          <div className="kpi-top">
            <span>TOTAL RECORDS</span>
            <Database size={18} />
          </div>
          <h2>{data.total_records.toLocaleString("en-IN")}</h2>
          <div className="kpi-bottom">Dataset observations</div>
        </div>

        <div className="kpi-card kpi-card--green">
          <div className="kpi-top">
            <span>NORMAL RECORDS</span>
            <CircleCheck size={18} className="success-icon" />
          </div>
          <h2>{data.normal_records.toLocaleString("en-IN")}</h2>
          <div className="kpi-bottom">Normal machine observations</div>
        </div>

        <div className="kpi-card kpi-card--amber">
          <div className="kpi-top">
            <span>FAILURE RECORDS</span>
            <AlertTriangle size={18} className="warning-icon" />
          </div>
          <h2>{data.failure_records.toLocaleString("en-IN")}</h2>
          <div className="kpi-bottom">Detected failure observations</div>
        </div>

        <div className="kpi-card kpi-card--amber">
          <div className="kpi-top">
            <span>FAILURE RATE</span>
            <Activity size={18} />
          </div>
          <h2>{data.failure_percentage}%</h2>
          <div className="kpi-bottom">Percentage of total records</div>
        </div>
      </section>

      {/* 2-Column Grid: Product Type Failure Rate & Grouped Volume */}
      <div className="analytics-grid-2col">

        {/* Visualization 1: Failure Rate by Product Type (Horizontal Bar Chart) */}
        <section className="panel analytics-panel">
          <div className="panel-heading">
            <div>
              <h3>Failure Rate by Product Type</h3>
              <p>Proportion of machine failures across product quality categories</p>
            </div>
            <span className="panel-icon"><Factory size={19} /></span>
          </div>

          <div className="chart-responsive-box" style={{ height: 180, marginTop: 12 }}>
            <ResponsiveContainer width="100%" height="100%">
              <BarChart
                layout="vertical"
                data={productRates}
                margin={{ top: 10, right: 52, left: 5, bottom: 0 }}
              >
                <CartesianGrid strokeDasharray="3 3" stroke="var(--border)" horizontal={false} />
                <XAxis
                  type="number"
                  domain={[0, 4.5]}
                  tickFormatter={(v) => `${v}%`}
                  stroke="var(--muted)"
                  tick={{ fill: "var(--muted)", fontSize: 12 }}
                />
                <YAxis
                  type="category"
                  dataKey="type"
                  stroke="var(--muted)"
                  tick={{ fill: "var(--text)", fontSize: 13, fontWeight: 600 }}
                  width={65}
                />
                <Tooltip
                  formatter={(val) => [`${val}%`, "Failure Rate"]}
                  contentStyle={tooltipStyle}
                  itemStyle={{ color: "var(--text)" }}
                  labelStyle={{ color: "var(--text)", fontWeight: 600 }}
                />
                <Bar dataKey="rate" radius={[0, 4, 4, 0]} maxBarSize={24}>
                  {productRates.map((entry) => (
                    <Cell
                      key={entry.code}
                      fill={entry.code === "L" ? "var(--amber)" : "var(--blue)"}
                    />
                  ))}
                  <LabelList
                    dataKey="rate"
                    position="right"
                    formatter={(v) => `${v}%`}
                    fill="var(--text)"
                    fontSize={13}
                    fontWeight={700}
                  />
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>

          <div className="analytics-product-specs">
            {productRates.map((item) => (
              <div className="product-spec-row" key={item.code}>
                <div className="product-spec-title">
                  <span className={`product-badge product-badge--${item.code.toLowerCase()}`}>{item.code}</span>
                  <div>
                    <strong>{item.type}</strong>
                    <span>{item.quality}</span>
                  </div>
                </div>
                <div className="product-spec-metric">
                  <strong className={item.code === "L" ? "text-amber" : ""}>{item.rate}%</strong>
                  <span>{item.failures} failures / {item.total.toLocaleString("en-IN")} records</span>
                </div>
              </div>
            ))}
          </div>
        </section>

        {/* Visualization 3: Normal vs Failure by Product Type (Grouped Bar Chart) */}
        <section className="panel analytics-panel">
          <div className="panel-heading">
            <div>
              <h3>Normal vs Failure by Product Type</h3>
              <p>Operational volume and failure count across product variants</p>
            </div>
            <span className="panel-icon"><Layers size={19} /></span>
          </div>

          <div className="chart-responsive-box" style={{ height: 210, marginTop: 12 }}>
            <ResponsiveContainer width="100%" height="100%">
              <BarChart
                data={productGroupedData}
                margin={{ top: 15, right: 15, left: -5, bottom: 5 }}
              >
                <CartesianGrid strokeDasharray="3 3" stroke="var(--border)" vertical={false} />
                <XAxis
                  dataKey="type"
                  stroke="var(--muted)"
                  tick={{ fill: "var(--text)", fontSize: 13, fontWeight: 600 }}
                />
                <YAxis
                  stroke="var(--muted)"
                  tick={{ fill: "var(--muted)", fontSize: 12 }}
                  tickFormatter={(v) => v >= 1000 ? `${(v/1000).toFixed(0)}k` : v}
                />
                <Tooltip
                  formatter={(val, name) => [
                    val.toLocaleString("en-IN"),
                    name === "normal" ? "Normal Operations" : "Failure Events"
                  ]}
                  contentStyle={tooltipStyle}
                  itemStyle={{ color: "var(--text)" }}
                  labelStyle={{ color: "var(--text)", fontWeight: 600 }}
                />
                <Legend
                  wrapperStyle={{ fontSize: 13, paddingTop: 6 }}
                  formatter={(val) => (
                    <span style={{ color: "var(--text)", fontWeight: 500 }}>
                      {val === "normal" ? "Normal Records" : "Failure Records"}
                    </span>
                  )}
                />
                <Bar dataKey="normal" name="normal" fill="var(--green)" radius={[4, 4, 0, 0]} maxBarSize={32} />
                <Bar dataKey="failures" name="failures" fill="var(--amber)" radius={[4, 4, 0, 0]} maxBarSize={32} />
              </BarChart>
            </ResponsiveContainer>
          </div>

          <div className="product-volume-callout">
            <div className="volume-callout-item">
              <span>High Quality (Type H)</span>
              <strong>982 normal · 21 failures</strong>
            </div>
            <div className="volume-callout-item">
              <span>Medium Quality (Type M)</span>
              <strong>2,914 normal · 83 failures</strong>
            </div>
            <div className="volume-callout-item">
              <span>Low Quality (Type L)</span>
              <strong>5,765 normal · 235 failures</strong>
            </div>
          </div>
        </section>

      </div>

      {/* Visualization 2: Failure Mode Distribution */}
      <section className="panel analytics-panel">
        <div className="panel-heading">
          <div>
            <h3>Failure Mode Distribution</h3>
            <p>Recorded occurrences of 5 distinct failure mechanisms across all failure events</p>
          </div>
          <span className="panel-icon"><AlertTriangle size={19} /></span>
        </div>

        <div className="failure-mode-highlight-banner">
          <div className="highlight-pill">MOST FREQUENT FAILURE MODE</div>
          <div className="highlight-body">
            <strong>Heat Dissipation Failure (HDF) · 115 Recorded Occurrences</strong>
            <p>Represents 30.8% of all recorded failure events (115 of 373). Primarily triggered when tool process-to-air temperature differential falls below thermal equilibrium thresholds under high spindle load.</p>
          </div>
        </div>

        <div className="chart-responsive-box" style={{ height: 260, marginTop: 18 }}>
          <ResponsiveContainer width="100%" height="100%">
            <BarChart
              data={failureModeData}
              margin={{ top: 22, right: 15, left: -5, bottom: 10 }}
            >
              <CartesianGrid strokeDasharray="3 3" stroke="var(--border)" vertical={false} />
              <XAxis
                dataKey="displayName"
                stroke="var(--muted)"
                tick={{ fill: "var(--text)", fontSize: 12, fontWeight: 600 }}
              />
              <YAxis
                stroke="var(--muted)"
                tick={{ fill: "var(--muted)", fontSize: 12 }}
                domain={[0, 130]}
              />
              <Tooltip
                formatter={(val) => [val, "Occurrences"]}
                contentStyle={tooltipStyle}
                itemStyle={{ color: "var(--text)" }}
                labelStyle={{ color: "var(--text)", fontWeight: 600 }}
              />
              <Bar dataKey="count" radius={[4, 4, 0, 0]} maxBarSize={48}>
                {failureModeData.map((entry) => (
                  <Cell
                    key={entry.code}
                    fill={entry.code === "HDF" ? "var(--amber)" : "var(--blue)"}
                  />
                ))}
                <LabelList
                  dataKey="count"
                  position="top"
                  fill="var(--text)"
                  fontSize={13}
                  fontWeight={700}
                />
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        </div>

        <div className="failure-modes-legend-grid">
          {failureModeData.map((mode) => (
            <div className={`failure-mode-card ${mode.code === 'HDF' ? 'failure-mode-card--peak' : ''}`} key={mode.code}>
              <div className="failure-mode-card-header">
                <span className="failure-mode-code">{mode.code}</span>
                <strong className="failure-mode-count">{mode.count}</strong>
              </div>
              <div className="failure-mode-card-name">{mode.name}</div>
              <div className="failure-mode-card-share">
                {((mode.count / 373) * 100).toFixed(1)}% of failure events
              </div>
            </div>
          ))}
        </div>

        <div className="analytics-advisory-box">
          <AlertTriangle size={18} className="warning-icon" />
          <div>
            <strong>Non-Exclusive Failure Modes (373 Events across 339 Failed Records)</strong>
            <p>Failure modes in the AI4I 2020 dataset can co-occur on the same observation. Individual mode counts reflect total detected instances and do not sum to the 339 unique failed records.</p>
          </div>
        </div>
      </section>

      {/* Visualization 4: Operating Parameter Distributions */}
      <section className="panel analytics-panel">
        <div className="panel-heading">
          <div>
            <h3>Operating Parameter Distributions</h3>
            <p>Empirical frequency histograms and specification ranges across 10,000 observations</p>
          </div>
          <span className="panel-icon"><Gauge size={19} /></span>
        </div>

        <div className="parameter-tabs">
          {Object.keys(PARAMETER_DISTRIBUTIONS).map((paramName) => (
            <button
              key={paramName}
              type="button"
              className={`param-tab ${activeParam === paramName ? 'param-tab--active' : ''}`}
              onClick={() => setActiveParam(paramName)}
            >
              <span>{paramName}</span>
              <span className="param-tab-unit">[{PARAMETER_DISTRIBUTIONS[paramName].unit}]</span>
            </button>
          ))}
        </div>

        <div className="histogram-chart-wrapper">
          <div className="histogram-meta-header">
            <div>
              <span className="histogram-title">{activeParam} Distribution</span>
              <span className="histogram-subtitle">8-bin empirical frequency histogram ({currentUnit})</span>
            </div>
            {peakBin && (
              <div className="histogram-peak-badge">
                <span>PEAK CONCENTRATION:</span>
                <strong>{peakBin.range} ({peakBin.count.toLocaleString("en-IN")} records · {((peakBin.count / 10000) * 100).toFixed(1)}%)</strong>
              </div>
            )}
          </div>

          <div className="chart-responsive-box" style={{ height: 260, marginTop: 14 }}>
            <ResponsiveContainer width="100%" height="100%">
              <BarChart
                data={currentBins}
                margin={{ top: 20, right: 15, left: -5, bottom: 25 }}
              >
                <CartesianGrid strokeDasharray="3 3" stroke="var(--border)" vertical={false} />
                <XAxis
                  dataKey="range"
                  stroke="var(--muted)"
                  tick={{ fill: "var(--muted)", fontSize: 11 }}
                  angle={-15}
                  textAnchor="end"
                  height={42}
                />
                <YAxis
                  stroke="var(--muted)"
                  tick={{ fill: "var(--muted)", fontSize: 12 }}
                />
                <Tooltip
                  formatter={(val) => [val.toLocaleString("en-IN"), "Observations"]}
                  contentStyle={tooltipStyle}
                  itemStyle={{ color: "var(--text)" }}
                  labelStyle={{ color: "var(--text)", fontWeight: 600 }}
                />
                <Bar dataKey="count" radius={[4, 4, 0, 0]} maxBarSize={48}>
                  {currentBins.map((entry, idx) => (
                    <Cell
                      key={idx}
                      fill={entry.count === maxBinCount ? "var(--amber)" : "var(--blue)"}
                    />
                  ))}
                  <LabelList
                    dataKey="count"
                    position="top"
                    fill="var(--text)"
                    fontSize={11}
                    fontWeight={600}
                    formatter={(v) => v.toLocaleString("en-IN")}
                  />
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>

          <div className="param-spec-strip">
            <div className="spec-strip-card">
              <span className="spec-label">MINIMUM</span>
              <span className="spec-val">{currentParamStats.minimum} {currentUnit}</span>
            </div>
            <div className="spec-strip-card">
              <span className="spec-label">DATASET AVERAGE</span>
              <span className="spec-val highlight">{currentParamStats.average} {currentUnit}</span>
            </div>
            <div className="spec-strip-card">
              <span className="spec-label">MAXIMUM</span>
              <span className="spec-val">{currentParamStats.maximum} {currentUnit}</span>
            </div>
            <div className="spec-strip-card">
              <span className="spec-label">OBSERVATION SPAN</span>
              <span className="spec-val">
                {(currentParamStats.maximum - currentParamStats.minimum).toFixed(1)} {currentUnit}
              </span>
            </div>
          </div>
        </div>

        <div className="analytics-table-section">
          <h4 className="analytics-table-heading">Complete Fleet Parameter Matrix</h4>
          <div className="analytics-table">
            <div className="analytics-table-row parameter-header">
              <span>Operating Parameter</span>
              <span>Average</span>
              <span>Minimum</span>
              <span>Maximum</span>
              <span>Unit</span>
            </div>

            {Object.entries(data.operating_parameters).map(([name, values]) => (
              <div
                className={`analytics-table-row parameter-row ${name === activeParam ? 'parameter-row--selected' : ''}`}
                key={name}
                onClick={() => setActiveParam(name)}
                title="Click to view distribution histogram"
              >
                <strong>{name}</strong>
                <span>{values.average}</span>
                <span>{values.minimum}</span>
                <span>{values.maximum}</span>
                <span className="param-unit-tag">{PARAMETER_DISTRIBUTIONS[name]?.unit || "—"}</span>
              </div>
            ))}
          </div>
        </div>
      </section>

      <div className="analytics-source">
        <Database size={15} />
        <span>Data source: AI4I 2020 Predictive Maintenance Dataset · 10,000 observations · 14 features</span>
      </div>

    </div>
  );
}


function App() {
  const [dark, setDark] = useState(true);
  const [activePage, setActivePage] = useState("Overview");
  const [sidebarOpen, setSidebarOpen] = useState(false);

  return (
    <div className={`app-shell ${dark ? "dark" : "light"}`}>
      <aside className={`sidebar ${sidebarOpen ? "sidebar-open" : ""}`}>
        <div className="brand">
          <div className="brand-icon"><Factory size={23} /></div>
          <div>
            <h2>MAINTAIN<span>IQ</span></h2>
            <p>INTELLIGENT OPERATIONS</p>
          </div>
        </div>

        <div className="sidebar-label">WORKSPACE</div>

        <nav className="nav-list">
          {navigation.map(({ name, icon: Icon }) => (
            <button
              key={name}
              className={`nav-item ${activePage === name ? "active" : ""}`}
              onClick={() => {
                setActivePage(name);
                setSidebarOpen(false);
              }}
            >
              <Icon size={18} />
              <span>{name}</span>
              {activePage === name && <span className="active-dot" />}
            </button>
          ))}
        </nav>

        <div className="sidebar-bottom">
          <div className="system-card">
            <div className="system-heading">
              <span className="status-dot" />
              SYSTEM STATUS
            </div>
            <p>Frontend operational</p>
            <span className="system-note">ML backend connected</span>
          </div>

          <div className="sidebar-footer">
            <div className="footer-avatar"><Wrench size={15} /></div>
            <div>
              <strong>Predictive Maintenance</strong>
              <span>Project workspace</span>
            </div>
          </div>
        </div>
      </aside>

      <main className="main-area">
        <header className="topbar">
          <div className="topbar-left">
            <button
              className="icon-button mobile-menu"
              onClick={() => setSidebarOpen(!sidebarOpen)}
              aria-label="Toggle sidebar"
            >
              <Menu size={20} />
            </button>
            <div className="breadcrumb">
              Workspace <span>/</span> <strong>{activePage}</strong>
            </div>
          </div>

          <div className="topbar-right">
            <div className="environment-tag">
              <span className="status-dot" />
              DEVELOPMENT
            </div>
            <button
              className="icon-button theme-button"
              onClick={() => setDark(!dark)}
              aria-label="Toggle theme"
              title="Toggle dark/light mode"
            >
              {dark ? <Sun size={19} /> : <Moon size={19} />}
            </button>
            <div className="top-avatar"><Wrench size={15} /></div>
          </div>
        </header>

        <div className="page-content">
          <div className="page-heading">
            <div>
              <div className="eyebrow">INDUSTRIAL INTELLIGENCE / 2026</div>
              <h1>{activePage}</h1>
              <p>
                {activePage === "Overview"
                  ? "Monitor equipment health, machine failure patterns and model performance."
                  : `Explore ${activePage.toLowerCase()} for your predictive maintenance system.`}
              </p>
            </div>
            <div className="date-label">
              <Activity size={15} />
              AI4I 2020 DATASET
            </div>
          </div>

          {activePage === "Overview" ? (
            <>
              <section className="kpi-grid">
                <div className="kpi-card kpi-card--cyan">
                  <div className="kpi-top">
                    <span>TOTAL RECORDS</span>
                    <Database size={18} />
                  </div>
                  <h2>10,000</h2>
                  <div className="kpi-bottom">Dataset observations</div>
                </div>

                <div className="kpi-card kpi-card--amber">
                  <div className="kpi-top">
                    <span>FAILURE RECORDS</span>
                    <AlertTriangle size={18} className="warning-icon" />
                  </div>
                  <h2>339</h2>
                  <div className="kpi-bottom">3.39% of total records</div>
                </div>

                <div className="kpi-card kpi-card--green">
                  <div className="kpi-top">
                    <span>NORMAL RECORDS</span>
                    <CircleCheck size={18} className="success-icon" />
                  </div>
                  <h2>9,661</h2>
                  <div className="kpi-bottom">96.61% of total records</div>
                </div>

                <div className="kpi-card kpi-card--muted">
                  <div className="kpi-top">
                    <span>MODEL TYPE</span>
                    <BrainCircuit size={18} />
                  </div>
                  <h2 className="model-name">Random Forest</h2>
                  <div className="kpi-bottom">Class-weighted classifier</div>
                </div>
              </section>

              <section className="dashboard-grid">
                <div className="panel distribution-panel">
                  <div className="panel-heading">
                    <div>
                      <h3>Dataset Distribution</h3>
                      <p>Machine failure vs normal observations</p>
                    </div>
                    <span className="panel-icon"><Database size={18} /></span>
                  </div>

                  <div className="chart-container">
                    <ResponsiveContainer width="100%" height="100%">
                      <PieChart>
                        <Pie
                          data={dataset}
                          cx="50%"
                          cy="50%"
                          innerRadius={72}
                          outerRadius={105}
                          paddingAngle={3}
                          dataKey="value"
                          stroke="none"
                        >
                          {dataset.map((item) => (
                            <Cell key={item.name} fill={item.color} />
                          ))}
                        </Pie>
                        <Tooltip
                          contentStyle={{
                            background: dark ? "#1f2124" : "#FFFFFF",
                            border: "1px solid var(--border)",
                            borderRadius: "10px",
                            color: "var(--text)"
                          }}
                        />
                      </PieChart>
                    </ResponsiveContainer>
                    <div className="chart-center">
                      <strong>10,000</strong>
                      <span>RECORDS</span>
                    </div>
                  </div>

                  <div className="chart-legend">
                    {dataset.map((item) => (
                      <div key={item.name}>
                        <span style={{ background: item.color }} />
                        {item.name}
                        <strong>{item.value.toLocaleString("en-IN")}</strong>
                      </div>
                    ))}
                  </div>
                </div>

                <div className="panel performance-panel">
                  <div className="panel-heading">
                    <div>
                      <h3>Model Performance</h3>
                      <p>Random Forest · Held-out test set</p>
                    </div>
                    <span className="panel-icon"><Gauge size={18} /></span>
                  </div>

                  <div className="performance-highlight">
                    <div>
                      <span>OVERALL ACCURACY</span>
                      <h2>97.35%</h2>
                    </div>
                    <div className="accuracy-icon"><Activity size={23} /></div>
                  </div>

                  <div className="metric-grid">
                    {metrics.slice(1).map((metric) => (
                      <div className="metric-item" key={metric.name}>
                        <span>{metric.name}</span>
                        <strong>{metric.value}</strong>
                      </div>
                    ))}
                  </div>
                  <div className="performance-note">
                    <AlertTriangle size={15} />
                    Precision and recall matter because failure cases are rare.
                  </div>
                </div>
              </section>
              
              <section className="panel confusion-panel">
                <div className="panel-heading">
                  <div>
                    <h3>Confusion Matrix</h3>
                    <p>Random Forest · Held-out test set (2,000 records)</p>
                  </div>
                  <span className="panel-icon">
                    <BrainCircuit size={19} />
                  </span>
                </div>

                <div className="confusion-matrix">
                  <div className="matrix-corner"></div>
                  <div className="matrix-axis">Predicted: Normal</div>
                  <div className="matrix-axis">Predicted: Failure</div>

                  <div className="matrix-row-label">Actual: Normal</div>
                  <div className="matrix-cell true-value">
                    <strong>1,894</strong>
                    <span>True Negative</span>
                  </div>
                  <div className="matrix-cell false-value">
                    <strong>38</strong>
                    <span>False Positive</span>
                  </div>

                  <div className="matrix-row-label">Actual: Failure</div>
                  <div className="matrix-cell false-value">
                    <strong>15</strong>
                    <span>False Negative</span>
                  </div>
                  <div className="matrix-cell true-value">
                    <strong>53</strong>
                    <span>True Positive</span>
                  </div>
                </div>

                <div className="performance-note">
                  <AlertTriangle size={15} />
                  The model missed 15 actual failures and generated 38 false alarms.
                </div>
              </section>

              <section className="panel information-panel">
                <div className="panel-heading">
                  <div>
                    <h3>System Information</h3>
                    <p>Project configuration and data source</p>
                  </div>
                  <Zap size={19} />
                </div>

                <div className="info-grid">
                  <div><span>Dataset</span><strong>AI4I 2020 Predictive Maintenance</strong></div>
                  <div><span>Algorithm</span><strong>Random Forest Classifier</strong></div>
                  <div><span>Training records</span><strong>8,000</strong></div>
                  <div><span>Test records</span><strong>2,000</strong></div>
                  <div><span>Failure rate</span><strong>3.39%</strong></div>
                  <div><span>Application status</span><strong className="success-text">Backend Connected</strong></div>
                </div>
              </section>
            </>
          ) : activePage === "Predictions" ? (
              <PredictionPage />
          ) : activePage === "Risk Assessment" ? (
              <RiskAssessmentPage />
          ) : activePage === "Data Analytics" ? (
            <DataAnalyticsPage />
          ) : activePage === "Model Evaluation" ? (
            <ModelEvaluationPage apiBaseUrl={API_BASE_URL} />
          ) : (
            <section className="panel coming-soon">
              <div className="coming-icon"><Cpu size={30} /></div>
              <h2>{activePage}</h2>
              <p>
                This section is part of the dashboard shell.
                We'll connect it to your actual Random Forest model and dataset
                in the upcoming development stages.
              </p>
              <span className="coming-status">FRONTEND MODULE READY FOR DEVELOPMENT</span>
            </section>
          )}

          <footer className="page-footer">
            <span>MAINTAINIQ · PREDICTIVE MAINTENANCE SYSTEM</span>
            <span>DEVELOPMENT BUILD · 2026</span>
          </footer>
        </div>
      </main>
    </div>
  );
}

export default App;
