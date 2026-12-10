
import { useState, useEffect, useCallback } from "react";
import {
  Activity, LayoutDashboard, Cpu, ChartNoAxesCombined,
  Sun, Moon, Menu, Factory,
  Gauge, CircleCheck, AlertTriangle,
  Database, BrainCircuit, Wrench, Layers, FlaskConical, Info, Power, History, FileDown
} from "lucide-react";

import {
  PieChart, Pie, Cell, ResponsiveContainer, Tooltip,
} from "recharts";

import "./App.css";
import {
  validatePredictionForm,
  buildInitialDynamicForm,
  validateDynamicPredictionForm,
  formatNumericHint,
  formatMetricPercentage,
  readApiErrorMessage,
} from "./validation.js";
import ShapExplanationPanel from "./components/ShapExplanationPanel.jsx";
import FailureModePanel from "./components/FailureModePanel.jsx";
import InputWarningsBanner from "./components/InputWarningsBanner.jsx";
import CustomLabPage from "./pages/CustomLabPage.jsx";
import HistoryPage from "./pages/HistoryPage.jsx";
import DataAnalyticsPage from "./pages/DataAnalyticsPage.jsx";
import { downloadPredictionReport } from "./reportDownload.js";
const API_BASE_URL = import.meta.env.VITE_API_URL || "http://127.0.0.1:8000";
const navigation = [
  { name: "Overview", icon: LayoutDashboard },
  { name: "Predictions", icon: Cpu },
  { name: "Prediction History", icon: History },
  { name: "Custom Dataset Lab", icon: FlaskConical },
  { name: "Data Analytics", icon: ChartNoAxesCombined },
];

const DEFAULT_AI4I_FORM = {
  product_type: "M",
  air_temp: 298.1,
  process_temp: 308.6,
  rotational_speed: 1500,
  torque: 40,
  tool_wear: 100,
};


function DonutTooltip({ active, payload, totalRecords }) {
  if (!active || !Array.isArray(payload) || payload.length === 0) {
    return null;
  }

  const item = payload[0];
  const value = Number(item?.value ?? 0);
  const pct = totalRecords > 0 ? ((value / totalRecords) * 100).toFixed(2) : "0.00";

  return (
    <div className="donut-tooltip">
      <div className="donut-tooltip-label">
        <span
          className="donut-tooltip-dot"
          style={{ background: item?.payload?.color || "var(--blue)" }}
        />
        <strong>{item?.name}</strong>
      </div>
      <div className="donut-tooltip-value">
        {value.toLocaleString("en-IN")} records ({pct}%)
      </div>
    </div>
  );
}

function PredictionPage({ activeContext }) {
  const isBaseline = !activeContext || activeContext.is_baseline;

  const [form, setForm] = useState(() =>
    !activeContext || activeContext.is_baseline
      ? { ...DEFAULT_AI4I_FORM }
      : buildInitialDynamicForm(activeContext.feature_schema)
  );
  const [result, setResult] = useState(null);
  const [predictionId, setPredictionId] = useState(null);
  const [predictedPayload, setPredictedPayload] = useState(null);
  const [explanation, setExplanation] = useState(null);
  const [explainLoading, setExplainLoading] = useState(false);
  const [explainError, setExplainError] = useState("");
  const [explainAttachWarning, setExplainAttachWarning] = useState("");
  const [failureModes, setFailureModes] = useState(null);
  const [failureModesLoading, setFailureModesLoading] = useState(false);
  const [failureModesError, setFailureModesError] = useState("");
  const [failureModesAttachWarning, setFailureModesAttachWarning] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [pdfLoading, setPdfLoading] = useState(false);
  const [pdfError, setPdfError] = useState("");

  const handleChange = (e) => {
    const { name, value } = e.target;

    setForm((previous) => ({
      ...previous,
      [name]: value,
    }));
    // Clear prior prediction, SHAP explanation, and failure-mode results
    // immediately so stale outputs cannot remain visible for edited inputs.
    setResult(null);
    setPredictionId(null);
    setPredictedPayload(null);
    setExplanation(null);
    setExplainError("");
    setExplainAttachWarning("");
    setFailureModes(null);
    setFailureModesError("");
    setFailureModesAttachWarning("");
    setPdfError("");
  };

  const handlePredict = async (e) => {
    e.preventDefault();
    setError("");
    setResult(null);
    setPredictionId(null);
    setPredictedPayload(null);
    setExplanation(null);
    setExplainError("");
    setExplainAttachWarning("");
    setFailureModes(null);
    setFailureModesError("");
    setFailureModesAttachWarning("");
    setPdfError("");

    const validation = isBaseline
      ? validatePredictionForm(form)
      : validateDynamicPredictionForm(form, activeContext?.feature_schema);

    if (validation.error) {
      setError(validation.error);
      return;
    }

    setLoading(true);
    try {
      const response = await fetch(`${API_BASE_URL}/predict`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify(validation.payload),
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
      setPredictionId(data.prediction_id || null);
      setPredictedPayload(validation.payload);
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
    if (!predictedPayload || !activeContext?.shap_supported) {
      return;
    }
    setExplainLoading(true);
    setExplainError("");
    setExplainAttachWarning("");

    try {
      const explainUrl = predictionId
        ? `${API_BASE_URL}/explain?prediction_id=${encodeURIComponent(predictionId)}`
        : `${API_BASE_URL}/explain`;
      const response = await fetch(explainUrl, {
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
      if (predictionId && data.history_attached === false && data.history_error) {
        setExplainAttachWarning(data.history_error);
      }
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
    if (!predictedPayload || !activeContext?.failure_modes_supported) {
      return;
    }
    setFailureModesLoading(true);
    setFailureModesError("");
    setFailureModesAttachWarning("");

    try {
      const fmUrl = predictionId
        ? `${API_BASE_URL}/predict-failure-modes?prediction_id=${encodeURIComponent(predictionId)}`
        : `${API_BASE_URL}/predict-failure-modes`;
      const response = await fetch(fmUrl, {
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
      if (predictionId && data.history_attached === false && data.history_error) {
        setFailureModesAttachWarning(data.history_error);
      }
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

  const handleDownloadPdf = async () => {
    if (!result?.history_saved || !predictionId || pdfLoading) {
      return;
    }
    setPdfLoading(true);
    setPdfError("");
    try {
      await downloadPredictionReport(API_BASE_URL, predictionId);
    } catch (err) {
      if (err instanceof TypeError) {
        setPdfError(
          "Unable to reach the report endpoint. Make sure FastAPI is running on port 8000."
        );
      } else {
        setPdfError(
          err instanceof Error && err.message
            ? err.message
            : "PDF report download failed."
        );
      }
    } finally {
      setPdfLoading(false);
    }
  };

  const posLabelDisplay = result?.positive_label || activeContext?.positive_label || "Failure";
  const negLabelDisplay = result?.negative_label || activeContext?.negative_label || "Normal";
  const isPositivePrediction = result?.predicted_class === "Failure";
  const shapAllowed = Boolean(activeContext?.shap_supported);
  const failureModesAllowed = Boolean(activeContext?.failure_modes_supported);

  return (
    <section className="panel prediction-panel">
      <div className="panel-heading">
        <div>
          <h3>{isBaseline ? "Machine Failure Prediction" : "Custom Model Prediction"}</h3>
          <p>
            {activeContext
              ? `Active model: ${activeContext.model_name} (${activeContext.model_version}) on ${activeContext.dataset_name} (v${activeContext.dataset_version}) · Target: ${activeContext.target_column}`
              : "Enter machine operating parameters to assess equipment health"}
          </p>
        </div>
        <span className="panel-icon"><Cpu size={20} /></span>
      </div>

      <form onSubmit={handlePredict}>
        {isBaseline ? (
          <div className="prediction-form-grid">
            <label className="prediction-field">
              Product Type
              <select name="product_type" value={form.product_type ?? "M"} onChange={handleChange}>
                <option value="L">Low (L)</option>
                <option value="M">Medium (M)</option>
                <option value="H">High (H)</option>
              </select>
            </label>

            <label className="prediction-field">
              Air Temperature (K)
              <input type="number" step="0.1" name="air_temp"
                value={form.air_temp ?? ""} onChange={handleChange} required />
            </label>

            <label className="prediction-field">
              Process Temperature (K)
              <input type="number" step="0.1" name="process_temp"
                value={form.process_temp ?? ""} onChange={handleChange} required />
            </label>

            <label className="prediction-field">
              Rotational Speed (RPM)
              <input type="number" name="rotational_speed"
                value={form.rotational_speed ?? ""} onChange={handleChange} required />
            </label>

            <label className="prediction-field">
              Torque (Nm)
              <input type="number" step="0.1" name="torque"
                value={form.torque ?? ""} onChange={handleChange} required />
            </label>

            <label className="prediction-field">
              Tool Wear (minutes)
              <input type="number" name="tool_wear"
                value={form.tool_wear ?? ""} onChange={handleChange} required />
            </label>
          </div>
        ) : (
          <div className="prediction-form-grid">
            {(activeContext?.feature_schema || []).map((entry) => {
              const name = entry.name;
              if (entry.kind === "categorical") {
                const categories = Array.isArray(entry.categories) ? entry.categories : [];
                return (
                  <label className="prediction-field" key={name}>
                    {name}
                    <select name={name} value={form[name] ?? ""} onChange={handleChange}>
                      {categories.map((cat) => (
                        <option key={cat} value={cat}>{cat}</option>
                      ))}
                    </select>
                    <small className="field-hint">
                      Observed categories: {categories.join(", ")}
                    </small>
                  </label>
                );
              }

              const hint = formatNumericHint(entry);
              return (
                <label className="prediction-field" key={name}>
                  {name}
                  <input
                    type="number"
                    step="any"
                    name={name}
                    value={form[name] ?? ""}
                    onChange={handleChange}
                    required
                  />
                  {hint && <small className="field-hint">{hint}</small>}
                </label>
              );
            })}
          </div>
        )}

        <button className="prediction-button" type="submit" disabled={loading || !activeContext}>
          {loading ? "Running Inference..." : "Run Prediction"}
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
              <p>
                {activeContext
                  ? `${activeContext.model_name} (${activeContext.model_version}) · ${activeContext.algorithm}`
                  : "Random Forest model analysis"}
              </p>
            </div>
            <span className="panel-icon"><Activity size={19} /></span>
          </div>

          <div className={`result-status ${isPositivePrediction || result.input_status === "physically_inconsistent" ? "failure" : "normal"}`}>
            <div className="result-status-icon">
              {isPositivePrediction || result.input_status === "physically_inconsistent"
                ? <AlertTriangle size={23} />
                : <CircleCheck size={23} />}
            </div>

            <div>
              <h2>
                {isBaseline
                  ? (
                    isPositivePrediction
                      ? "Potential Machine Failure Detected"
                      : result.input_status === "physically_inconsistent"
                        ? "Normal Model Output — Outside Expected Dataset Relationship"
                        : result.input_status === "out_of_distribution"
                          ? "Machine Operating Normally (Out-of-Distribution Input)"
                          : "Machine Operating Normally"
                  )
                  : (
                    `Predicted ${result.target_column || "Target"}: ${result.predicted_label || posLabelDisplay}${
                      result.input_status === "out_of_distribution" ? " (Out-of-Distribution Input)" : ""
                    }`
                  )}
              </h2>
              <span>
                {isBaseline
                  ? (
                    isPositivePrediction
                      ? "The model has identified a potential failure condition."
                      : result.input_status === "physically_inconsistent"
                        ? "Raw model prediction is Normal, but inputs violate the expected temperature relationship in the AI4I 2020 dataset."
                        : result.input_status === "out_of_distribution"
                          ? "The model predicts normal operation, though one or more inputs fall outside observed AI4I 2020 ranges."
                          : "The model predicts normal machine operation."
                  )
                  : (
                    `Model estimate against threshold ${(result.threshold_used * 100).toFixed(0)}% using ${result.model_name || activeContext?.model_name} (${result.model_version || activeContext?.model_version}).`
                  )}
              </span>
            </div>
          </div>

          <div className="probability-section">

            <div className="probability-item">
              <div className="probability-label">
                <span>{isBaseline ? "Normal Probability" : `${negLabelDisplay} Probability`}</span>
                <strong>{result.normal_probability}%</strong>
              </div>
              <div className="probability-track">
                <div className="probability-fill normal"
                  style={{ width: `${result.normal_probability}%` }} />
              </div>
            </div>

            <div className="probability-item">
              <div className="probability-label">
                <span>{isBaseline ? "Failure Probability" : `${posLabelDisplay} Probability`}</span>
                <strong>{result.failure_probability}%</strong>
              </div>
              <div className="probability-track">
                <div className="probability-fill failure"
                  style={{ width: `${result.failure_probability}%` }} />
              </div>
            </div>

          </div>

          <div className="result-footer">
            {isBaseline ? (
              <span>Product Type: <strong>{result.product_type}</strong></span>
            ) : (
              <span>Dataset: <strong>{result.dataset_name} (v{result.dataset_version})</strong></span>
            )}
            <span>
              Model:{" "}
              <strong>
                {activeContext ? `${activeContext.model_name} (${activeContext.model_version})` : "Random Forest"}
              </strong>
            </span>
            {result.history_saved && result.prediction_id && (
              <span>
                History Record: <strong>{result.prediction_id}</strong>
              </span>
            )}
          </div>

          {result.history_saved === false && result.history_error && (
            <div className="risk-advisory-panel" role="alert">
              <AlertTriangle size={17} />
              <div>
                <strong>Prediction History Notice:</strong>
                <div>
                  Prediction completed, but failed to persist in Prediction History: {result.history_error}
                </div>
              </div>
            </div>
          )}

          <InputWarningsBanner
            warnings={result.warnings}
            inputStatus={result.input_status}
          />

          <div className="explain-action-bar">
            <button
              type="button"
              className="explain-button"
              onClick={handleExplain}
              disabled={explainLoading || !predictedPayload || !shapAllowed}
              title={!shapAllowed ? (activeContext?.shap_unsupported_reason || "SHAP unavailable for this model") : undefined}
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
              disabled={failureModesLoading || !predictedPayload || !failureModesAllowed}
              title={!failureModesAllowed ? (activeContext?.failure_modes_unsupported_reason || "Restricted to AI4I baseline") : undefined}
            >
              <Layers size={16} />
              {failureModesLoading
                ? "Analyzing Failure Modes..."
                : failureModes
                  ? "Refresh Failure Modes"
                  : "Analyze Failure Modes"}
            </button>

            <button
              type="button"
              className="explain-button explain-button--pdf"
              onClick={handleDownloadPdf}
              disabled={pdfLoading || !result.history_saved || !predictionId}
              title={
                !result.history_saved || !predictionId
                  ? "PDF generation requires this prediction to be saved in Prediction History"
                  : "Download technical PDF report for this prediction and its attached analyses"
              }
            >
              <FileDown size={16} />
              {pdfLoading ? "Generating PDF..." : "Download PDF Report"}
            </button>
          </div>

          {(!result.history_saved || !predictionId) && (
            <div className="capability-disabled-note" role="note">
              <Info size={15} />
              <span>
                <strong>PDF Report Disabled:</strong> Report generation requires a persisted record in Prediction History so report metrics remain verified.
              </span>
            </div>
          )}

          {pdfError && (
            <div className="prediction-error">{pdfError}</div>
          )}

          {!shapAllowed && activeContext?.shap_unsupported_reason && (
            <div className="capability-disabled-note" role="note">
              <Info size={15} />
              <span>
                <strong>SHAP Disabled:</strong> {activeContext.shap_unsupported_reason}
              </span>
            </div>
          )}

          {!failureModesAllowed && activeContext?.failure_modes_unsupported_reason && (
            <div className="capability-disabled-note" role="note">
              <Info size={15} />
              <span>
                <strong>Failure-Mode Analysis Unavailable:</strong> {activeContext.failure_modes_unsupported_reason}
              </span>
            </div>
          )}

          {explainError && (
            <div className="prediction-error">{explainError}</div>
          )}

          {explainAttachWarning && (
            <div className="risk-advisory-panel" role="alert">
              <AlertTriangle size={17} />
              <span>{explainAttachWarning}</span>
            </div>
          )}

          {explanation && (
            <ShapExplanationPanel explanation={explanation} />
          )}

          {failureModesError && (
            <div className="prediction-error">{failureModesError}</div>
          )}

          {failureModesAttachWarning && (
            <div className="risk-advisory-panel" role="alert">
              <AlertTriangle size={17} />
              <span>{failureModesAttachWarning}</span>
            </div>
          )}

          {failureModes && (
            <FailureModePanel data={failureModes} />
          )}

        </div>
      )}
    </section>
  );
}


// Stage 5: DataAnalyticsPage moved into ./pages/DataAnalyticsPage.jsx (on-demand analytics).


function App() {
  const [dark, setDark] = useState(true);
  const [activePage, setActivePage] = useState("Overview");
  const [sidebarOpen, setSidebarOpen] = useState(false);

  const [activeContext, setActiveContext] = useState(null);
  const [overviewData, setOverviewData] = useState(null);
  const [activeLoading, setActiveLoading] = useState(true);
  const [activeError, setActiveError] = useState("");
  const [activatingModelId, setActivatingModelId] = useState("");
  const [activationError, setActivationError] = useState("");

  const fetchActiveState = useCallback(async () => {
    const [ctxResp, ovResp] = await Promise.all([
      fetch(`${API_BASE_URL}/active-model`),
      fetch(`${API_BASE_URL}/overview`),
    ]);
    if (!ctxResp.ok) {
      throw new Error(await readApiErrorMessage(ctxResp, "Failed to load active model context"));
    }
    if (!ovResp.ok) {
      throw new Error(await readApiErrorMessage(ovResp, "Failed to load active overview"));
    }
    const [ctxJson, ovJson] = await Promise.all([ctxResp.json(), ovResp.json()]);
    return { ctxJson, ovJson };
  }, []);

  useEffect(() => {
    let cancelled = false;
    fetchActiveState()
      .then(({ ctxJson, ovJson }) => {
        if (!cancelled) {
          setActiveContext(ctxJson);
          setOverviewData(ovJson);
          setActiveError("");
          setActiveLoading(false);
        }
      })
      .catch((err) => {
        if (!cancelled) {
          setActiveError(
            err instanceof TypeError
              ? "Unable to reach the backend server on port 8000."
              : err instanceof Error && err.message
                ? err.message
                : "Failed to load active dataset/model context."
          );
          setActiveLoading(false);
        }
      });
    return () => {
      cancelled = true;
    };
  }, [fetchActiveState]);

  const handleActivateModel = async (modelId) => {
    setActivatingModelId(modelId);
    setActivationError("");
    try {
      const resp = await fetch(`${API_BASE_URL}/custom-lab/activate`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ model_id: modelId }),
      });
      if (!resp.ok) {
        throw new Error(await readApiErrorMessage(resp, "Model activation failed"));
      }
      const body = await resp.json();
      if (body.active_context) {
        setActiveContext(body.active_context);
      }
      const ovResp = await fetch(`${API_BASE_URL}/overview`);
      if (!ovResp.ok) {
        throw new Error(await readApiErrorMessage(ovResp, "Failed to refresh Overview metrics"));
      }
      setOverviewData(await ovResp.json());
    } catch (err) {
      setActivationError(
        err instanceof TypeError
          ? "Unable to reach the backend server during activation."
          : err instanceof Error && err.message
            ? err.message
            : "Failed to activate selected model."
      );
    } finally {
      setActivatingModelId("");
    }
  };

  const activeConfusion = overviewData?.confusion_matrix || {};
  const activeMetrics = overviewData?.metrics || {};
  const activeDist = overviewData?.distribution || [];
  const activeTestRows = overviewData?.split_metadata?.test_record_count ?? "—";
  const negLabel = overviewData?.negative_label || "Normal";
  const posLabel = overviewData?.positive_label || "Failure";

  return (
    <div className={`app-shell ${dark ? "dark" : "light"}`}>
      <aside className={`sidebar ${sidebarOpen ? "sidebar-open" : ""}`}>
        <div className="brand">
          <div className="brand-icon"><Factory size={22} /></div>
          <div>
            <h2>Predictive Maintenance System</h2>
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
              Predictive Maintenance System <span>/</span> <strong>{activePage}</strong>
            </div>
          </div>

          <div className="topbar-right">
            {activeContext && !activeContext.is_baseline && (
              <button
                type="button"
                className="topbar-baseline-btn"
                onClick={() => handleActivateModel("ai4i_rf_v1")}
                disabled={Boolean(activatingModelId)}
                title="Switch back to preserved AI4I 2020 baseline"
              >
                <Power size={14} />
                <span>AI4I Baseline</span>
              </button>
            )}
            <button
              className="icon-button theme-button"
              onClick={() => setDark(!dark)}
              aria-label="Toggle theme"
              title="Toggle dark/light mode"
            >
              {dark ? <Sun size={19} /> : <Moon size={19} />}
            </button>
          </div>
        </header>

        <div className="page-content">
          <div className="page-heading">
            <div>
              <h1>{activePage}</h1>
              <p>
                {activePage === "Overview"
                  ? "Monitor active dataset summary, class balance, and held-out model performance."
                  : activePage === "Prediction History"
                    ? "Browse saved predictions, model/dataset snapshots, SHAP explanations, and failure-mode results."
                    : activePage === "Custom Dataset Lab"
                      ? "Upload CSV datasets, validate target & features, train Random Forest models, and switch active models."
                      : `Explore ${activePage.toLowerCase()} for the active predictive maintenance model.`}
              </p>
            </div>
            <div className="date-label">
              <Activity size={15} />
              {activeContext
                ? `${activeContext.dataset_name.toUpperCase()} (v${activeContext.dataset_version}) · ${activeContext.model_name} (${activeContext.model_version})`
                : "CONNECTING..."}
            </div>
          </div>

          {activeContext?.active_model_error && (
            <div className="risk-advisory-panel" role="alert" style={{ marginBottom: 18 }}>
              <AlertTriangle size={17} />
              <span>{activeContext.active_model_error}</span>
            </div>
          )}

          {activePage === "Overview" ? (
            activeLoading && !overviewData ? (
              <section className="panel analytics-loading-panel">
                <Activity size={22} className="spin-indicator" style={{ color: "var(--blue)" }} />
                <p>Loading active model overview...</p>
              </section>
            ) : activeError && !overviewData ? (
              <section className="panel prediction-error">
                <AlertTriangle size={20} />
                <span>{activeError}</span>
              </section>
            ) : overviewData ? (
              <>
                <section className="kpi-grid">
                  <div className="kpi-card kpi-card--cyan">
                    <div className="kpi-top">
                      <span>TOTAL RECORDS</span>
                      <Database size={18} />
                    </div>
                    <h2>{overviewData.total_records.toLocaleString("en-IN")}</h2>
                    <div className="kpi-bottom">
                      {overviewData.usable_records !== overviewData.total_records
                        ? `${overviewData.usable_records.toLocaleString("en-IN")} usable rows`
                        : `${overviewData.dataset_name} (v${overviewData.dataset_version})`}
                    </div>
                  </div>

                  <div className="kpi-card kpi-card--amber">
                    <div className="kpi-top">
                      <span>{overviewData.is_baseline ? "FAILURE RECORDS" : `POSITIVE (${posLabel})`}</span>
                      <AlertTriangle size={18} className="warning-icon" />
                    </div>
                    <h2>{overviewData.positive_records.toLocaleString("en-IN")}</h2>
                    <div className="kpi-bottom">{overviewData.positive_percentage}% of usable records</div>
                  </div>

                  <div className="kpi-card kpi-card--green">
                    <div className="kpi-top">
                      <span>{overviewData.is_baseline ? "NORMAL RECORDS" : `NEGATIVE (${negLabel})`}</span>
                      <CircleCheck size={18} className="success-icon" />
                    </div>
                    <h2>{overviewData.negative_records.toLocaleString("en-IN")}</h2>
                    <div className="kpi-bottom">{overviewData.negative_percentage}% of usable records</div>
                  </div>

                  <div className="kpi-card kpi-card--muted">
                    <div className="kpi-top">
                      <span>ACTIVE MODEL</span>
                      <BrainCircuit size={18} />
                    </div>
                    <h2 className="model-name">{overviewData.model_name}</h2>
                    <div className="kpi-bottom">
                      {overviewData.model_version} · {overviewData.is_baseline ? "AI4I Baseline" : "Custom"}
                    </div>
                  </div>
                </section>

                <section className="dashboard-grid">
                  <div className="panel distribution-panel">
                    <div className="panel-heading">
                      <div>
                        <h3>Dataset Distribution</h3>
                        <p>
                          Target &ldquo;{overviewData.target_column}&rdquo;: {posLabel} vs {negLabel}
                        </p>
                      </div>
                      <span className="panel-icon"><Database size={18} /></span>
                    </div>

                    <div className="chart-container">
                      <ResponsiveContainer width="100%" height="100%">
                        <PieChart>
                          <Pie
                            data={activeDist}
                            cx="50%"
                            cy="50%"
                            innerRadius={72}
                            outerRadius={105}
                            paddingAngle={3}
                            dataKey="value"
                            stroke="none"
                            isAnimationActive={false}
                          >
                            {activeDist.map((item) => (
                              <Cell key={item.name} fill={item.color} />
                            ))}
                          </Pie>
                          <Tooltip
                            position={{ y: 4 }}
                            wrapperStyle={{ zIndex: 30, pointerEvents: "none", outline: "none" }}
                            content={<DonutTooltip totalRecords={overviewData.usable_records} />}
                          />
                        </PieChart>
                      </ResponsiveContainer>
                      <div className="chart-center">
                        <strong>{overviewData.usable_records.toLocaleString("en-IN")}</strong>
                        <span>RECORDS</span>
                      </div>
                    </div>

                    <div className="chart-legend">
                      {activeDist.map((item) => (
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
                        <p>
                          {overviewData.model_name} ({overviewData.model_version}) · Held-out test set
                        </p>
                      </div>
                      <span className="panel-icon"><Gauge size={18} /></span>
                    </div>

                    <div className="performance-highlight">
                      <div>
                        <span>OVERALL ACCURACY</span>
                        <h2>{formatMetricPercentage(activeMetrics.accuracy)}</h2>
                      </div>
                      <div className="accuracy-icon"><Activity size={23} /></div>
                    </div>

                    <div className="metric-grid">
                      <div className="metric-item">
                        <span>Precision</span>
                        <strong>{formatMetricPercentage(activeMetrics.precision)}</strong>
                      </div>
                      <div className="metric-item">
                        <span>Recall</span>
                        <strong>{formatMetricPercentage(activeMetrics.recall)}</strong>
                      </div>
                      <div className="metric-item">
                        <span>F1 Score</span>
                        <strong>{formatMetricPercentage(activeMetrics.f1_score)}</strong>
                      </div>
                      <div className="metric-item">
                        <span>ROC-AUC</span>
                        <strong>{formatMetricPercentage(activeMetrics.roc_auc)}</strong>
                      </div>
                      <div className="metric-item">
                        <span>PR-AUC</span>
                        <strong>{formatMetricPercentage(activeMetrics.pr_auc)}</strong>
                      </div>
                    </div>

                    <div className="performance-note">
                      <AlertTriangle size={15} />
                      {overviewData.warnings?.length > 0
                        ? overviewData.warnings[0].message
                        : "Precision and recall matter because minority failure cases are rare."}
                    </div>
                  </div>
                </section>

                <section className="panel confusion-panel">
                  <div className="panel-heading">
                    <div>
                      <h3>Confusion Matrix</h3>
                      <p>
                        {overviewData.model_name} ({overviewData.model_version}) · Held-out test set (
                        {typeof activeTestRows === "number" ? activeTestRows.toLocaleString("en-IN") : activeTestRows} records)
                      </p>
                    </div>
                    <span className="panel-icon">
                      <BrainCircuit size={19} />
                    </span>
                  </div>

                  <div className="confusion-matrix">
                    <div className="matrix-corner"></div>
                    <div className="matrix-axis">Predicted: {negLabel}</div>
                    <div className="matrix-axis">Predicted: {posLabel}</div>

                    <div className="matrix-row-label">Actual: {negLabel}</div>
                    <div className="matrix-cell true-value">
                      <strong>{Number(activeConfusion.tn ?? 0).toLocaleString("en-IN")}</strong>
                      <span>True Negative</span>
                    </div>
                    <div className="matrix-cell false-value">
                      <strong>{Number(activeConfusion.fp ?? 0).toLocaleString("en-IN")}</strong>
                      <span>False Positive</span>
                    </div>

                    <div className="matrix-row-label">Actual: {posLabel}</div>
                    <div className="matrix-cell false-value">
                      <strong>{Number(activeConfusion.fn ?? 0).toLocaleString("en-IN")}</strong>
                      <span>False Negative</span>
                    </div>
                    <div className="matrix-cell true-value">
                      <strong>{Number(activeConfusion.tp ?? 0).toLocaleString("en-IN")}</strong>
                      <span>True Positive</span>
                    </div>
                  </div>

                  <div className="performance-note">
                    <AlertTriangle size={15} />
                    The model missed {Number(activeConfusion.fn ?? 0).toLocaleString("en-IN")} actual {posLabel} case(s) and generated {Number(activeConfusion.fp ?? 0).toLocaleString("en-IN")} false positive(s).
                  </div>
                </section>
              </>
            ) : null
          ) : activePage === "Predictions" ? (
            <PredictionPage
              key={activeContext ? `${activeContext.model_id}:${activeContext.is_baseline}` : "loading"}
              activeContext={activeContext}
            />
          ) : activePage === "Prediction History" ? (
            <HistoryPage
              apiBaseUrl={API_BASE_URL}
              activeContext={activeContext}
            />
          ) : activePage === "Custom Dataset Lab" ? (
            <CustomLabPage
              apiBaseUrl={API_BASE_URL}
              activeContext={activeContext}
              onActivateModel={handleActivateModel}
              activatingModelId={activatingModelId}
              activationError={activationError}
            />
          ) : (
            <DataAnalyticsPage
              key={
                activeContext
                  ? `${activeContext.model_id}:${activeContext.dataset_id}:${activeContext.updated_at || ""}`
                  : "pending"
              }
              apiBaseUrl={API_BASE_URL}
              activeContext={activeContext}
            />
          )}

          <footer className="page-footer">
            <span>Predictive Maintenance System</span>
          </footer>
        </div>
      </main>
    </div>
  );
}

export default App;
