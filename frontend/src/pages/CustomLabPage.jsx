import { useState, useEffect, useCallback } from "react";
import {
  Activity,
  AlertTriangle,
  BrainCircuit,
  CheckCircle2,
  ChevronRight,
  Database,
  FlaskConical,
  Power,
  RefreshCw,
  Upload,
  XCircle,
} from "lucide-react";
import { formatCleanNumber, formatMetricPercentage, readApiErrorMessage } from "../validation.js";

function formatBytes(bytes) {
  const num = Number(bytes ?? 0);
  if (!Number.isFinite(num) || num <= 0) return "0 B";
  if (num < 1024) return `${num} B`;
  if (num < 1024 * 1024) return `${(num / 1024).toFixed(1)} KB`;
  return `${(num / (1024 * 1024)).toFixed(2)} MB`;
}

function formatInsightsReason(reason) {
  if (!reason) return "";
  return String(reason)
    .replace(/\bSHAP explainability\b/gi, "Diagnostic Insights")
    .replace(/\bSHAP\b/g, "Diagnostic Insights");
}

function summarizeColumnDomain(col) {
  if (col.kind === "numeric" && col.numeric_stats) {
    const { min, max, median } = col.numeric_stats;
    if (min !== null && max !== null) {
      return `Min ${formatCleanNumber(min)} · Max ${formatCleanNumber(max)}${median !== null ? ` · Med ${formatCleanNumber(median)}` : ""}`;
    }
    return "No finite values";
  }
  if (col.kind === "categorical" && Array.isArray(col.top_categories) && col.top_categories.length > 0) {
    return col.top_categories
      .slice(0, 3)
      .map((item) => `${item.value} (${item.count})`)
      .join(", ");
  }
  return col.inferred_dtype || "—";
}

function IssueList({ issues, variant }) {
  if (!Array.isArray(issues) || issues.length === 0) return null;

  return (
    <div className={`lab-issue-list lab-issue-list--${variant}`} role={variant === "error" ? "alert" : "note"}>
      {issues.map((item, idx) => (
        <div className="lab-issue-item" key={`${item.code}-${item.column || "global"}-${idx}`}>
          {variant === "error" ? <XCircle size={15} /> : <AlertTriangle size={15} />}
          <div>
            <strong>
              {item.code}
              {item.column ? ` · ${item.column}` : ""}
            </strong>
            <span>{item.message}</span>
          </div>
        </div>
      ))}
    </div>
  );
}

export default function CustomLabPage({
  apiBaseUrl,
  activeContext,
  onActivateModel,
  activatingModelId,
  activationError,
}) {
  const [datasets, setDatasets] = useState([]);
  const [models, setModels] = useState([]);
  const [registryLoading, setRegistryLoading] = useState(true);
  const [registryError, setRegistryError] = useState("");

  // Upload state
  const [selectedFile, setSelectedFile] = useState(null);
  const [datasetNameInput, setDatasetNameInput] = useState("");
  const [uploadLoading, setUploadLoading] = useState(false);
  const [uploadError, setUploadError] = useState("");

  // Selected dataset & configuration state
  const [selectedDataset, setSelectedDataset] = useState(null);
  const [datasetLoading, setDatasetLoading] = useState(false);
  const [targetColumn, setTargetColumn] = useState("");
  const [positiveLabel, setPositiveLabel] = useState("");
  const [selectedFeatures, setSelectedFeatures] = useState([]);
  const [targetDist, setTargetDist] = useState(null);
  const [targetDistLoading, setTargetDistLoading] = useState(false);
  const [targetDistError, setTargetDistError] = useState("");

  // Validation & training state
  const [validationResult, setValidationResult] = useState(null);
  const [validationLoading, setValidationLoading] = useState(false);
  const [validationError, setValidationError] = useState("");

  const [trainForm, setTrainForm] = useState({
    modelName: "",
    testSize: "0.2",
    nEstimators: "150",
    minSamplesLeaf: "2",
    classWeight: "balanced",
    randomState: "42",
  });
  const [trainLoading, setTrainLoading] = useState(false);
  const [showAdvancedParams, setShowAdvancedParams] = useState(false);
  const [trainError, setTrainError] = useState("");
  const [trainIssues, setTrainIssues] = useState([]);
  const [inspectedModel, setInspectedModel] = useState(null);
  const [modelInspectError, setModelInspectError] = useState("");

  const loadRegistryData = useCallback(async () => {
    const [dsResp, mdlResp] = await Promise.all([
      fetch(`${apiBaseUrl}/custom-lab/datasets`),
      fetch(`${apiBaseUrl}/custom-lab/models`),
    ]);
    if (!dsResp.ok) {
      throw new Error(await readApiErrorMessage(dsResp, "Failed to load registered datasets"));
    }
    if (!mdlResp.ok) {
      throw new Error(await readApiErrorMessage(mdlResp, "Failed to load registered models"));
    }
    const [dsJson, mdlJson] = await Promise.all([dsResp.json(), mdlResp.json()]);
    return {
      datasets: Array.isArray(dsJson.datasets) ? dsJson.datasets : [],
      models: Array.isArray(mdlJson.models) ? mdlJson.models : [],
    };
  }, [apiBaseUrl]);

  const fetchRegistry = useCallback(async () => {
    setRegistryLoading(true);
    setRegistryError("");
    try {
      const payload = await loadRegistryData();
      setDatasets(payload.datasets);
      setModels(payload.models);
    } catch (err) {
      setRegistryError(
        err instanceof Error && err.message
          ? err.message
          : "Unable to load dataset/model registry."
      );
    } finally {
      setRegistryLoading(false);
    }
  }, [loadRegistryData]);

  useEffect(() => {
    let cancelled = false;
    loadRegistryData()
      .then((payload) => {
        if (!cancelled) {
          setDatasets(payload.datasets);
          setModels(payload.models);
          setRegistryError("");
          setRegistryLoading(false);
        }
      })
      .catch((err) => {
        if (!cancelled) {
          setRegistryError(
            err instanceof Error && err.message
              ? err.message
              : "Unable to load dataset/model registry."
          );
          setRegistryLoading(false);
        }
      });
    return () => {
      cancelled = true;
    };
  }, [loadRegistryData]);

  const inspectTargetDistribution = useCallback(
    async (datasetId, targetCol) => {
      if (!datasetId || !targetCol) {
        setTargetDist(null);
        return;
      }
      setTargetDistLoading(true);
      setTargetDistError("");
      try {
        const resp = await fetch(
          `${apiBaseUrl}/custom-lab/datasets/${encodeURIComponent(datasetId)}/inspect?target_column=${encodeURIComponent(targetCol)}`
        );
        if (!resp.ok) {
          throw new Error(await readApiErrorMessage(resp, "Target inspection failed"));
        }
        const body = await resp.json();
        const dist = body.target_distribution || null;
        setTargetDist(dist);
        if (dist?.classes?.length === 2) {
          setPositiveLabel((prev) => {
            const labels = dist.classes.map((c) => c.label);
            if (prev && labels.includes(prev)) return prev;
            return dist.minority_class || labels[1] || labels[0];
          });
        } else {
          setPositiveLabel("");
        }
      } catch (err) {
        setTargetDist(null);
        setTargetDistError(
          err instanceof Error && err.message ? err.message : "Failed to inspect target column."
        );
      } finally {
        setTargetDistLoading(false);
      }
    },
    [apiBaseUrl]
  );

  const applySelectedDataset = useCallback(
    (detail) => {
      setSelectedDataset(detail);
      setValidationResult(null);
      setValidationError("");
      setTrainError("");
      setTrainIssues([]);

      const candidates = detail?.inspection?.target_candidates || [];
      const columns = detail?.inspection?.columns || [];
      const defaultTarget =
        candidates[0] || (columns.length > 0 ? columns[columns.length - 1].name : "");
      const suggested = (detail?.inspection?.suggested_features || []).filter(
        (col) => col !== defaultTarget
      );

      setTargetColumn(defaultTarget);
      setSelectedFeatures(suggested);
      setPositiveLabel("");
      setTargetDist(null);
      if (defaultTarget && detail?.dataset_id) {
        inspectTargetDistribution(detail.dataset_id, defaultTarget);
      }
    },
    [inspectTargetDistribution]
  );

  const handleLoadDataset = async (datasetId) => {
    if (!datasetId) return;
    setDatasetLoading(true);
    setUploadError("");
    try {
      const resp = await fetch(`${apiBaseUrl}/custom-lab/datasets/${encodeURIComponent(datasetId)}`);
      if (!resp.ok) {
        throw new Error(await readApiErrorMessage(resp, "Failed to load dataset profile"));
      }
      const detail = await resp.json();
      applySelectedDataset(detail);
    } catch (err) {
      setUploadError(err instanceof Error && err.message ? err.message : "Dataset load failed.");
    } finally {
      setDatasetLoading(false);
    }
  };

  const handleUploadSubmit = async (e) => {
    e.preventDefault();
    setUploadError("");
    if (!selectedFile) {
      setUploadError("Select a CSV file before uploading.");
      return;
    }

    const formData = new FormData();
    formData.append("file", selectedFile);
    if (datasetNameInput.trim()) {
      formData.append("dataset_name", datasetNameInput.trim());
    }

    setUploadLoading(true);
    try {
      const resp = await fetch(`${apiBaseUrl}/custom-lab/upload`, {
        method: "POST",
        body: formData,
      });
      if (!resp.ok) {
        throw new Error(await readApiErrorMessage(resp, "CSV upload failed"));
      }
      const detail = await resp.json();
      applySelectedDataset(detail);
      setSelectedFile(null);
      setDatasetNameInput("");
      await fetchRegistry();
    } catch (err) {
      setUploadError(
        err instanceof TypeError
          ? "Unable to reach the backend server."
          : err instanceof Error && err.message
            ? err.message
            : "CSV upload failed."
      );
    } finally {
      setUploadLoading(false);
    }
  };

  const handleTargetChange = (newTarget) => {
    setTargetColumn(newTarget);
    setSelectedFeatures((prev) => prev.filter((f) => f !== newTarget));
    setValidationResult(null);
    setValidationError("");
    setPositiveLabel("");
    if (selectedDataset?.dataset_id && newTarget) {
      inspectTargetDistribution(selectedDataset.dataset_id, newTarget);
    }
  };

  const toggleFeature = (colName) => {
    setValidationResult(null);
    setValidationError("");
    setSelectedFeatures((prev) =>
      prev.includes(colName) ? prev.filter((item) => item !== colName) : [...prev, colName]
    );
  };

  const handleValidateSelection = async () => {
    if (!selectedDataset) return;
    setValidationLoading(true);
    setValidationError("");
    setValidationResult(null);
    try {
      const resp = await fetch(
        `${apiBaseUrl}/custom-lab/datasets/${encodeURIComponent(selectedDataset.dataset_id)}/validate`,
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            target_column: targetColumn,
            positive_label: positiveLabel || null,
            selected_features: selectedFeatures,
          }),
        }
      );
      if (!resp.ok) {
        throw new Error(await readApiErrorMessage(resp, "Selection validation failed"));
      }
      const res = await resp.json();
      setValidationResult(res);
    } catch (err) {
      setValidationError(
        err instanceof Error && err.message ? err.message : "Validation request failed."
      );
    } finally {
      setValidationLoading(false);
    }
  };

  const handleTrainModel = async (e) => {
    e.preventDefault();
    if (!selectedDataset) return;
    setTrainLoading(true);
    setTrainError("");
    setTrainIssues([]);

    const testSizeNum = Number(trainForm.testSize);
    const nEstNum = Number(trainForm.nEstimators);
    const minLeafNum = Number(trainForm.minSamplesLeaf);
    const seedNum = Number(trainForm.randomState);

    if (!Number.isFinite(testSizeNum) || testSizeNum < 0.1 || testSizeNum > 0.4) {
      setTrainError("Test split ratio must be between 0.10 and 0.40.");
      setTrainLoading(false);
      return;
    }
    if (!Number.isInteger(nEstNum) || nEstNum < 10 || nEstNum > 300) {
      setTrainError("Tree count (n_estimators) must be an integer between 10 and 300.");
      setTrainLoading(false);
      return;
    }
    if (!Number.isInteger(minLeafNum) || minLeafNum < 1 || minLeafNum > 20) {
      setTrainError("Min samples per leaf must be an integer between 1 and 20.");
      setTrainLoading(false);
      return;
    }
    if (!Number.isInteger(seedNum) || seedNum < 0) {
      setTrainError("Random seed must be a non-negative integer.");
      setTrainLoading(false);
      return;
    }

    try {
      const resp = await fetch(`${apiBaseUrl}/custom-lab/train`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          dataset_id: selectedDataset.dataset_id,
          target_column: targetColumn,
          positive_label: positiveLabel || null,
          selected_features: selectedFeatures,
          model_name: trainForm.modelName.trim() || null,
          test_size: testSizeNum,
          n_estimators: nEstNum,
          min_samples_leaf: minLeafNum,
          random_state: seedNum,
          class_weight: trainForm.classWeight,
        }),
      });

      if (!resp.ok) {
        let parsedBody = null;
        try {
          parsedBody = await resp.json();
        } catch {
          parsedBody = null;
        }
        const detail = parsedBody?.detail;
        if (detail && typeof detail === "object" && !Array.isArray(detail)) {
          if (Array.isArray(detail.errors)) {
            setTrainIssues(detail.errors);
          }
          if (detail.model_id) {
            await fetchRegistry();
            handleInspectModel(detail.model_id);
          }
          throw new Error(detail.message || "Custom model training failed.");
        }
        throw new Error(
          typeof detail === "string" ? detail : `Training request failed (HTTP ${resp.status}).`
        );
      }

      const trained = await resp.json();
      setInspectedModel(trained);
      await fetchRegistry();
    } catch (err) {
      setTrainError(
        err instanceof TypeError
          ? "Unable to reach the backend training server."
          : err instanceof Error && err.message
            ? err.message
            : "Training failed."
      );
    } finally {
      setTrainLoading(false);
    }
  };

  const handleInspectModel = async (modelId) => {
    setModelInspectError("");
    try {
      const resp = await fetch(`${apiBaseUrl}/custom-lab/models/${encodeURIComponent(modelId)}`);
      if (!resp.ok) {
        throw new Error(await readApiErrorMessage(resp, "Failed to load model details"));
      }
      setInspectedModel(await resp.json());
    } catch (err) {
      setModelInspectError(
        err instanceof Error && err.message ? err.message : "Unable to load model details."
      );
    }
  };

  const datasetById = Object.fromEntries(datasets.map((d) => [d.dataset_id, d]));

  return (
    <div className="lab-page">
      {/* Active System Identity & Baseline Fallback Control */}
      <section className="panel lab-active-banner">
        <div className="lab-active-meta">
          <div className="lab-badge-row">
            <span className={`lab-scope-badge ${activeContext?.is_baseline ? "lab-scope--baseline" : "lab-scope--custom"}`}>
              {activeContext?.is_baseline ? "BASELINE ACTIVE" : "CUSTOM MODEL ACTIVE"}
            </span>
            {activeContext && (
              <span className="lab-version-tag">
                {activeContext.dataset_name} (v{activeContext.dataset_version}) · {activeContext.model_name} ({activeContext.model_version}) · Target: {activeContext.target_column}
              </span>
            )}
          </div>
        </div>

        <div className="lab-active-actions">
          <button
            type="button"
            className="explain-button explain-button--secondary"
            onClick={fetchRegistry}
            disabled={registryLoading}
          >
            <RefreshCw size={15} />
            Refresh Registry
          </button>

          {activeContext && !activeContext.is_baseline && (
            <button
              type="button"
              className="explain-button"
              onClick={() => onActivateModel("ai4i_rf_v1")}
              disabled={activatingModelId === "ai4i_rf_v1"}
            >
              <Power size={15} />
              {activatingModelId === "ai4i_rf_v1" ? "Restoring Baseline..." : "Restore AI4I Baseline"}
            </button>
          )}
        </div>
      </section>

      {activationError && (
        <div className="prediction-error" role="alert">
          {activationError}
        </div>
      )}

      {/* Step 1: CSV Upload & Registered Dataset Selector */}
      <div className="lab-grid-2col">
        <section className="panel lab-panel">
          <div className="panel-heading">
            <div>
              <h3>1. Upload CSV Dataset</h3>
              <p>Binary classification · Max 10 MB · 100–50,000 rows · ≤20 categories per column</p>
            </div>
            <span className="panel-icon"><Upload size={18} /></span>
          </div>

          <form onSubmit={handleUploadSubmit} className="lab-upload-form">
            <label className="prediction-field">
              Dataset CSV File
              <input
                type="file"
                accept=".csv,text/csv"
                onChange={(e) => {
                  setSelectedFile(e.target.files?.[0] || null);
                  setUploadError("");
                }}
              />
            </label>

            <label className="prediction-field">
              Dataset Name (Optional)
              <input
                type="text"
                placeholder="e.g. bearing_sensors_batch"
                value={datasetNameInput}
                onChange={(e) => setDatasetNameInput(e.target.value)}
                maxLength={48}
              />
            </label>

            <button className="prediction-button" type="submit" disabled={uploadLoading}>
              {uploadLoading ? "Uploading & Inspecting..." : "Upload & Inspect CSV"}
            </button>
          </form>

          {uploadError && <div className="prediction-error" role="alert">{uploadError}</div>}
        </section>

        <section className="panel lab-panel">
          <div className="panel-heading">
            <div>
              <h3>Registered Datasets</h3>
              <p>Select a dataset to inspect or train a new version</p>
            </div>
            <span className="panel-icon"><Database size={18} /></span>
          </div>

          {registryError && <div className="prediction-error" role="alert">{registryError}</div>}

          {registryLoading ? (
            <div className="analytics-loading-panel">
              <Activity size={18} className="spin-indicator" />
              <span>Loading registered datasets...</span>
            </div>
          ) : datasets.length === 0 ? (
            <p className="lab-empty-note">No datasets registered yet.</p>
          ) : (
            <div className="lab-dataset-list">
              {datasets.map((ds) => {
                const isSelected = selectedDataset?.dataset_id === ds.dataset_id;
                return (
                  <button
                    key={ds.dataset_id}
                    type="button"
                    className={`lab-dataset-item ${isSelected ? "lab-dataset-item--selected" : ""}`}
                    onClick={() => handleLoadDataset(ds.dataset_id)}
                    disabled={datasetLoading}
                  >
                    <div>
                      <strong>
                        {ds.name} (v{ds.version})
                      </strong>
                      <span>
                        {ds.original_filename} · {ds.row_count.toLocaleString("en-IN")} rows · {ds.column_count} cols ·{" "}
                        {formatBytes(ds.file_size_bytes)}
                      </span>
                    </div>
                    <span className={`lab-scope-pill ${ds.is_baseline ? "lab-scope--baseline" : "lab-scope--custom"}`}>
                      {ds.is_baseline ? "Baseline" : "Custom"}
                    </span>
                  </button>
                );
              })}
            </div>
          )}
        </section>
      </div>

      {/* Dataset Inspection & Step 2 Target/Feature Selection */}
      {selectedDataset && (
        <section className="panel lab-panel">
          <div className="panel-heading">
            <div>
              <h3>
                2. Dataset Profile & Training Configuration · {selectedDataset.name} (v{selectedDataset.version})
              </h3>
              <p>
                {selectedDataset.row_count.toLocaleString("en-IN")} records · {selectedDataset.column_count} columns ·{" "}
                {selectedDataset.duplicate_count} duplicate row(s)
              </p>
            </div>
            <span className="panel-icon"><FlaskConical size={18} /></span>
          </div>

          <IssueList issues={selectedDataset.inspection?.dataset_warnings} variant="warning" />

          <div className="lab-table-wrap">
            <table className="lab-table">
              <thead>
                <tr>
                  <th>Column</th>
                  <th>Type</th>
                  <th>Missing / Issues</th>
                  <th>Unique</th>
                  <th>Observed Summary</th>
                  <th>Flags</th>
                </tr>
              </thead>
              <tbody>
                {(selectedDataset.inspection?.columns || []).map((col) => (
                  <tr key={col.name}>
                    <td><strong>{col.name}</strong></td>
                    <td>{col.kind}</td>
                    <td>
                      {col.missing_count} ({col.missing_pct}%)
                      {col.non_finite_count > 0 ? ` · ${col.non_finite_count} non-finite` : ""}
                    </td>
                    <td>{col.unique_count}</td>
                    <td className="lab-muted-cell">{summarizeColumnDomain(col)}</td>
                    <td>
                      {col.is_identifier_like && <span className="lab-flag lab-flag--warn">Identifier</span>}
                      {col.exceeds_categorical_cardinality && <span className="lab-flag lab-flag--err">&gt;20 cats</span>}
                      {col.is_constant && <span className="lab-flag lab-flag--warn">Constant</span>}
                      {col.all_null && <span className="lab-flag lab-flag--err">All Null</span>}
                      {col.is_binary_candidate && <span className="lab-flag lab-flag--ok">Binary</span>}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          {/* Target & Feature Config */}
          <form onSubmit={handleTrainModel} className="lab-config-form">
            <div className="prediction-form-grid">
              <label className="prediction-field">
                Target Column (Binary)
                <select
                  value={targetColumn}
                  onChange={(e) => handleTargetChange(e.target.value)}
                >
                  {(selectedDataset.inspection?.columns || []).map((col) => (
                    <option key={col.name} value={col.name}>
                      {col.name} {col.is_binary_candidate ? "(Binary candidate)" : `(${col.unique_count} unique)`}
                    </option>
                  ))}
                </select>
              </label>

              <label className="prediction-field">
                Positive Class Label
                <select
                  value={positiveLabel}
                  onChange={(e) => setPositiveLabel(e.target.value)}
                  disabled={!targetDist?.is_binary}
                >
                  {(targetDist?.classes || []).map((cls) => (
                    <option key={cls.label} value={cls.label}>
                      {cls.label} ({cls.count.toLocaleString("en-IN")} · {cls.percentage}%)
                    </option>
                  ))}
                </select>
              </label>

              <label className="prediction-field">
                Model Name (Optional)
                <input
                  type="text"
                  placeholder={`${selectedDataset.name}_rf`}
                  value={trainForm.modelName}
                  onChange={(e) => setTrainForm((p) => ({ ...p, modelName: e.target.value }))}
                  maxLength={48}
                />
              </label>
            </div>

            {targetDistError && <div className="prediction-error">{targetDistError}</div>}

            {targetDist && !targetDistLoading && (
              <div className="lab-target-dist">
                <div className="lab-target-dist-header">
                  <strong>Target Distribution: {targetColumn}</strong>
                  <span>
                    Usable: {targetDist.usable_rows.toLocaleString("en-IN")} · Missing target: {targetDist.missing_target_rows} ·{" "}
                    Minority count: {targetDist.minority_count}
                  </span>
                </div>
                <div className="lab-target-chips">
                  {(targetDist.classes || []).slice(0, 6).map((cls) => (
                    <span key={cls.label} className="lab-target-chip">
                      <strong>{cls.label}:</strong> {cls.count.toLocaleString("en-IN")} ({cls.percentage}%)
                    </span>
                  ))}
                </div>
              </div>
            )}

            <div className="lab-features-section">
              <div className="lab-features-header">
                <div>
                  <strong>Input Features ({selectedFeatures.length} selected)</strong>
                  <span>Exclude targets, identifiers, and constant columns to prevent leakage.</span>
                </div>
                <div className="lab-feature-actions">
                  <button
                    type="button"
                    className="explain-button explain-button--secondary"
                    onClick={() =>
                      setSelectedFeatures(
                        (selectedDataset.inspection?.suggested_features || []).filter(
                          (f) => f !== targetColumn
                        )
                      )
                    }
                  >
                    Select Suggested
                  </button>
                  <button
                    type="button"
                    className="explain-button explain-button--secondary"
                    onClick={() => setSelectedFeatures([])}
                  >
                    Clear All
                  </button>
                </div>
              </div>

              <div className="lab-feature-grid">
                {(selectedDataset.inspection?.columns || []).map((col) => {
                  const isTarget = col.name === targetColumn;
                  const checked = !isTarget && selectedFeatures.includes(col.name);
                  const blocked = isTarget || col.all_null || col.kind === "datetime" || col.kind === "other";
                  return (
                    <label
                      key={col.name}
                      className={`lab-feature-checkbox ${checked ? "lab-feature-checkbox--checked" : ""} ${
                        blocked ? "lab-feature-checkbox--disabled" : ""
                      }`}
                    >
                      <input
                        type="checkbox"
                        checked={checked}
                        disabled={blocked}
                        onChange={() => toggleFeature(col.name)}
                      />
                      <div>
                        <strong>{col.name}</strong>
                        <span>
                          {isTarget ? "Selected target" : `${col.kind} · ${col.unique_count} unique`}
                          {col.is_identifier_like ? " · identifier warning" : ""}
                          {col.exceeds_categorical_cardinality ? " · >20 categories" : ""}
                        </span>
                      </div>
                    </label>
                  );
                })}
              </div>
            </div>

            <div className="lab-advanced-section">
              <button
                type="button"
                className="lab-advanced-toggle"
                aria-expanded={showAdvancedParams}
                onClick={() => setShowAdvancedParams((prev) => !prev)}
              >
                <span className="lab-advanced-label">
                  <ChevronRight
                    size={15}
                    className={`lab-advanced-chevron ${showAdvancedParams ? "lab-advanced-chevron--open" : ""}`}
                  />
                  Advanced Model Parameters
                </span>
                <span className="lab-advanced-summary">
                  Split {trainForm.testSize} · {trainForm.nEstimators} trees · Leaf {trainForm.minSamplesLeaf} · {trainForm.classWeight} · Seed {trainForm.randomState}
                </span>
              </button>

              {showAdvancedParams && (
                <div className="prediction-form-grid lab-advanced-grid">
                  <label className="prediction-field">
                    Test Split Ratio (0.10–0.40)
                    <input
                      type="number"
                      step="0.05"
                      min="0.10"
                      max="0.40"
                      value={trainForm.testSize}
                      onChange={(e) => setTrainForm((p) => ({ ...p, testSize: e.target.value }))}
                    />
                  </label>
                  <label className="prediction-field">
                    Trees (10–300)
                    <input
                      type="number"
                      min="10"
                      max="300"
                      value={trainForm.nEstimators}
                      onChange={(e) => setTrainForm((p) => ({ ...p, nEstimators: e.target.value }))}
                    />
                  </label>
                  <label className="prediction-field">
                    Min Samples Leaf (1–20)
                    <input
                      type="number"
                      min="1"
                      max="20"
                      value={trainForm.minSamplesLeaf}
                      onChange={(e) => setTrainForm((p) => ({ ...p, minSamplesLeaf: e.target.value }))}
                    />
                  </label>
                  <label className="prediction-field">
                    Class Weight
                    <select
                      value={trainForm.classWeight}
                      onChange={(e) => setTrainForm((p) => ({ ...p, classWeight: e.target.value }))}
                    >
                      <option value="balanced">balanced</option>
                      <option value="balanced_subsample">balanced_subsample</option>
                    </select>
                  </label>
                  <label className="prediction-field">
                    Random Seed
                    <input
                      type="number"
                      min="0"
                      value={trainForm.randomState}
                      onChange={(e) => setTrainForm((p) => ({ ...p, randomState: e.target.value }))}
                    />
                  </label>
                </div>
              )}
            </div>

            <div className="explain-action-bar">
              <button
                type="button"
                className="explain-button explain-button--secondary"
                onClick={handleValidateSelection}
                disabled={validationLoading || !targetColumn || selectedFeatures.length === 0}
              >
                {validationLoading ? "Validating..." : "Validate Target & Features"}
              </button>

              <button
                type="submit"
                className="prediction-button"
                style={{ marginTop: 0 }}
                disabled={trainLoading || !targetColumn || selectedFeatures.length === 0}
              >
                {trainLoading ? "Training Random Forest..." : "Train Custom Model"}
              </button>
            </div>
          </form>

          {validationError && <div className="prediction-error">{validationError}</div>}

          {validationResult && (
            <div className={`lab-validation-box ${validationResult.valid ? "lab-validation--ok" : "lab-validation--err"}`}>
              <div className="lab-validation-header">
                {validationResult.valid ? <CheckCircle2 size={17} /> : <XCircle size={17} />}
                <strong>
                  {validationResult.valid
                    ? `Selection valid (${validationResult.feature_schema?.length || 0} features, positive class '${validationResult.positive_label}')`
                    : "Selection failed validation checks"}
                </strong>
              </div>
              <IssueList issues={validationResult.errors} variant="error" />
              <IssueList issues={validationResult.warnings} variant="warning" />
            </div>
          )}

          {trainError && (
            <div className="prediction-error" role="alert">
              <div>{trainError}</div>
              <IssueList issues={trainIssues} variant="error" />
            </div>
          )}
        </section>
      )}

      {/* Inspected / Newly Trained Model Evaluation Panel */}
      {inspectedModel && (
        <section className="panel lab-panel">
          <div className="panel-heading">
            <div>
              <h3>
                3. Model Evaluation · {inspectedModel.name} ({inspectedModel.version})
              </h3>
              <p>
                Target: {inspectedModel.target_column} · Positive label: &ldquo;{inspectedModel.positive_label}&rdquo; · Status:{" "}
                {inspectedModel.status}
              </p>
            </div>
            <div className="lab-eval-actions">
              {inspectedModel.status === "completed" && (
                <button
                  type="button"
                  className="explain-button"
                  onClick={() => onActivateModel(inspectedModel.model_id)}
                  disabled={
                    activatingModelId === inspectedModel.model_id ||
                    activeContext?.model_id === inspectedModel.model_id
                  }
                >
                  <Power size={15} />
                  {activeContext?.model_id === inspectedModel.model_id
                    ? "Currently Active"
                    : activatingModelId === inspectedModel.model_id
                      ? "Activating..."
                      : "Activate Model"}
                </button>
              )}
            </div>
          </div>

          {inspectedModel.status === "failed" ? (
            <div className="prediction-error" role="alert">
              Training failed: {inspectedModel.error_message || "Unknown training execution failure."}
            </div>
          ) : (
            <>
              <IssueList issues={inspectedModel.warnings} variant="warning" />

              <div className="lab-capability-strip">
                <div className="lab-capability-card">
                  <span>DIAGNOSTIC INSIGHTS</span>
                  <strong>
                    {inspectedModel.shap_supported
                      ? `Supported (${inspectedModel.encoded_feature_count} encoded features)`
                      : "Unsupported for this model"}
                  </strong>
                  {!inspectedModel.shap_supported && inspectedModel.shap_unsupported_reason && (
                    <small>{formatInsightsReason(inspectedModel.shap_unsupported_reason)}</small>
                  )}
                </div>

                <div className="lab-capability-card">
                  <span>HELD-OUT SPLIT</span>
                  <strong>
                    {inspectedModel.split_metadata?.train_record_count ?? "—"} train /{" "}
                    {inspectedModel.split_metadata?.test_record_count ?? "—"} test
                  </strong>
                  <small>
                    Test minority samples: {inspectedModel.split_metadata?.test_minority_count ?? "—"} ·{" "}
                    Failure-mode models: {inspectedModel.failure_modes_supported ? "AI4I Enabled" : "AI4I Baseline Only"}
                  </small>
                </div>
              </div>

              {inspectedModel.metrics && (
                <div className="lab-metrics-grid">
                  <div className="metric-item">
                    <span>Accuracy</span>
                    <strong>{formatMetricPercentage(inspectedModel.metrics.accuracy)}</strong>
                  </div>
                  <div className="metric-item">
                    <span>Precision</span>
                    <strong>{formatMetricPercentage(inspectedModel.metrics.precision)}</strong>
                  </div>
                  <div className="metric-item">
                    <span>Recall</span>
                    <strong>{formatMetricPercentage(inspectedModel.metrics.recall)}</strong>
                  </div>
                  <div className="metric-item">
                    <span>F1 Score</span>
                    <strong>{formatMetricPercentage(inspectedModel.metrics.f1_score)}</strong>
                  </div>
                  <div className="metric-item">
                    <span>ROC-AUC</span>
                    <strong>{formatMetricPercentage(inspectedModel.metrics.roc_auc)}</strong>
                  </div>
                  <div className="metric-item">
                    <span>PR-AUC</span>
                    <strong>{formatMetricPercentage(inspectedModel.metrics.pr_auc)}</strong>
                  </div>
                </div>
              )}

              {inspectedModel.confusion_matrix && (
                <div className="confusion-matrix" style={{ marginTop: 18 }}>
                  <div className="matrix-corner"></div>
                  <div className="matrix-axis">Predicted: {inspectedModel.negative_label}</div>
                  <div className="matrix-axis">Predicted: {inspectedModel.positive_label}</div>

                  <div className="matrix-row-label">Actual: {inspectedModel.negative_label}</div>
                  <div className="matrix-cell true-value">
                    <strong>{inspectedModel.confusion_matrix.tn}</strong>
                    <span>True Negative</span>
                  </div>
                  <div className="matrix-cell false-value">
                    <strong>{inspectedModel.confusion_matrix.fp}</strong>
                    <span>False Positive</span>
                  </div>

                  <div className="matrix-row-label">Actual: {inspectedModel.positive_label}</div>
                  <div className="matrix-cell false-value">
                    <strong>{inspectedModel.confusion_matrix.fn}</strong>
                    <span>False Negative</span>
                  </div>
                  <div className="matrix-cell true-value">
                    <strong>{inspectedModel.confusion_matrix.tp}</strong>
                    <span>True Positive</span>
                  </div>
                </div>
              )}
            </>
          )}
        </section>
      )}

      {/* Step 4: Registered Models Version Table */}
      <section className="panel lab-panel">
        <div className="panel-heading">
          <div>
            <h3>4. Model Version Registry</h3>
            <p>Switch between the AI4I baseline and trained custom models</p>
          </div>
          <span className="panel-icon"><BrainCircuit size={18} /></span>
        </div>

        {modelInspectError && <div className="prediction-error">{modelInspectError}</div>}

        {models.length === 0 ? (
          <p className="lab-empty-note">No registered models found.</p>
        ) : (
          <div className="lab-table-wrap">
            <table className="lab-table">
              <thead>
                <tr>
                  <th>Model</th>
                  <th>Dataset</th>
                  <th>Target</th>
                  <th>Insights</th>
                  <th>Status</th>
                  <th>Actions</th>
                </tr>
              </thead>
              <tbody>
                {models.map((mdl) => {
                  const ds = datasetById[mdl.dataset_id];
                  const isActive = activeContext?.model_id === mdl.model_id;
                  return (
                    <tr key={mdl.model_id} className={isActive ? "lab-row--active" : ""}>
                      <td>
                        <strong>{mdl.name}</strong>
                        <div className="lab-cell-sub">
                          {mdl.version} · {mdl.is_baseline ? "AI4I Baseline" : "Custom"}
                        </div>
                      </td>
                      <td>
                        {ds ? `${ds.name} (v${ds.version})` : mdl.dataset_id}
                      </td>
                      <td>
                        {mdl.target_column} ({mdl.positive_label} vs {mdl.negative_label})
                      </td>
                      <td>
                        <span className={`lab-flag ${mdl.shap_supported ? "lab-flag--ok" : "lab-flag--warn"}`}>
                          {mdl.shap_supported ? "Supported" : "Unsupported"}
                        </span>
                      </td>
                      <td>
                        <span
                          className={`lab-flag ${
                            mdl.status === "completed"
                              ? "lab-flag--ok"
                              : mdl.status === "failed"
                                ? "lab-flag--err"
                                : "lab-flag--warn"
                          }`}
                        >
                          {mdl.status}
                        </span>
                      </td>
                      <td>
                        <div className="lab-row-actions">
                          <button
                            type="button"
                            className="explain-button explain-button--secondary"
                            onClick={() => handleInspectModel(mdl.model_id)}
                          >
                            Details
                          </button>
                          <button
                            type="button"
                            className="explain-button"
                            disabled={
                              isActive ||
                              mdl.status !== "completed" ||
                              activatingModelId === mdl.model_id
                            }
                            onClick={() => onActivateModel(mdl.model_id)}
                          >
                            {isActive
                              ? "Active"
                              : activatingModelId === mdl.model_id
                                ? "Activating..."
                                : "Activate"}
                          </button>
                        </div>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </section>
    </div>
  );
}
