import { useCallback, useEffect, useState } from "react";
import {
  Activity,
  AlertTriangle,
  BrainCircuit,
  ChevronLeft,
  ChevronRight,
  CircleCheck,
  Clock,
  FileDown,
  Info,
  Layers,
  Search,
  Trash2,
} from "lucide-react";

import FailureModePanel from "../components/FailureModePanel.jsx";
import InputWarningsBanner from "../components/InputWarningsBanner.jsx";
import ShapExplanationPanel from "../components/ShapExplanationPanel.jsx";
import { downloadPredictionReport } from "../reportDownload.js";
import { formatCleanNumber, readApiErrorMessage } from "../validation.js";

const PAGE_SIZE = 15;

function formatTimestamp(isoString) {
  if (!isoString) return "—";
  const parsed = new Date(isoString);
  if (Number.isNaN(parsed.getTime())) {
    return String(isoString);
  }
  return parsed.toLocaleString("en-IN", {
    dateStyle: "medium",
    timeStyle: "short",
  });
}

function formatInputCellValue(val) {
  if (typeof val === "number") {
    return formatCleanNumber(val, 4);
  }
  if (val === null || val === undefined || val === "") {
    return "—";
  }
  return String(val);
}

export default function HistoryPage({ apiBaseUrl, activeContext }) {
  const [items, setItems] = useState([]);
  const [total, setTotal] = useState(0);
  const [offset, setOffset] = useState(0);
  const [hasMore, setHasMore] = useState(false);

  const [searchDraft, setSearchDraft] = useState("");
  const [appliedSearch, setAppliedSearch] = useState("");
  const [classFilter, setClassFilter] = useState("");
  const [typeFilter, setTypeFilter] = useState("");
  const [modelFilter, setModelFilter] = useState("");
  const [filterOptions, setFilterOptions] = useState({ models: [], datasets: [] });

  const [listLoading, setListLoading] = useState(true);
  const [listError, setListError] = useState("");

  const [selectedId, setSelectedId] = useState("");
  const [detail, setDetail] = useState(null);
  const [detailLoading, setDetailLoading] = useState(false);
  const [detailError, setDetailError] = useState("");

  const [confirmDeleteId, setConfirmDeleteId] = useState("");
  const [deleting, setDeleting] = useState(false);
  const [deleteError, setDeleteError] = useState("");

  const [attachShapLoading, setAttachShapLoading] = useState(false);
  const [attachFmLoading, setAttachFmLoading] = useState(false);
  const [attachError, setAttachError] = useState("");
  const [pdfLoading, setPdfLoading] = useState(false);
  const [pdfError, setPdfError] = useState("");

  const requestFilters = useCallback(async () => {
    const resp = await fetch(`${apiBaseUrl}/history/filters`);
    if (!resp.ok) {
      return null;
    }
    const data = await resp.json();
    return {
      models: Array.isArray(data.models) ? data.models : [],
      datasets: Array.isArray(data.datasets) ? data.datasets : [],
    };
  }, [apiBaseUrl]);

  const requestHistoryList = useCallback(async () => {
    const params = new URLSearchParams();
    params.set("limit", String(PAGE_SIZE));
    params.set("offset", String(offset));
    if (appliedSearch.trim()) params.set("q", appliedSearch.trim());
    if (classFilter) params.set("predicted_class", classFilter);
    if (typeFilter) params.set("prediction_type", typeFilter);
    if (modelFilter) params.set("model_id", modelFilter);

    const resp = await fetch(`${apiBaseUrl}/history?${params.toString()}`);
    if (!resp.ok) {
      throw new Error(await readApiErrorMessage(resp, "Failed to load prediction history"));
    }
    const data = await resp.json();
    return {
      items: Array.isArray(data.items) ? data.items : [],
      total: Number(data.total ?? 0),
      hasMore: Boolean(data.has_more),
    };
  }, [apiBaseUrl, offset, appliedSearch, classFilter, typeFilter, modelFilter]);

  const requestDetail = useCallback(
    async (predictionId) => {
      const resp = await fetch(`${apiBaseUrl}/history/${encodeURIComponent(predictionId)}`);
      if (!resp.ok) {
        throw new Error(await readApiErrorMessage(resp, "Failed to load prediction record"));
      }
      return resp.json();
    },
    [apiBaseUrl]
  );

  const reloadHistoryList = useCallback(async () => {
    setListLoading(true);
    setListError("");
    try {
      const payload = await requestHistoryList();
      setItems(payload.items);
      setTotal(payload.total);
      setHasMore(payload.hasMore);
    } catch (err) {
      setListError(
        err instanceof TypeError
          ? "Unable to reach the prediction history endpoint."
          : err instanceof Error && err.message
            ? err.message
            : "Failed to load prediction history."
      );
    } finally {
      setListLoading(false);
    }
  }, [requestHistoryList]);

  useEffect(() => {
    let cancelled = false;
    requestFilters()
      .then((opts) => {
        if (!cancelled && opts) {
          setFilterOptions(opts);
        }
      })
      .catch(() => {});
    return () => {
      cancelled = true;
    };
  }, [requestFilters]);

  useEffect(() => {
    let cancelled = false;
    requestHistoryList()
      .then((payload) => {
        if (!cancelled) {
          setItems(payload.items);
          setTotal(payload.total);
          setHasMore(payload.hasMore);
          setListError("");
          setListLoading(false);
        }
      })
      .catch((err) => {
        if (!cancelled) {
          setListError(
            err instanceof TypeError
              ? "Unable to reach the prediction history endpoint."
              : err instanceof Error && err.message
                ? err.message
                : "Failed to load prediction history."
          );
          setListLoading(false);
        }
      });
    return () => {
      cancelled = true;
    };
  }, [requestHistoryList]);

  useEffect(() => {
    if (!selectedId) {
      return undefined;
    }
    let cancelled = false;
    requestDetail(selectedId)
      .then((data) => {
        if (!cancelled) {
          setDetail(data);
          setDetailError("");
          setDetailLoading(false);
        }
      })
      .catch((err) => {
        if (!cancelled) {
          setDetailError(
            err instanceof TypeError
              ? "Unable to connect to the backend while loading record details."
              : err instanceof Error && err.message
                ? err.message
                : "Failed to load prediction record."
          );
          setDetailLoading(false);
        }
      });
    return () => {
      cancelled = true;
    };
  }, [selectedId, activeContext?.model_id, requestDetail]);

  const handleSelectRecord = (predictionId) => {
    setConfirmDeleteId("");
    setDeleteError("");
    setAttachError("");
    setPdfError("");
    setDetailError("");
    setDetailLoading(true);
    setSelectedId(predictionId);
  };

  const handleSearchSubmit = (e) => {
    e.preventDefault();
    const trimmed = searchDraft.trim();
    if (offset === 0 && appliedSearch === trimmed) {
      reloadHistoryList();
      return;
    }
    setListLoading(true);
    setOffset(0);
    setAppliedSearch(trimmed);
  };

  const handleResetFilters = () => {
    if (
      offset === 0 &&
      appliedSearch === "" &&
      classFilter === "" &&
      typeFilter === "" &&
      modelFilter === ""
    ) {
      setSearchDraft("");
      reloadHistoryList();
      return;
    }
    setListLoading(true);
    setSearchDraft("");
    setAppliedSearch("");
    setClassFilter("");
    setTypeFilter("");
    setModelFilter("");
    setOffset(0);
  };

  const handleConfirmDelete = async (predictionId) => {
    if (!predictionId || deleting) return;
    setDeleting(true);
    setDeleteError("");
    try {
      const resp = await fetch(`${apiBaseUrl}/history/${encodeURIComponent(predictionId)}`, {
        method: "DELETE",
      });
      if (!resp.ok) {
        throw new Error(await readApiErrorMessage(resp, "Failed to delete prediction record"));
      }
      setConfirmDeleteId("");
      setSelectedId("");
      setDetail(null);

      // Step back one page if deleting the last item on a non-first page
      if (items.length === 1 && offset > 0) {
        setListLoading(true);
        setOffset(Math.max(0, offset - PAGE_SIZE));
      } else {
        await reloadHistoryList();
      }
      const nextFilters = await requestFilters();
      if (nextFilters) {
        setFilterOptions(nextFilters);
      }
    } catch (err) {
      setDeleteError(
        err instanceof TypeError
          ? "Unable to reach the backend server while deleting record."
          : err instanceof Error && err.message
            ? err.message
            : "Delete failed."
      );
    } finally {
      setDeleting(false);
    }
  };

  const handleDownloadDetailPdf = async () => {
    if (!detail?.prediction_id || pdfLoading) return;
    setPdfLoading(true);
    setPdfError("");
    try {
      await downloadPredictionReport(apiBaseUrl, detail.prediction_id);
    } catch (err) {
      setPdfError(
        err instanceof TypeError
          ? "Unable to reach the backend server during PDF generation."
          : err instanceof Error && err.message
            ? err.message
            : "PDF report download failed."
      );
    } finally {
      setPdfLoading(false);
    }
  };

  const handleComputeAttachShap = async () => {
    if (!detail?.prediction_id || attachShapLoading) return;
    setAttachShapLoading(true);
    setAttachError("");
    try {
      const resp = await fetch(
        `${apiBaseUrl}/history/${encodeURIComponent(detail.prediction_id)}/shap`,
        { method: "POST" }
      );
      if (!resp.ok) {
        throw new Error(await readApiErrorMessage(resp, "Failed to compute SHAP explanation"));
      }
      const [updatedDetail] = await Promise.all([
        requestDetail(detail.prediction_id),
        reloadHistoryList(),
      ]);
      setDetail(updatedDetail);
    } catch (err) {
      setAttachError(
        err instanceof TypeError
          ? "Unable to reach the backend server during SHAP calculation."
          : err instanceof Error && err.message
            ? err.message
            : "Failed to attach SHAP explanation."
      );
    } finally {
      setAttachShapLoading(false);
    }
  };

  const handleComputeAttachFailureModes = async () => {
    if (!detail?.prediction_id || attachFmLoading) return;
    setAttachFmLoading(true);
    setAttachError("");
    try {
      const resp = await fetch(
        `${apiBaseUrl}/history/${encodeURIComponent(detail.prediction_id)}/failure-modes`,
        { method: "POST" }
      );
      if (!resp.ok) {
        throw new Error(await readApiErrorMessage(resp, "Failed to compute failure-mode analysis"));
      }
      const [updatedDetail] = await Promise.all([
        requestDetail(detail.prediction_id),
        reloadHistoryList(),
      ]);
      setDetail(updatedDetail);
    } catch (err) {
      setAttachError(
        err instanceof TypeError
          ? "Unable to reach the backend server during failure-mode analysis."
          : err instanceof Error && err.message
            ? err.message
            : "Failed to attach failure-mode analysis."
      );
    } finally {
      setAttachFmLoading(false);
    }
  };

  const pageStart = total === 0 ? 0 : offset + 1;
  const pageEnd = Math.min(offset + items.length, total);
  const hasFiltersApplied = Boolean(
    appliedSearch || classFilter || typeFilter || modelFilter
  );

  return (
    <div className="history-page">
      <section className="panel history-panel">
        <div className="panel-heading">
          <div>
            <h3>Saved Predictions</h3>
            <p>
              Persistent chronological audit trail across baseline AI4I 2020 and custom models.
            </p>
          </div>
          <span className="panel-icon"><Clock size={19} /></span>
        </div>

        <form className="history-toolbar" onSubmit={handleSearchSubmit}>
          <div className="history-search-box">
            <Search size={15} />
            <input
              type="text"
              placeholder="Search ID, dataset, model, label, or input value..."
              value={searchDraft}
              onChange={(e) => setSearchDraft(e.target.value)}
              aria-label="Search prediction history"
            />
          </div>

          <select
            aria-label="Filter by predicted class"
            value={classFilter}
            onChange={(e) => {
              setOffset(0);
              setClassFilter(e.target.value);
            }}
          >
            <option value="">All Predictions</option>
            <option value="Failure">Failure / Positive</option>
            <option value="Normal">Normal / Negative</option>
          </select>

          <select
            aria-label="Filter by source type"
            value={typeFilter}
            onChange={(e) => {
              setOffset(0);
              setTypeFilter(e.target.value);
            }}
          >
            <option value="">All Model Types</option>
            <option value="baseline_ai4i">AI4I 2020 Baseline</option>
            <option value="custom_binary">Custom Models</option>
          </select>

          <select
            aria-label="Filter by model version"
            value={modelFilter}
            onChange={(e) => {
              setOffset(0);
              setModelFilter(e.target.value);
            }}
          >
            <option value="">All Model Versions</option>
            {filterOptions.models.map((m) => (
              <option key={m.model_id} value={m.model_id}>
                {m.model_name} ({m.model_version})
              </option>
            ))}
          </select>

          <button type="submit" className="history-filter-btn">
            Apply
          </button>

          {hasFiltersApplied && (
            <button
              type="button"
              className="history-filter-btn history-filter-btn--ghost"
              onClick={handleResetFilters}
            >
              Reset
            </button>
          )}
        </form>

        {listError && (
          <div className="prediction-error" style={{ marginTop: 14 }}>
            {listError}
          </div>
        )}

        {listLoading ? (
          <div className="history-empty-state">
            <Activity size={18} className="spin-indicator" />
            <span>Loading prediction history...</span>
          </div>
        ) : items.length === 0 ? (
          <div className="history-empty-state">
            <span>
              {hasFiltersApplied
                ? "No saved predictions match the current search or filters."
                : "No predictions have been saved yet. Run a prediction on the Predictions page to record it automatically."}
            </span>
          </div>
        ) : (
          <>
            <div className="lab-table-wrap">
              <table className="lab-table history-table">
                <thead>
                  <tr>
                    <th>Timestamp</th>
                    <th>Dataset &amp; Model</th>
                    <th>Predicted Result</th>
                    <th>Failure Prob.</th>
                    <th>Analyses</th>
                    <th>Record ID</th>
                  </tr>
                </thead>
                <tbody>
                  {items.map((row) => {
                    const isPositive = row.predicted_class === "Failure";
                    const isSelected = selectedId === row.prediction_id;
                    return (
                      <tr
                        key={row.prediction_id}
                        className={`history-row ${isSelected ? "history-row--selected" : ""}`}
                        onClick={() => handleSelectRecord(row.prediction_id)}
                      >
                        <td>
                          <strong>{formatTimestamp(row.created_at)}</strong>
                          <div className="lab-cell-sub">
                            {row.is_baseline ? "AI4I Baseline" : "Custom Binary"}
                          </div>
                        </td>
                        <td>
                          <strong>{row.model_name} ({row.model_version})</strong>
                          <div className="lab-cell-sub">
                            {row.dataset_name} (v{row.dataset_version}) · Target: {row.target_column}
                          </div>
                        </td>
                        <td>
                          <span className={`history-status-pill ${isPositive ? "history-status-pill--failure" : "history-status-pill--normal"}`}>
                            {isPositive ? <AlertTriangle size={13} /> : <CircleCheck size={13} />}
                            {row.predicted_label || row.predicted_class}
                          </span>
                        </td>
                        <td>
                          <strong>{row.failure_probability.toFixed(2)}%</strong>
                          <div className="lab-cell-sub">
                            Threshold {(row.classification_threshold * 100).toFixed(0)}%
                          </div>
                        </td>
                        <td>
                          {row.has_shap && <span className="lab-flag lab-flag--ok">SHAP</span>}
                          {row.has_failure_modes && <span className="lab-flag lab-flag--ok">Modes</span>}
                          {row.warning_count > 0 && (
                            <span className="lab-flag lab-flag--warn">
                              {row.warning_count} warn
                            </span>
                          )}
                          {!row.has_shap && !row.has_failure_modes && row.warning_count === 0 && (
                            <span className="lab-muted-cell">Prediction only</span>
                          )}
                        </td>
                        <td className="history-id-cell">
                          <code>{row.prediction_id}</code>
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>

            <div className="history-pagination">
              <span>
                Showing {pageStart}–{pageEnd} of {total} saved prediction{total === 1 ? "" : "s"}
              </span>
              <div className="history-pagination-actions">
                <button
                  type="button"
                  className="history-filter-btn history-filter-btn--ghost"
                  onClick={() => setOffset(Math.max(0, offset - PAGE_SIZE))}
                  disabled={offset === 0 || listLoading}
                >
                  <ChevronLeft size={15} />
                  Previous
                </button>
                <button
                  type="button"
                  className="history-filter-btn history-filter-btn--ghost"
                  onClick={() => setOffset(offset + PAGE_SIZE)}
                  disabled={!hasMore || listLoading}
                >
                  Next
                  <ChevronRight size={15} />
                </button>
              </div>
            </div>
          </>
        )}
      </section>

      {selectedId && (
        <section className="panel history-detail-panel">
          <div className="panel-heading history-detail-header">
            <div>
              <h3>Prediction Snapshot · <code>{selectedId}</code></h3>
              <p>
                {detail
                  ? `Recorded ${formatTimestamp(detail.created_at)} · ${detail.model_name} (${detail.model_version}) on ${detail.dataset_name} (v${detail.dataset_version})`
                  : "Loading saved prediction details..."}
              </p>
            </div>

            {detail && (
              <div className="history-detail-actions">
                <button
                  type="button"
                  className="explain-button explain-button--pdf"
                  onClick={handleDownloadDetailPdf}
                  disabled={pdfLoading || deleting}
                  title="Download technical PDF report using saved historical values"
                >
                  <FileDown size={15} />
                  {pdfLoading ? "Generating PDF..." : "Download PDF Report"}
                </button>

                {confirmDeleteId !== detail.prediction_id && (
                  <button
                    type="button"
                    className="history-delete-btn"
                    onClick={() => {
                      setDeleteError("");
                      setConfirmDeleteId(detail.prediction_id);
                    }}
                    disabled={pdfLoading}
                  >
                    <Trash2 size={15} />
                    Delete Record
                  </button>
                )}
              </div>
            )}
          </div>

          {pdfError && (
            <div className="prediction-error" style={{ marginTop: 12 }}>
              {pdfError}
            </div>
          )}

          {detail && confirmDeleteId === detail.prediction_id && (
            <div className="history-confirm-delete" role="alert">
              <div>
                <strong>Delete prediction record {detail.prediction_id}?</strong>
                <span>
                  This permanently removes the saved prediction and any attached SHAP or failure-mode analyses.
                </span>
              </div>
              <div className="history-confirm-actions">
                <button
                  type="button"
                  className="history-delete-btn history-delete-btn--solid"
                  onClick={() => handleConfirmDelete(detail.prediction_id)}
                  disabled={deleting}
                >
                  {deleting ? "Deleting..." : "Confirm Delete"}
                </button>
                <button
                  type="button"
                  className="history-filter-btn history-filter-btn--ghost"
                  onClick={() => {
                    setConfirmDeleteId("");
                    setDeleteError("");
                  }}
                  disabled={deleting}
                >
                  Cancel
                </button>
              </div>
            </div>
          )}

          {deleteError && (
            <div className="prediction-error" style={{ marginTop: 12 }}>
              {deleteError}
            </div>
          )}

          {detailError && (
            <div className="prediction-error" style={{ marginTop: 14 }}>
              {detailError}
            </div>
          )}

          {detailLoading ? (
            <div className="history-empty-state">
              <Activity size={18} className="spin-indicator" />
              <span>Loading record snapshot...</span>
            </div>
          ) : detail ? (
            <div className="history-detail-body">
              {(!detail.model_is_currently_active || !detail.model_artifact_available) && (
                <div className="capability-disabled-note" role="note" style={{ marginTop: 0 }}>
                  <Info size={16} />
                  <span>
                    <strong>Historical Model Snapshot:</strong> This record displays the original prediction
                    generated by <strong>{detail.model_name} ({detail.model_version})</strong> on{" "}
                    <strong>{detail.dataset_name} (v{detail.dataset_version})</strong>. Historical predictions
                    are never recalculated when active models change.
                    {!detail.model_artifact_available &&
                      " The original trained model artifact is no longer available on disk, so new analyses cannot be attached."}
                  </span>
                </div>
              )}

              <div
                className={`result-status ${
                  detail.predicted_class === "Failure" ||
                  detail.input_status === "physically_inconsistent"
                    ? "failure"
                    : "normal"
                }`}
              >
                <div className="result-status-icon">
                  {detail.predicted_class === "Failure" ||
                  detail.input_status === "physically_inconsistent" ? (
                    <AlertTriangle size={23} />
                  ) : (
                    <CircleCheck size={23} />
                  )}
                </div>
                <div>
                  <h2>
                    {detail.is_baseline
                      ? detail.predicted_class === "Failure"
                        ? "Potential Machine Failure Detected"
                        : detail.input_status === "physically_inconsistent"
                          ? "Normal Model Output — Outside Expected Dataset Relationship"
                          : detail.input_status === "out_of_distribution"
                            ? "Machine Operating Normally (Out-of-Distribution Input)"
                            : "Machine Operating Normally"
                      : `Predicted ${detail.target_column}: ${detail.predicted_label}`}
                  </h2>
                  <span>
                    Threshold {(detail.classification_threshold * 100).toFixed(0)}% · Algorithm:{" "}
                    {detail.algorithm} · Type:{" "}
                    {detail.is_baseline ? "AI4I 2020 Baseline" : "Custom Binary Classification"}
                  </span>
                </div>
              </div>

              <div className="probability-section">
                <div className="probability-item">
                  <div className="probability-label">
                    <span>
                      {detail.is_baseline ? "Normal Probability" : `${detail.negative_label} Probability`}
                    </span>
                    <strong>{detail.normal_probability}%</strong>
                  </div>
                  <div className="probability-track">
                    <div
                      className="probability-fill normal"
                      style={{ width: `${detail.normal_probability}%` }}
                    />
                  </div>
                </div>

                <div className="probability-item">
                  <div className="probability-label">
                    <span>
                      {detail.is_baseline ? "Failure Probability" : `${detail.positive_label} Probability`}
                    </span>
                    <strong>{detail.failure_probability}%</strong>
                  </div>
                  <div className="probability-track">
                    <div
                      className="probability-fill failure"
                      style={{ width: `${detail.failure_probability}%` }}
                    />
                  </div>
                </div>
              </div>

              <div className="history-meta-grid">
                <div className="history-meta-item">
                  <span>DATASET IDENTITY</span>
                  <strong>{detail.dataset_name} (v{detail.dataset_version})</strong>
                  <small>{detail.dataset_id}</small>
                </div>
                <div className="history-meta-item">
                  <span>MODEL VERSION</span>
                  <strong>{detail.model_name} ({detail.model_version})</strong>
                  <small>{detail.model_id}</small>
                </div>
                <div className="history-meta-item">
                  <span>CLASSIFICATION THRESHOLD</span>
                  <strong>{(detail.classification_threshold * 100).toFixed(1)}%</strong>
                  <small>Raw p_thresh = {detail.classification_threshold}</small>
                </div>
                <div className="history-meta-item">
                  <span>INPUT STATUS</span>
                  <strong>{detail.input_status.replaceAll("_", " ")}</strong>
                  <small>{detail.warnings.length} validation notice(s)</small>
                </div>
              </div>

              <InputWarningsBanner
                warnings={detail.warnings}
                inputStatus={detail.input_status}
              />

              <div className="history-inputs-section">
                <h4>Recorded Input Parameters</h4>
                <div className="history-inputs-grid">
                  {Object.entries(detail.inputs || {}).map(([key, val]) => (
                    <div key={key} className="history-input-card">
                      <span>{key}</span>
                      <strong>{formatInputCellValue(val)}</strong>
                    </div>
                  ))}
                </div>
              </div>

              {attachError && (
                <div className="prediction-error">{attachError}</div>
              )}

              {detail.shap_explanation ? (
                <div className="history-analysis-block">
                  <div className="history-analysis-timestamp">
                    Attached SHAP explanation · Generated {formatTimestamp(detail.shap_generated_at)}
                  </div>
                  <ShapExplanationPanel explanation={detail.shap_explanation} />
                </div>
              ) : (
                <div className="history-missing-analysis">
                  <div>
                    <strong>SHAP Explanation Not Generated</strong>
                    <span>
                      {!detail.shap_supported
                        ? "SHAP explanations are unavailable or unsupported for this model."
                        : detail.model_is_currently_active &&
                            detail.model_artifact_available &&
                            activeContext?.shap_supported
                          ? "No SHAP explanation is attached to this saved record yet."
                          : "Switch back to this exact model version to compute and attach a SHAP explanation."}
                    </span>
                  </div>
                  {detail.shap_supported &&
                    detail.model_is_currently_active &&
                    detail.model_artifact_available &&
                    activeContext?.shap_supported && (
                      <button
                        type="button"
                        className="explain-button"
                        onClick={handleComputeAttachShap}
                        disabled={attachShapLoading}
                      >
                        <BrainCircuit size={15} />
                        {attachShapLoading ? "Computing SHAP..." : "Compute & Attach SHAP"}
                      </button>
                    )}
                </div>
              )}

              {detail.failure_modes ? (
                <div className="history-analysis-block">
                  <div className="history-analysis-timestamp">
                    Attached multi-label failure-mode analysis · Generated{" "}
                    {formatTimestamp(detail.failure_modes_generated_at)}
                  </div>
                  <FailureModePanel data={detail.failure_modes} />
                </div>
              ) : (
                <div className="history-missing-analysis">
                  <div>
                    <strong>Failure-Mode Analysis Not Available</strong>
                    <span>
                      {!detail.is_baseline
                        ? "Multi-label failure-mode prediction (HDF, PWF, OSF, TWF, RNF) is restricted to AI4I 2020 baseline records."
                        : detail.model_is_currently_active &&
                            activeContext?.failure_modes_supported
                          ? "Failure-mode analysis has not been run for this AI4I prediction yet."
                          : "Switch to the preserved AI4I 2020 baseline model to compute and attach failure-mode probabilities."}
                    </span>
                  </div>
                  {detail.is_baseline &&
                    detail.model_is_currently_active &&
                    activeContext?.failure_modes_supported && (
                      <button
                        type="button"
                        className="explain-button explain-button--secondary"
                        onClick={handleComputeAttachFailureModes}
                        disabled={attachFmLoading}
                      >
                        <Layers size={15} />
                        {attachFmLoading
                          ? "Analyzing Failure Modes..."
                          : "Analyze & Attach Failure Modes"}
                      </button>
                    )}
                </div>
              )}
            </div>
          ) : null}
        </section>
      )}
    </div>
  );
}
