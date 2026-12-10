import { AlertTriangle, CircleCheck, Layers } from "lucide-react";

const RELIABILITY_META = {
  strong: {
    label: "Strong Signal",
    badgeClass: "fm-reliability--strong",
  },
  weak: {
    label: "Low Reliability",
    badgeClass: "fm-reliability--weak",
  },
  unreliable: {
    label: "Unreliable Signal",
    badgeClass: "fm-reliability--unreliable",
  },
};

const CONCISE_MODE_WARNINGS = {
  TWF: "Limited examples and weak prediction performance. Treat this result with caution.",
  RNF: "Unpredictable random signal. Predictions are not actionable.",
};

export default function FailureModePanel({ data }) {
  if (!data || !Array.isArray(data.predictions)) {
    return null;
  }

  const activeModes = Array.isArray(data.predicted_modes)
    ? data.predicted_modes
    : [];

  return (
    <div className="fm-section">
      <div className="fm-header">
        <div>
          <h4>Failure Mode Analysis</h4>
          <p>
            Independent non-exclusive estimates; modes may coexist · Active:{" "}
            <strong>
              {activeModes.length > 0 ? activeModes.join(", ") : "None"}
            </strong>
          </p>
        </div>
        <span className="panel-icon">
          <Layers size={18} />
        </span>
      </div>

      <div className="fm-list">
        {data.predictions.map((mode) => {
          const rel = RELIABILITY_META[mode.reliability] || RELIABILITY_META.weak;
          const isWeakOrUnreliable = mode.reliability !== "strong";
          const warningMessage = CONCISE_MODE_WARNINGS[mode.code] || mode.warning;

          return (
            <div
              key={mode.code}
              className={`fm-row ${isWeakOrUnreliable ? "fm-row--caution" : ""} ${mode.predicted ? "fm-row--predicted" : ""}`}
            >
              <div className="fm-row-top">
                <div className="fm-row-identity">
                  <span className="fm-code-tag">{mode.code}</span>
                  <div>
                    <div className="fm-mode-name">{mode.name}</div>
                    <div className="fm-mode-metrics">
                      PR-AUC <strong>{mode.test_pr_auc.toFixed(3)}</strong>
                    </div>
                  </div>
                </div>

                <div className="fm-row-badges">
                  <span className={`fm-reliability-badge ${rel.badgeClass}`}>
                    {rel.label}
                  </span>
                  <span
                    className={`fm-status-badge ${mode.predicted ? "fm-status--predicted" : "fm-status--clear"}`}
                  >
                    {mode.predicted ? (
                      <>
                        <AlertTriangle size={13} />
                        Predicted
                      </>
                    ) : (
                      <>
                        <CircleCheck size={13} />
                        Not Predicted
                      </>
                    )}
                  </span>
                </div>
              </div>

              <div className="fm-bar-row">
                <div className="fm-bar-track">
                  <div
                    className={`fm-bar-fill ${
                      isWeakOrUnreliable
                        ? "fm-bar-fill--muted"
                        : mode.predicted
                          ? "fm-bar-fill--active"
                          : "fm-bar-fill--nominal"
                    }`}
                    style={{ width: `${Math.min(100, Math.max(0, mode.probability))}%` }}
                  />
                  <div
                    className="fm-threshold-marker"
                    style={{ left: `${mode.threshold * 100}%` }}
                    title={`Decision threshold: ${(mode.threshold * 100).toFixed(0)}% (${mode.threshold.toFixed(2)})`}
                  />
                </div>
                <div className="fm-prob-readout">
                  <strong>{mode.probability.toFixed(2)}%</strong>
                  <span>Threshold {(mode.threshold * 100).toFixed(0)}%</span>
                </div>
              </div>

              {warningMessage && (
                <div className="fm-mode-warning" role="note">
                  <AlertTriangle size={14} />
                  <span>{warningMessage}</span>
                </div>
              )}
            </div>
          );
        })}
      </div>

      <div className="shap-disclaimer">
        <AlertTriangle size={15} />
        <span>{data.synthetic_disclaimer}</span>
      </div>
    </div>
  );
}
