import { AlertTriangle, BrainCircuit, ArrowUpRight, ArrowDownRight } from "lucide-react";
import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Cell,
  ReferenceLine,
  ResponsiveContainer,
} from "recharts";

const tooltipStyle = {
  backgroundColor: "var(--surface)",
  borderColor: "var(--border)",
  borderRadius: "8px",
  color: "var(--text)",
  fontSize: "13px",
  boxShadow: "var(--shadow)",
  padding: "8px 12px",
};

function formatSignedContribution(value) {
  const num = Number(value);
  if (!Number.isFinite(num)) return "0.0000";
  const prefix = num > 0 ? "+" : "";
  return `${prefix}${num.toFixed(4)}`;
}

function formatInputValue(item) {
  if (item.feature === "Type" && item.unit === "category") {
    return `Type ${item.input_value}`;
  }
  const num = typeof item.input_value === "number" ? Number(item.input_value.toFixed(6)) : item.input_value;
  if (item.unit && item.unit !== "category") {
    return `${num} ${item.unit}`;
  }
  return `${num}`;
}

function formatInsightsDisclaimer(disclaimer) {
  if (!disclaimer) {
    return "Diagnostic Insights explain how the model arrived at its prediction. These contributions describe model behaviour and do not establish physical causes of machine failure.";
  }
  return String(disclaimer).replace(/\bSHAP explains\b/, "Diagnostic Insights explain");
}

export default function ShapExplanationPanel({ explanation }) {
  if (!explanation) {
    return null;
  }

  const contributions = Array.isArray(explanation.contributions)
    ? explanation.contributions
    : [];

  const chartData = contributions.map((item) => ({
    label: `${item.display_name} (${formatInputValue(item)})`,
    display_name: item.display_name,
    input_display: formatInputValue(item),
    shap_value: item.shap_value,
    direction: item.direction,
  }));

  const maxAbs = Math.max(
    0.05,
    ...contributions.map((item) => Math.abs(Number(item.shap_value) || 0))
  );
  const domainLimit = Number((maxAbs * 1.15).toFixed(4));

  const topRiskDriver = contributions
    .filter((item) => item.direction === "increases_failure_risk")
    .sort((a, b) => Math.abs(Number(b.shap_value) || 0) - Math.abs(Number(a.shap_value) || 0))[0];
  const topProtectiveDriver = contributions
    .filter((item) => item.direction === "decreases_failure_risk")
    .sort((a, b) => Math.abs(Number(b.shap_value) || 0) - Math.abs(Number(a.shap_value) || 0))[0];

  return (
    <div className="shap-section">
      <div className="shap-header">
        <div>
          <h4>Diagnostic Insights</h4>
          <p>Key factors influencing the predicted machine condition.</p>
        </div>
        <span className="panel-icon">
          <BrainCircuit size={18} />
        </span>
      </div>

      <div className="shap-summary-strip">
        <div className="shap-summary-item">
          <span>BASE VALUE</span>
          <strong>{explanation.base_value.toFixed(4)}</strong>
        </div>
        <div className="shap-summary-item">
          <span>MODEL OUTPUT</span>
          <strong className="shap-highlight">
            {explanation.predicted_failure_probability_raw.toFixed(4)} ({explanation.failure_probability}%)
          </strong>
        </div>
        <div className="shap-summary-item">
          <span>BASE + CONTRIBUTIONS</span>
          <strong>{explanation.reconstructed_probability.toFixed(4)}</strong>
          <small className={explanation.additivity_verified ? "shap-verified-ok" : "shap-verified-err"}>
            {explanation.additivity_verified
              ? `Verified (diff ${explanation.additivity_error.toExponential(1)})`
              : "Additivity check failed"}
          </small>
        </div>
      </div>

      <div className="shap-chart-box">
        <ResponsiveContainer width="100%" height={248}>
          <BarChart
            layout="vertical"
            data={chartData}
            margin={{ top: 8, right: 24, left: 12, bottom: 8 }}
          >
            <CartesianGrid
              strokeDasharray="3 3"
              stroke="var(--border)"
              horizontal={false}
            />
            <XAxis
              type="number"
              domain={[-domainLimit, domainLimit]}
              tickFormatter={(v) => formatSignedContribution(v)}
              stroke="var(--muted)"
              tick={{ fill: "var(--muted)", fontSize: 11 }}
            />
            <YAxis
              type="category"
              dataKey="label"
              width={195}
              stroke="var(--muted)"
              tick={{ fill: "var(--text)", fontSize: 12, fontWeight: 500 }}
            />
            <ReferenceLine x={0} stroke="var(--muted)" strokeWidth={1.5} />
            <Tooltip
              formatter={(value) => [
                formatSignedContribution(value),
                "Feature contribution (probability)",
              ]}
              contentStyle={tooltipStyle}
              itemStyle={{ color: "var(--text)" }}
              labelStyle={{ color: "var(--text)", fontWeight: 600 }}
            />
            <Bar dataKey="shap_value" radius={[3, 3, 3, 3]} maxBarSize={22}>
              {chartData.map((entry) => (
                <Cell
                  key={entry.label}
                  fill={
                    entry.shap_value > 0
                      ? "var(--amber)"
                      : entry.shap_value < 0
                        ? "var(--green)"
                        : "var(--muted)"
                  }
                />
              ))}
            </Bar>
          </BarChart>
        </ResponsiveContainer>
      </div>

      <div className="shap-driver-strip">
        <div className="shap-driver-chip shap-driver-chip--positive">
          <ArrowUpRight size={14} />
          <span>Increases failure risk:</span>
          {topRiskDriver ? (
            <strong>
              {topRiskDriver.display_name} ({formatSignedContribution(topRiskDriver.shap_value)})
            </strong>
          ) : (
            <span className="shap-empty-note">None</span>
          )}
        </div>
        <div className="shap-driver-chip shap-driver-chip--negative">
          <ArrowDownRight size={14} />
          <span>Decreases failure risk:</span>
          {topProtectiveDriver ? (
            <strong>
              {topProtectiveDriver.display_name} ({formatSignedContribution(topProtectiveDriver.shap_value)})
            </strong>
          ) : (
            <span className="shap-empty-note">None</span>
          )}
        </div>
      </div>

      <div className="shap-disclaimer">
        <AlertTriangle size={15} />
        <span>{formatInsightsDisclaimer(explanation.disclaimer)}</span>
      </div>
    </div>
  );
}
