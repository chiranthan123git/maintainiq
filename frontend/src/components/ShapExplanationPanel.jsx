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

  const towardsFailure = contributions.filter(
    (item) => item.direction === "increases_failure_risk"
  );
  const awayFromFailure = contributions.filter(
    (item) => item.direction === "decreases_failure_risk"
  );

  return (
    <div className="shap-section">
      <div className="shap-header">
        <div>
          <h4>SHAP Feature Contributions</h4>
          <p>
            {explanation.explained_class} · {explanation.output_scale} scale ·{" "}
            {explanation.background_sample_size}-sample stratified background
          </p>
        </div>
        <span className="panel-icon">
          <BrainCircuit size={18} />
        </span>
      </div>

      <div className="shap-summary-strip">
        <div className="shap-summary-item">
          <span>BASE VALUE (EXPECTED)</span>
          <strong>{explanation.base_value.toFixed(4)}</strong>
          <small>Background mean failure probability</small>
        </div>
        <div className="shap-summary-item">
          <span>MODEL OUTPUT PROBABILITY</span>
          <strong className="shap-highlight">
            {explanation.predicted_failure_probability_raw.toFixed(4)} ({explanation.failure_probability}%)
          </strong>
          <small>{explanation.explained_class}</small>
        </div>
        <div className="shap-summary-item">
          <span>BASE + SUM(SHAP)</span>
          <strong>{explanation.reconstructed_probability.toFixed(4)}</strong>
          <small>
            {explanation.additivity_verified
              ? `Verified (diff ${explanation.additivity_error.toExponential(2)})`
              : "Additivity check failed"}
          </small>
        </div>
      </div>

      <p className="shap-narrative">
        Starting from a background baseline probability of{" "}
        <strong>{explanation.base_value.toFixed(4)}</strong>, positive SHAP
        values push the failure probability higher and negative SHAP values pull
        it lower, reaching{" "}
        <strong>
          {explanation.predicted_failure_probability_raw.toFixed(4)}
        </strong>{" "}
        ({explanation.failure_probability}%).
      </p>

      <div className="shap-chart-box">
        <ResponsiveContainer width="100%" height={260}>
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
                "SHAP contribution (probability)",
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

      <div className="shap-drivers-grid">
        <div className="shap-driver-column">
          <div className="shap-driver-heading shap-driver-heading--positive">
            <ArrowUpRight size={15} />
            <span>Pushing Toward Failure (+)</span>
          </div>
          {towardsFailure.length > 0 ? (
            <ul className="shap-driver-list">
              {towardsFailure.map((item) => (
                <li key={item.feature}>
                  <span>
                    {item.display_name}{" "}
                    <small>({formatInputValue(item)})</small>
                  </span>
                  <strong className="shap-val-positive">
                    {formatSignedContribution(item.shap_value)}
                  </strong>
                </li>
              ))}
            </ul>
          ) : (
            <p className="shap-empty-note">
              No features pushed this prediction above baseline.
            </p>
          )}
        </div>

        <div className="shap-driver-column">
          <div className="shap-driver-heading shap-driver-heading--negative">
            <ArrowDownRight size={15} />
            <span>Pushing Away From Failure (-)</span>
          </div>
          {awayFromFailure.length > 0 ? (
            <ul className="shap-driver-list">
              {awayFromFailure.map((item) => (
                <li key={item.feature}>
                  <span>
                    {item.display_name}{" "}
                    <small>({formatInputValue(item)})</small>
                  </span>
                  <strong className="shap-val-negative">
                    {formatSignedContribution(item.shap_value)}
                  </strong>
                </li>
              ))}
            </ul>
          ) : (
            <p className="shap-empty-note">
              No features pulled this prediction below baseline.
            </p>
          )}
        </div>
      </div>

      <div className="shap-disclaimer">
        <AlertTriangle size={16} />
        <span>{explanation.disclaimer}</span>
      </div>
    </div>
  );
}
