import { useState } from "react";
import {
  Activity,
  AlertTriangle,
  ChartNoAxesCombined,
  CircleCheck,
  Database,
  Gauge,
  Layers,
  RefreshCw,
} from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  LabelList,
  Pie,
  PieChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

import { formatCleanNumber, readApiErrorMessage } from "../validation.js";

const tooltipStyle = {
  backgroundColor: "var(--surface)",
  borderColor: "var(--border)",
  borderRadius: "8px",
  color: "var(--text)",
  fontSize: "13px",
  boxShadow: "var(--shadow)",
  padding: "8px 12px",
};

function formatTimestamp(isoString) {
  if (!isoString) return "";
  const dt = new Date(isoString);
  if (Number.isNaN(dt.getTime())) return String(isoString);
  return dt.toLocaleString("en-IN", { dateStyle: "medium", timeStyle: "short" });
}

function formatStat(val, unit = "") {
  if (val === null || val === undefined || typeof val !== "number" || !Number.isFinite(val)) {
    return "—";
  }
  const clean = formatCleanNumber(val, 2);
  return unit ? `${clean} ${unit}` : clean;
}

export default function DataAnalyticsPage({ apiBaseUrl, activeContext }) {
  const [status, setStatus] = useState("idle"); // idle | loading | ready | error
  const [data, setData] = useState(null);
  const [error, setError] = useState("");
  const [regenerating, setRegenerating] = useState(false);
  const [selectedFeatureName, setSelectedFeatureName] = useState("");
  const [selectedCategoryName, setSelectedCategoryName] = useState("");

  const handleGenerate = async (forceRefresh = false) => {
    if (!activeContext) return;
    if (forceRefresh && status === "ready") {
      setRegenerating(true);
    } else {
      setStatus("loading");
    }
    setError("");

    try {
      const resp = await fetch(`${apiBaseUrl}/analytics/generate`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ force_refresh: Boolean(forceRefresh) }),
      });
      if (!resp.ok) {
        throw new Error(await readApiErrorMessage(resp, "Analytics generation failed"));
      }
      const payload = await resp.json();
      setData(payload);

      const firstNum = payload.numeric_features?.[0]?.feature || "";
      setSelectedFeatureName((prev) =>
        payload.numeric_features?.some((item) => item.feature === prev) ? prev : firstNum
      );

      const firstCat = payload.categorical_breakdowns?.[0]?.feature || "";
      setSelectedCategoryName((prev) =>
        payload.categorical_breakdowns?.some((item) => item.feature === prev) ? prev : firstCat
      );

      setStatus("ready");
    } catch (err) {
      setError(
        err instanceof TypeError
          ? "Unable to reach the backend analytics endpoint."
          : err instanceof Error && err.message
            ? err.message
            : "Analytics generation failed."
      );
      setStatus("error");
    } finally {
      setRegenerating(false);
    }
  };

  if (!activeContext) {
    return (
      <section className="panel analytics-loading-panel">
        <Activity size={20} className="spin-indicator" style={{ color: "var(--blue)" }} />
        <p>Connecting to active dataset and model context...</p>
      </section>
    );
  }

  if (status === "idle") {
    const schema = Array.isArray(activeContext.feature_schema) ? activeContext.feature_schema : [];
    const numericCount = schema.filter((f) => f.kind === "numeric").length;
    const catCount = schema.filter((f) => f.kind === "categorical").length;

    return (
      <section className="panel analytics-intro-card">
        <div className="panel-heading">
          <div>
            <h3>On-Demand Dataset Analytics</h3>
            <p>
              Compute distributions, class balance, and feature comparisons dynamically for the active dataset.
            </p>
          </div>
          <span className="panel-icon"><ChartNoAxesCombined size={20} /></span>
        </div>

        <div className="analytics-intro-meta">
          <div className="analytics-intro-stat">
            <span>ACTIVE DATASET</span>
            <strong>{activeContext.dataset_name} (v{activeContext.dataset_version})</strong>
          </div>
          <div className="analytics-intro-stat">
            <span>ACTIVE MODEL</span>
            <strong>{activeContext.model_name} ({activeContext.model_version})</strong>
          </div>
          <div className="analytics-intro-stat">
            <span>TARGET CLASSES</span>
            <strong>
              {activeContext.negative_label} vs {activeContext.positive_label}
            </strong>
          </div>
          <div className="analytics-intro-stat">
            <span>INCLUDED SCOPE</span>
            <strong>
              {numericCount} numeric{catCount > 0 ? ` · ${catCount} categorical` : ""}
              {activeContext.is_baseline ? " · AI4I failure modes" : ""}
            </strong>
          </div>
        </div>

        <div className="analytics-intro-actions">
          <button
            type="button"
            className="explain-button"
            onClick={() => handleGenerate(false)}
          >
            <ChartNoAxesCombined size={16} />
            Generate Analytics
          </button>
        </div>
      </section>
    );
  }

  if (status === "loading") {
    return (
      <section className="panel analytics-loading-panel">
        <Activity size={22} className="spin-indicator" style={{ color: "var(--blue)" }} />
        <p>
          Generating analytics for {activeContext.dataset_name} (v{activeContext.dataset_version})...
        </p>
      </section>
    );
  }

  if (status === "error" || !data) {
    return (
      <section className="panel analytics-intro-card">
        <div className="prediction-error" style={{ marginTop: 0 }}>
          <AlertTriangle size={18} />
          <span>{error || "Analytics are unavailable for the active dataset."}</span>
        </div>
        <div className="analytics-intro-actions">
          <button
            type="button"
            className="explain-button"
            onClick={() => handleGenerate(true)}
          >
            <RefreshCw size={15} />
            Retry Generation
          </button>
        </div>
      </section>
    );
  }

  const numericFeatures = Array.isArray(data.numeric_features) ? data.numeric_features : [];
  const categoricalBreakdowns = Array.isArray(data.categorical_breakdowns)
    ? data.categorical_breakdowns
    : [];
  const failureModes =
    data.is_baseline && Array.isArray(data.failure_modes) ? data.failure_modes : null;

  const activeNumeric =
    numericFeatures.find((nf) => nf.feature === selectedFeatureName) ||
    numericFeatures[0] ||
    null;

  const activeCategory =
    categoricalBreakdowns.find((cb) => cb.feature === selectedCategoryName) ||
    categoricalBreakdowns[0] ||
    null;

  const activeBins = activeNumeric?.bins || [];
  const maxBinCount = Math.max(...activeBins.map((b) => b.count), 1);
  const peakBin = activeBins.find((b) => b.count === maxBinCount);
  const maxCatRate = activeCategory
    ? Math.max(...activeCategory.categories.map((c) => c.failure_rate), 5)
    : 100;

  return (
    <div className="analytics-page">
      <div className="panel analytics-topbar-card">
        <div className="analytics-topbar-meta">
          <strong>
            {data.dataset_name} (v{data.dataset_version}) · Target: {data.target_column}
          </strong>
          <span>
            Generated {formatTimestamp(data.computed_at)}
            {data.cached ? " · Cached snapshot" : ""}
          </span>
        </div>
        <button
          type="button"
          className="explain-button explain-button--secondary"
          onClick={() => handleGenerate(true)}
          disabled={regenerating}
        >
          <RefreshCw size={15} className={regenerating ? "spin-indicator" : ""} />
          {regenerating ? "Regenerating..." : "Regenerate Analytics"}
        </button>
      </div>

      <section className="kpi-grid">
        <div className="kpi-card kpi-card--cyan">
          <div className="kpi-top">
            <span>USABLE RECORDS</span>
            <Database size={18} />
          </div>
          <h2>{data.usable_records.toLocaleString("en-IN")}</h2>
          <div className="kpi-bottom">
            {data.dropped_target_rows > 0
              ? `${data.dropped_target_rows.toLocaleString("en-IN")} dropped target rows`
              : `${data.total_records.toLocaleString("en-IN")} total records`}
          </div>
        </div>

        <div className="kpi-card kpi-card--green">
          <div className="kpi-top">
            <span>{data.negative_label.toUpperCase()}</span>
            <CircleCheck size={18} className="success-icon" />
          </div>
          <h2>{data.normal_records.toLocaleString("en-IN")}</h2>
          <div className="kpi-bottom">{data.normal_percentage}% of usable records</div>
        </div>

        <div className="kpi-card kpi-card--amber">
          <div className="kpi-top">
            <span>{data.positive_label.toUpperCase()}</span>
            <AlertTriangle size={18} className="warning-icon" />
          </div>
          <h2>{data.failure_records.toLocaleString("en-IN")}</h2>
          <div className="kpi-bottom">{data.failure_percentage}% of usable records</div>
        </div>

        <div className="kpi-card kpi-card--muted">
          <div className="kpi-top">
            <span>{data.positive_label.toUpperCase()} RATE</span>
            <Activity size={18} />
          </div>
          <h2>{data.failure_percentage}%</h2>
          <div className="kpi-bottom">
            {data.duplicate_rows > 0
              ? `${data.duplicate_rows.toLocaleString("en-IN")} duplicate row(s)`
              : "No duplicate rows"}
          </div>
        </div>
      </section>

      <div className={activeCategory ? "analytics-grid-2col" : "analytics-single-col"}>
        <section className="panel analytics-panel">
          <div className="panel-heading">
            <div>
              <h3>Target Class Balance &amp; Insights</h3>
              <p>{data.negative_label} vs {data.positive_label} distribution</p>
            </div>
            <span className="panel-icon"><Database size={18} /></span>
          </div>

          <div className="analytics-balance-row">
            <div className="analytics-balance-donut">
              <ResponsiveContainer width="100%" height={180}>
                <PieChart>
                  <Pie
                    data={data.class_distribution}
                    dataKey="count"
                    nameKey="label"
                    innerRadius={52}
                    outerRadius={74}
                    paddingAngle={2}
                  >
                    {data.class_distribution.map((entry) => (
                      <Cell key={entry.key} fill={entry.color} stroke="none" />
                    ))}
                  </Pie>
                  <Tooltip
                    formatter={(val, name) => [val.toLocaleString("en-IN"), name]}
                    contentStyle={tooltipStyle}
                    itemStyle={{ color: "var(--text)" }}
                  />
                </PieChart>
              </ResponsiveContainer>
            </div>

            <div className="analytics-balance-legend">
              {data.class_distribution.map((entry) => (
                <div className="analytics-balance-item" key={entry.key}>
                  <div>
                    <span className="analytics-dot" style={{ background: entry.color }} />
                    <strong>{entry.label}</strong>
                  </div>
                  <div>
                    <strong>{entry.count.toLocaleString("en-IN")}</strong>
                    <small>{entry.percentage}%</small>
                  </div>
                </div>
              ))}
            </div>
          </div>

          {Array.isArray(data.insights) && data.insights.length > 0 && (
            <ul className="analytics-insights-list">
              {data.insights.map((insight, idx) => (
                <li key={idx}>{insight}</li>
              ))}
            </ul>
          )}
        </section>

        {activeCategory && (
          <section className="panel analytics-panel">
            <div className="panel-heading">
              <div>
                <h3>{activeCategory.display_name} Breakdown</h3>
                <p>{data.positive_label} rate and volume across categories</p>
              </div>
              <span className="panel-icon"><Layers size={18} /></span>
            </div>

            {categoricalBreakdowns.length > 1 && (
              <div className="parameter-tabs">
                {categoricalBreakdowns.map((bd) => (
                  <button
                    key={bd.feature}
                    type="button"
                    className={`param-tab ${activeCategory.feature === bd.feature ? "param-tab--active" : ""}`}
                    onClick={() => setSelectedCategoryName(bd.feature)}
                  >
                    {bd.display_name}
                  </button>
                ))}
              </div>
            )}

            <div className="chart-responsive-box" style={{ height: 190, marginTop: 12 }}>
              <ResponsiveContainer width="100%" height="100%">
                <BarChart
                  layout="vertical"
                  data={activeCategory.categories}
                  margin={{ top: 8, right: 52, left: 5, bottom: 0 }}
                >
                  <CartesianGrid strokeDasharray="3 3" stroke="var(--border)" horizontal={false} />
                  <XAxis
                    type="number"
                    domain={[0, Math.ceil(maxCatRate * 1.15)]}
                    tickFormatter={(v) => `${v}%`}
                    stroke="var(--muted)"
                    tick={{ fill: "var(--muted)", fontSize: 12 }}
                  />
                  <YAxis
                    type="category"
                    dataKey="label"
                    stroke="var(--muted)"
                    tick={{ fill: "var(--text)", fontSize: 12, fontWeight: 600 }}
                    width={92}
                  />
                  <Tooltip
                    cursor={{ fill: "rgba(148, 163, 184, 0.14)" }}
                    formatter={(val) => [`${val}%`, `${data.positive_label} Rate`]}
                    contentStyle={tooltipStyle}
                    itemStyle={{ color: "var(--text)" }}
                    labelStyle={{ color: "var(--text)", fontWeight: 600 }}
                  />
                  <Bar dataKey="failure_rate" radius={[0, 4, 4, 0]} maxBarSize={22}>
                    {activeCategory.categories.map((entry, idx) => (
                      <Cell
                        key={entry.value}
                        fill={idx === 0 && entry.failure_rate > data.failure_percentage ? "var(--amber)" : "var(--blue)"}
                      />
                    ))}
                    <LabelList
                      dataKey="failure_rate"
                      position="right"
                      formatter={(v) => `${v}%`}
                      fill="var(--text)"
                      fontSize={12}
                      fontWeight={700}
                    />
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>

            <div className="analytics-product-specs">
              {activeCategory.categories.slice(0, 6).map((cat) => (
                <div className="product-spec-row" key={cat.value}>
                  <div className="product-spec-title">
                    <strong>{cat.label}</strong>
                    <span>
                      {cat.normal_count.toLocaleString("en-IN")} {data.negative_label} ·{" "}
                      {cat.failure_count.toLocaleString("en-IN")} {data.positive_label}
                    </span>
                  </div>
                  <div className="product-spec-metric">
                    <strong>{cat.failure_rate}%</strong>
                    <span>{cat.total.toLocaleString("en-IN")} rows</span>
                  </div>
                </div>
              ))}
            </div>
          </section>
        )}
      </div>

      {activeNumeric && (
        <section className="panel analytics-panel">
          <div className="panel-heading">
            <div>
              <h3>Numeric Feature Distributions &amp; Class Comparison</h3>
              <p>Empirical histograms and {data.negative_label} vs {data.positive_label} summary metrics</p>
            </div>
            <span className="panel-icon"><Gauge size={18} /></span>
          </div>

          <div className="parameter-tabs">
            {numericFeatures.map((nf) => (
              <button
                key={nf.feature}
                type="button"
                className={`param-tab ${activeNumeric.feature === nf.feature ? "param-tab--active" : ""}`}
                onClick={() => setSelectedFeatureName(nf.feature)}
              >
                <span>{nf.display_name}</span>
                {nf.unit && <span className="param-tab-unit">[{nf.unit}]</span>}
              </button>
            ))}
          </div>

          <div className="histogram-chart-wrapper">
            <div className="histogram-meta-header">
              <div>
                <span className="histogram-title">{activeNumeric.display_name}</span>
                <span className="histogram-subtitle">
                  {activeBins.length}-bin histogram · {activeNumeric.count.toLocaleString("en-IN")} finite values
                  {activeNumeric.missing_count > 0 ? ` (${activeNumeric.missing_count} missing)` : ""}
                </span>
              </div>
              {peakBin && (
                <div className="histogram-peak-badge">
                  <span>PEAK BIN:</span>
                  <strong>
                    {peakBin.range} ({peakBin.count.toLocaleString("en-IN")} · {peakBin.percentage}%)
                  </strong>
                </div>
              )}
            </div>

            <div className="chart-responsive-box" style={{ height: 250, marginTop: 14 }}>
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={activeBins} margin={{ top: 20, right: 15, left: -5, bottom: 25 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="var(--border)" vertical={false} />
                  <XAxis
                    dataKey="range"
                    stroke="var(--muted)"
                    tick={{ fill: "var(--muted)", fontSize: 11 }}
                    angle={-15}
                    textAnchor="end"
                    height={44}
                  />
                  <YAxis stroke="var(--muted)" tick={{ fill: "var(--muted)", fontSize: 12 }} />
                  <Tooltip
                    cursor={{ fill: "rgba(148, 163, 184, 0.14)" }}
                    formatter={(val, _name, props) => {
                      const p = props?.payload;
                      if (!p) return [val, "Count"];
                      return [
                        `${p.count.toLocaleString("en-IN")} (${p.normal_count.toLocaleString("en-IN")} ${data.negative_label}, ${p.failure_count.toLocaleString("en-IN")} ${data.positive_label})`,
                        "Records",
                      ];
                    }}
                    contentStyle={tooltipStyle}
                    itemStyle={{ color: "var(--text)" }}
                    labelStyle={{ color: "var(--text)", fontWeight: 600 }}
                  />
                  <Bar dataKey="count" radius={[4, 4, 0, 0]} maxBarSize={48}>
                    {activeBins.map((entry, idx) => (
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

            <div className="analytics-comparison-grid">
              <div className="spec-strip-card">
                <span className="spec-label">MINIMUM</span>
                <span className="spec-val">{formatStat(activeNumeric.minimum, activeNumeric.unit)}</span>
              </div>
              <div className="spec-strip-card">
                <span className="spec-label">OVERALL AVERAGE</span>
                <span className="spec-val">{formatStat(activeNumeric.average, activeNumeric.unit)}</span>
              </div>
              <div className="spec-strip-card">
                <span className="spec-label">MAXIMUM</span>
                <span className="spec-val">{formatStat(activeNumeric.maximum, activeNumeric.unit)}</span>
              </div>
              <div className="spec-strip-card">
                <span className="spec-label">{data.negative_label.toUpperCase()} AVG / MEDIAN</span>
                <span className="spec-val">
                  {formatStat(activeNumeric.normal_average)} / {formatStat(activeNumeric.normal_median)}
                  {activeNumeric.unit ? ` ${activeNumeric.unit}` : ""}
                </span>
              </div>
              <div className="spec-strip-card">
                <span className="spec-label">{data.positive_label.toUpperCase()} AVG / MEDIAN</span>
                <span className="spec-val highlight">
                  {formatStat(activeNumeric.failure_average)} / {formatStat(activeNumeric.failure_median)}
                  {activeNumeric.unit ? ` ${activeNumeric.unit}` : ""}
                </span>
              </div>
            </div>
          </div>
        </section>
      )}

      {numericFeatures.length === 0 && categoricalBreakdowns.length === 0 && (
        <section className="panel analytics-panel">
          <div className="analytics-empty-note">
            No numeric or low-cardinality categorical feature distributions are supported for the current dataset.
          </div>
        </section>
      )}

      {failureModes && (
        <section className="panel analytics-panel">
          <div className="panel-heading">
            <div>
              <h3>AI4I 2020 Failure Mode Breakdown</h3>
              <p>
                {Number(data.total_mode_events ?? 0).toLocaleString("en-IN")} total failure-mode occurrences across{" "}
                {data.failure_records.toLocaleString("en-IN")} failed records (modes can coexist)
              </p>
            </div>
            <span className="panel-icon"><AlertTriangle size={18} /></span>
          </div>

          <div className="chart-responsive-box" style={{ height: 240, marginTop: 14 }}>
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={failureModes} margin={{ top: 20, right: 15, left: -5, bottom: 10 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="var(--border)" vertical={false} />
                <XAxis
                  dataKey="code"
                  stroke="var(--muted)"
                  tick={{ fill: "var(--text)", fontSize: 12, fontWeight: 700 }}
                />
                <YAxis stroke="var(--muted)" tick={{ fill: "var(--muted)", fontSize: 12 }} />
                <Tooltip
                  cursor={{ fill: "rgba(148, 163, 184, 0.14)" }}
                  formatter={(val, _name, props) => [
                    `${val} (${props?.payload?.share_of_events ?? 0}% of mode events)`,
                    props?.payload?.name || "Occurrences",
                  ]}
                  contentStyle={tooltipStyle}
                  itemStyle={{ color: "var(--text)" }}
                  labelStyle={{ color: "var(--text)", fontWeight: 600 }}
                />
                <Bar dataKey="count" radius={[4, 4, 0, 0]} maxBarSize={48}>
                  {failureModes.map((mode, idx) => (
                    <Cell key={mode.code} fill={idx === 0 ? "var(--amber)" : "var(--blue)"} />
                  ))}
                  <LabelList
                    dataKey="count"
                    position="top"
                    fill="var(--text)"
                    fontSize={12}
                    fontWeight={700}
                  />
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>

          <div className="failure-modes-legend-grid">
            {failureModes.map((mode, idx) => (
              <div className={`failure-mode-card ${idx === 0 ? "failure-mode-card--peak" : ""}`} key={mode.code}>
                <div className="failure-mode-card-header">
                  <span className="failure-mode-code">{mode.code}</span>
                  <strong className="failure-mode-count">{mode.count}</strong>
                </div>
                <div className="failure-mode-card-name">{mode.name}</div>
                <div className="failure-mode-card-share">{mode.share_of_events}% of mode events</div>
              </div>
            ))}
          </div>
        </section>
      )}
    </div>
  );
}
