
import { useState, useEffect } from "react";
import {
  Activity, LayoutDashboard, Cpu, ShieldAlert, ChartNoAxesCombined,
  Search, Bell, Sun, Moon, ChevronDown, Menu, Factory,
  ArrowUpRight, Gauge, CircleCheck, AlertTriangle, Zap,
  Database, BrainCircuit
} from "lucide-react";

import {
  PieChart, Pie, Cell, ResponsiveContainer, Tooltip
} from "recharts";

import "./App.css";
const API_BASE_URL = import.meta.env.VITE_API_URL || "http://127.0.0.1:8000";
const navigation = [
  { name: "Overview", icon: LayoutDashboard },
  { name: "Predictions", icon: Cpu },
  { name: "Risk Assessment", icon: ShieldAlert },
  { name: "Data Analytics", icon: ChartNoAxesCombined },
];

const dataset = [
  { name: "Normal", value: 9661, color: "#3B82F6" },
  { name: "Failure", value: 339, color: "#F59E0B" },
];

const metrics = [
  { name: "Accuracy", value: "97.35%" },
  { name: "Precision", value: "58.24%" },
  { name: "Recall", value: "77.94%" },
  { name: "F1 Score", value: "66.67%" },
  { name: "ROC-AUC", value: "96.69%" },
  { name: "PR-AUC", value: "75.43%" },
];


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
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  const handleChange = (e) => {
    const { name, value } = e.target;

    setForm((previous) => ({
      ...previous,
      [name]: value,
    }));
  };

  const handlePredict = async (e) => {
    e.preventDefault();
    setLoading(true);
    setError("");
    setResult(null);

    try {
      const response = await fetch(`${API_BASE_URL}/predict`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          product_type: form.product_type,
          air_temp: Number(form.air_temp),
          process_temp: Number(form.process_temp),
          rotational_speed: Number(form.rotational_speed),
          torque: Number(form.torque),
          tool_wear: Number(form.tool_wear),
        }),
      });

      if (!response.ok) {
        throw new Error(`API error: ${response.status}`);
      }

      const data = await response.json();
      setResult(data);
    } catch (err) {
      setError(
        "Unable to connect to the prediction server. Make sure FastAPI is running on port 8000."
      );
    } finally {
      setLoading(false);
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

          <div className={`result-status ${result.predicted_class === "Failure" ? "failure" : "normal"}`}>
            <div className="result-status-icon">
              {result.predicted_class === "Failure"
                ? <AlertTriangle size={23} />
                : <CircleCheck size={23} />}
            </div>

            <div>
              <h2>
                {result.predicted_class === "Failure"
                  ? "Potential Machine Failure Detected"
                  : "Machine Operating Normally"}
              </h2>
              <span>
                {result.predicted_class === "Failure"
                  ? "The model has identified a potential failure condition."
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
    setLoading(true);
    setError("");
    setResult(null);

    try {
      const response = await fetch(`${API_BASE_URL}/predict`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          product_type: form.product_type,
          air_temp: Number(form.air_temp),
          process_temp: Number(form.process_temp),
          rotational_speed: Number(form.rotational_speed),
          torque: Number(form.torque),
          tool_wear: Number(form.tool_wear),
        }),
      });

      if (!response.ok) {
        throw new Error("Prediction request failed");
      }

      setResult(await response.json());
    } catch {
      setError("Could not connect to the prediction server. Check that FastAPI is running.");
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
        <div className="prediction-result">
          <div className="result-heading">
            <div>
              <h3>Risk Assessment Result</h3>
              <p>Based on the model's prediction</p>
            </div>
            <span className="panel-icon"><Activity size={19} /></span>
          </div>

          <div className={`result-status ${result.predicted_class === "Failure" ? "failure" : "normal"}`}>
            <div className="result-status-icon">
              {result.predicted_class === "Failure"
                ? <AlertTriangle size={23} />
                : <CircleCheck size={23} />}
            </div>
            <div>
              <h2>
                {result.predicted_class === "Failure"
                  ? "Potential Failure Detected"
                  : "Normal Operating Condition"}
              </h2>
              <span>
                {result.predicted_class === "Failure"
                  ? "The model predicts a potential equipment failure."
                  : "The model predicts normal equipment operation."}
              </span>
            </div>
          </div>

          <div className="probability-section">
            <div className="probability-item">
              <div className="probability-label">
                <span>Failure Probability</span>
                <strong>{result.failure_probability}%</strong>
              </div>
              <div className="probability-track">
                <div className="probability-fill failure" style={{ width: `${result.failure_probability}%` }} />
              </div>
            </div>

            <div className="probability-item">
              <div className="probability-label">
                <span>Normal Probability</span>
                <strong>{result.normal_probability}%</strong>
              </div>
              <div className="probability-track">
                <div className="probability-fill normal" style={{ width: `${result.normal_probability}%` }} />
              </div>
            </div>
          </div>

          <div className="result-footer">
            <span>Product Type: <strong>{result.product_type}</strong></span>
            <span>Model: <strong>Random Forest</strong></span>
          </div>

          <p className="performance-note">
            <AlertTriangle size={15} />
            This is a model-based estimate, not a guarantee of actual equipment condition.
          </p>
        </div>
      )}
    </section>
  );
}


function DataAnalyticsPage() {
  const [data, setData] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  useEffect(() => {
    const fetchAnalytics = async () => {
      try {
        const response = await fetch(`${API_BASE_URL}/analytics`);

        if (!response.ok) {
          throw new Error("Analytics API request failed");
        }

        const result = await response.json();
        setData(result);
      } catch (err) {
        setError("Unable to load analytics. Check whether FastAPI is running.");
      } finally {
        setLoading(false);
      }
    };

    fetchAnalytics();
  }, []);

  if (loading) {
    return <section className="panel"><p>Loading dataset analytics...</p></section>;
  }

  if (error) {
    return <section className="panel prediction-error">{error}</section>;
  }

  const failureModes = Object.entries(data.failure_modes);

  const parameters = Object.entries(data.operating_parameters);

  return (
    <div className="analytics-page">

      <section className="kpi-grid">
        <div className="kpi-card">
          <div className="kpi-top">
            <span>TOTAL RECORDS</span>
            <Database size={18} />
          </div>
          <h2>{data.total_records.toLocaleString("en-IN")}</h2>
          <div className="kpi-bottom">Dataset observations</div>
        </div>

        <div className="kpi-card">
          <div className="kpi-top">
            <span>NORMAL RECORDS</span>
            <CircleCheck size={18} className="success-icon" />
          </div>
          <h2>{data.normal_records.toLocaleString("en-IN")}</h2>
          <div className="kpi-bottom">Normal machine observations</div>
        </div>

        <div className="kpi-card">
          <div className="kpi-top">
            <span>FAILURE RECORDS</span>
            <AlertTriangle size={18} className="warning-icon" />
          </div>
          <h2>{data.failure_records.toLocaleString("en-IN")}</h2>
          <div className="kpi-bottom">Detected failure observations</div>
        </div>

        <div className="kpi-card">
          <div className="kpi-top">
            <span>FAILURE RATE</span>
            <Activity size={18} />
          </div>
          <h2>{data.failure_percentage}%</h2>
          <div className="kpi-bottom">Percentage of total records</div>
        </div>
      </section>

      

      <section className="panel analytics-panel">

        <div className="panel-heading">
          <div>
            <h3>Product Type Analysis</h3>
            <p>Failure distribution across product categories</p>
          </div>
          <span className="panel-icon"><Factory size={19} /></span>
        </div>

        <div className="analytics-table">
          <div className="analytics-table-row analytics-table-header">
            <span>Product Type</span>
            <span>Total Records</span>
            <span>Failures</span>
            <span>Failure Rate</span>
          </div>

          {data.product_analysis.map((item) => (
            <div className="analytics-table-row" key={item.type}>
              <strong>{item.type}</strong>
              <span>{item.total.toLocaleString("en-IN")}</span>
              <span>{item.failures}</span>
              <strong>{item.failure_rate}%</strong>
            </div>
          ))}
        </div>
          <h4 className="product-rate-heading">Failure Rate Comparison</h4>
          <div className="product-rate-list">
          {data.product_analysis.map((item) => (
            <div className="product-rate-item" key={item.type}>
              <div className="product-rate-label">
                <strong>Type {item.type}</strong>
                <span>{item.failure_rate}% failure rate</span>
              </div>
              <div className="analytics-bar-track">
                <div
                  className="analytics-bar-fill"
                  style={{
                    width: `${(item.failure_rate / Math.max(...data.product_analysis.map((p) => p.failure_rate), 1)) * 100}%`
                  }}
                />
              </div>
            </div>
          ))}
        </div>
      </section>
          
      <section className="panel analytics-panel">
        <div className="panel-heading">
          <div>
            <h3>Failure Mode Analysis</h3>
            <p>Recorded occurrences of different failure modes</p>
          </div>
          <span className="panel-icon"><AlertTriangle size={19} /></span>
        </div>
        <div className="failure-mode-highlight">
          <span>MOST FREQUENT FAILURE MODE</span>
          <strong>Heat Dissipation Failure · 115 occurrences</strong>
        </div>
        <div className="analytics-bars">
          {failureModes.map(([name, count]) => (
            <div className="analytics-bar-item" key={name}>
              <div className="analytics-bar-label">
                <span>{name}</span>
                <strong>{count}</strong>
              </div>
              <div className="analytics-bar-track">
                <div
                  className="analytics-bar-fill"
                  style={{ width: `${(count / Math.max(...failureModes.map((item) => item[1]), 1)) * 100}%` }}
                />
              </div>
            </div>
          ))}
        </div>

        <p className="performance-note">
          <AlertTriangle size={15} />
          Failure-mode occurrences may overlap. Their total can exceed the number of failed records.
        </p>
      </section>

      <section className="panel analytics-panel">
        <div className="panel-heading">
          <div>
            <h3>Operating Parameter Statistics</h3>
            <p>Actual measurements across the complete dataset</p>
          </div>
          <span className="panel-icon"><Gauge size={19} /></span>
        </div>

        <div className="analytics-table">
          <div className="analytics-table-row parameter-header">
            <span>Parameter</span>
            <span>Average</span>
            <span>Minimum</span>
            <span>Maximum</span>
          </div>

          {parameters.map(([name, values]) => (
            <div className="analytics-table-row parameter-row" key={name}>
              <strong>{name}</strong>
              <span>{values.average}</span>
              <span>{values.minimum}</span>
              <span>{values.maximum}</span>
            </div>
          ))}
        </div>
      </section>

      <div className="analytics-source">
        <Database size={15} />
        Data source: AI4I 2020 Predictive Maintenance Dataset · 10,000 observations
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
            <div className="footer-avatar">PM</div>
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
            <div className="top-avatar">PM</div>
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
                <div className="kpi-card">
                  <div className="kpi-top">
                    <span>TOTAL RECORDS</span>
                    <Database size={18} />
                  </div>
                  <h2>10,000</h2>
                  <div className="kpi-bottom">Dataset observations</div>
                </div>

                <div className="kpi-card">
                  <div className="kpi-top">
                    <span>FAILURE RECORDS</span>
                    <AlertTriangle size={18} className="warning-icon" />
                  </div>
                  <h2>339</h2>
                  <div className="kpi-bottom">3.39% of total records</div>
                </div>

                <div className="kpi-card">
                  <div className="kpi-top">
                    <span>NORMAL RECORDS</span>
                    <CircleCheck size={18} className="success-icon" />
                  </div>
                  <h2>9,661</h2>
                  <div className="kpi-bottom">96.61% of total records</div>
                </div>

                <div className="kpi-card">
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
                            background: dark ? "#1C2637" : "#FFFFFF",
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
