export const NUMERIC_FIELD_LABELS = [
  { key: "air_temp", label: "Air Temperature (K)" },
  { key: "process_temp", label: "Process Temperature (K)" },
  { key: "rotational_speed", label: "Rotational Speed (RPM)" },
  { key: "torque", label: "Torque (Nm)" },
  { key: "tool_wear", label: "Tool Wear (minutes)" },
];

export function validatePredictionForm(form) {
  const productType = String(form?.product_type ?? "").trim().toUpperCase();
  if (!["L", "M", "H"].includes(productType)) {
    return { error: "Product Type must be L, M, or H." };
  }

  const payload = { product_type: productType };
  for (const { key, label } of NUMERIC_FIELD_LABELS) {
    const raw = form?.[key];
    if (typeof raw === "boolean" || raw === null || raw === undefined) {
      return { error: `${label} must be a valid finite non-negative number.` };
    }
    const text = String(raw).trim();
    if (text === "") {
      return { error: `${label} is required and cannot be empty.` };
    }
    const num = Number(text);
    if (!Number.isFinite(num) || num < 0) {
      return { error: `${label} must be a finite non-negative number.` };
    }
    payload[key] = num;
  }

  return { payload };
}

export function formatCleanNumber(value) {
  if (value === null || value === undefined || typeof value === "boolean") {
    return "—";
  }
  const num = Number(value);
  if (!Number.isFinite(num)) {
    return String(value);
  }
  return String(Number(num.toFixed(6)));
}

export function buildInitialDynamicForm(featureSchema) {
  const initial = {};
  if (!Array.isArray(featureSchema)) {
    return initial;
  }

  for (const entry of featureSchema) {
    const name = String(entry?.name ?? "");
    if (!name) continue;
    if (entry?.kind === "categorical") {
      const cats = Array.isArray(entry?.categories) ? entry.categories : [];
      initial[name] = cats.length > 0 ? String(cats[0]) : "";
    } else {
      const median = entry?.median;
      if (median !== null && median !== undefined && Number.isFinite(Number(median))) {
        initial[name] = formatCleanNumber(median);
      } else {
        initial[name] = "";
      }
    }
  }
  return initial;
}

export function validateDynamicPredictionForm(form, featureSchema) {
  if (!Array.isArray(featureSchema) || featureSchema.length === 0) {
    return { error: "Active model feature schema is unavailable." };
  }

  const inputs = {};
  for (const entry of featureSchema) {
    const name = String(entry?.name ?? "");
    const kind = String(entry?.kind ?? "numeric");
    const raw = form?.[name];

    if (kind === "numeric") {
      if (typeof raw === "boolean" || raw === null || raw === undefined) {
        return { error: `${name} must be a valid finite number.` };
      }
      const text = String(raw).trim();
      if (text === "") {
        return { error: `${name} is required and cannot be blank.` };
      }
      const num = Number(text);
      if (!Number.isFinite(num)) {
        return { error: `${name} must be a finite number (NaN and Infinity are not allowed).` };
      }
      inputs[name] = num;
    } else {
      if (raw === null || raw === undefined) {
        return { error: `${name} is required and cannot be empty.` };
      }
      const text = String(raw).trim();
      if (text === "") {
        return { error: `${name} is required and cannot be blank.` };
      }
      inputs[name] = text;
    }
  }

  return { payload: { inputs, threshold: 0.5 } };
}

export function formatNumericHint(entry) {
  if (!entry || entry.kind !== "numeric") return "";
  const parts = [];
  if (
    entry.min !== null &&
    entry.min !== undefined &&
    entry.max !== null &&
    entry.max !== undefined &&
    Number.isFinite(Number(entry.min)) &&
    Number.isFinite(Number(entry.max))
  ) {
    parts.push(`Observed: ${formatCleanNumber(entry.min)} to ${formatCleanNumber(entry.max)}`);
  }
  if (
    entry.median !== null &&
    entry.median !== undefined &&
    Number.isFinite(Number(entry.median))
  ) {
    parts.push(`Median: ${formatCleanNumber(entry.median)}`);
  }
  return parts.join(" · ");
}

export function formatMetricPercentage(value) {
  if (value === null || value === undefined) return "N/A";
  const num = Number(value);
  if (!Number.isFinite(num)) return "N/A";
  return `${(num * 100).toFixed(2)}%`;
}

export async function readApiErrorMessage(response, fallbackMessage) {
  try {
    const body = await response.json();
    if (typeof body?.detail === "string" && body.detail.trim()) {
      return body.detail;
    }
    if (body?.detail && typeof body.detail === "object" && !Array.isArray(body.detail)) {
      if (typeof body.detail.message === "string" && body.detail.message.trim()) {
        const errs = Array.isArray(body.detail.errors)
          ? body.detail.errors.map((item) => item?.message).filter(Boolean)
          : [];
        return errs.length > 0 ? `${body.detail.message}: ${errs.join(" ")}` : body.detail.message;
      }
    }
    if (Array.isArray(body?.detail) && body.detail.length > 0) {
      return body.detail
        .map((item) => item?.msg || item?.message || JSON.stringify(item))
        .join("; ");
    }
  } catch {
    // Non-JSON response; fall back to HTTP status message.
  }
  return `${fallbackMessage} (HTTP ${response.status}).`;
}
