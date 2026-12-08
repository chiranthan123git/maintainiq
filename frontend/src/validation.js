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

export async function readApiErrorMessage(response, fallbackMessage) {
  try {
    const body = await response.json();
    if (typeof body?.detail === "string" && body.detail.trim()) {
      return body.detail;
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
