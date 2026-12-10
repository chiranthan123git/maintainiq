import { readApiErrorMessage } from "./validation.js";

/**
 * Extract a sanitized attachment filename from a Content-Disposition header.
 */
export function parseReportFilename(contentDisposition, predictionId) {
  const safeId = String(predictionId || "prediction").replace(/[^a-zA-Z0-9_-]/g, "_");
  const fallback = `prediction_report_${safeId}.pdf`;
  if (!contentDisposition || typeof contentDisposition !== "string") {
    return fallback;
  }

  const match = /filename="?([^";]+)"?/i.exec(contentDisposition);
  if (!match || !match[1]) {
    return fallback;
  }

  const cleaned = match[1].trim().replace(/[/\\:*?"<>|]/g, "_");
  return cleaned || fallback;
}

/**
 * Fetch an immutable PDF report stream for a saved prediction record and trigger download.
 */
export async function downloadPredictionReport(apiBaseUrl, predictionId) {
  if (!predictionId) {
    throw new Error("A persisted prediction ID is required to generate a PDF report.");
  }

  const response = await fetch(
    `${apiBaseUrl}/history/${encodeURIComponent(predictionId)}/report`
  );

  if (!response.ok) {
    const message = await readApiErrorMessage(response, "PDF report generation failed");
    throw new Error(message);
  }

  const blob = await response.blob();
  if (!blob || blob.size === 0) {
    throw new Error("Server returned an empty PDF document.");
  }

  const filename = parseReportFilename(
    response.headers.get("Content-Disposition"),
    predictionId
  );
  const reportId = response.headers.get("X-Report-ID") || "";

  const objectUrl = URL.createObjectURL(blob);
  try {
    const anchor = document.createElement("a");
    anchor.href = objectUrl;
    anchor.download = filename;
    document.body.appendChild(anchor);
    anchor.click();
    anchor.remove();
  } finally {
    URL.revokeObjectURL(objectUrl);
  }

  return { reportId, filename };
}
