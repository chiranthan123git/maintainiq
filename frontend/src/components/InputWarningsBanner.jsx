import { AlertTriangle } from "lucide-react";

export default function InputWarningsBanner({ warnings, inputStatus }) {
  if (!Array.isArray(warnings) || warnings.length === 0) {
    return null;
  }

  const heading =
    inputStatus === "physically_inconsistent"
      ? "Physically Inconsistent Input"
      : "Out-of-Distribution Input";

  return (
    <div className="risk-advisory-panel" role="alert">
      <AlertTriangle size={16} />
      <div>
        <strong>{heading}</strong>
        {warnings.map((warning, idx) => (
          <div key={`${warning.field}-${warning.code}-${idx}`}>
            {warning.message}
          </div>
        ))}
      </div>
    </div>
  );
}
