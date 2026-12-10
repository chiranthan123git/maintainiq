"""Dynamic on-demand descriptive analytics computed from active AI4I or custom datasets."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from backend.database import compute_file_sha256, resolve_managed_path, utc_now_iso
from backend.dataset_service import canonical_label

_AI4I_NUMERIC_UNITS: dict[str, tuple[str, str]] = {
    "Air temperature [K]": ("Air Temperature", "K"),
    "Process temperature [K]": ("Process Temperature", "K"),
    "Rotational speed [rpm]": ("Rotational Speed", "rpm"),
    "Torque [Nm]": ("Torque", "Nm"),
    "Tool wear [min]": ("Tool Wear", "min"),
}

_AI4I_FAILURE_MODE_META: tuple[tuple[str, str], ...] = (
    ("HDF", "Heat Dissipation Failure"),
    ("OSF", "Overstrain Failure"),
    ("PWF", "Power Failure"),
    ("TWF", "Tool Wear Failure"),
    ("RNF", "Random Failure"),
)

_MAX_CUSTOM_CATEGORICAL_PANELS = 3
_MAX_CATEGORICAL_CARDINALITY = 20
_HISTOGRAM_BINS = 8


class AnalyticsValidationError(ValueError):
    """Raised when active dataset contents cannot support valid analytics."""

    def __init__(self, message: str, status_code: int = 422) -> None:
        super().__init__(message)
        self.status_code = status_code


def _finite_round(val: Any, decimals: int = 4) -> float | None:
    if val is None or isinstance(val, (bool, np.bool_)):
        return None
    try:
        numeric = float(val)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(numeric):
        return None
    rounded = round(numeric, decimals)
    return 0.0 if rounded == -0.0 else rounded


def _format_edge(val: float) -> str:
    abs_v = abs(val)
    if abs_v >= 1000:
        return f"{val:,.0f}"
    if abs_v >= 10:
        return f"{val:.1f}"
    return f"{val:.2f}".rstrip("0").rstrip(".")


def _format_bin_range(low: float, high: float, unit: str) -> str:
    suffix = f" {unit}" if unit else ""
    if abs(high - low) < 1e-12:
        return f"{_format_edge(low)}{suffix}"
    return f"{_format_edge(low)}–{_format_edge(high)}{suffix}"


def _parse_json(raw: Any, default: Any) -> Any:
    if raw is None:
        return default
    if isinstance(raw, str):
        stripped = raw.strip()
        return json.loads(stripped) if stripped else default
    return raw


def resolve_active_analytics_source(
    *,
    dataset_record: dict[str, Any],
    storage_root: Path,
    csv_path: Path,
) -> tuple[Path, str]:
    """Resolve the CSV path on disk for the active dataset and compute its live SHA-256."""
    is_baseline = bool(dataset_record.get("is_baseline"))
    if is_baseline:
        resolved_path = Path(csv_path)
    else:
        resolved_path = resolve_managed_path(storage_root, str(dataset_record["file_path"]))

    if not resolved_path.is_file():
        raise FileNotFoundError(
            f"Dataset CSV artifact for '{dataset_record.get('name', 'unknown')}' is unavailable."
        )

    live_sha256 = compute_file_sha256(resolved_path)
    return resolved_path, live_sha256


def _compute_numeric_feature_analytics(
    usable_df: pd.DataFrame,
    pos_mask: np.ndarray,
    *,
    feature_name: str,
    display_name: str,
    unit: str,
) -> dict[str, Any] | None:
    """Compute distribution bins and positive-vs-negative class stats for one numeric column."""
    if feature_name not in usable_df.columns:
        return None

    raw_series = pd.to_numeric(usable_df[feature_name], errors="coerce").to_numpy(dtype=np.float64)
    finite_mask = np.isfinite(raw_series)
    finite_count = int(finite_mask.sum())
    if finite_count == 0:
        return None

    missing_count = int(len(raw_series) - finite_count)
    values = raw_series[finite_mask]
    y_bin = pos_mask[finite_mask]

    pos_vals = values[y_bin]
    neg_vals = values[~y_bin]

    min_val = float(np.min(values))
    max_val = float(np.max(values))
    mean_val = float(np.mean(values))
    median_val = float(np.median(values))
    std_val = float(np.std(values)) if finite_count > 1 else 0.0

    neg_avg = _finite_round(np.mean(neg_vals)) if len(neg_vals) > 0 else None
    neg_med = _finite_round(np.median(neg_vals)) if len(neg_vals) > 0 else None
    pos_avg = _finite_round(np.mean(pos_vals)) if len(pos_vals) > 0 else None
    pos_med = _finite_round(np.median(pos_vals)) if len(pos_vals) > 0 else None
    mean_diff = (
        _finite_round(pos_avg - neg_avg)
        if (pos_avg is not None and neg_avg is not None)
        else None
    )

    corr_val: float | None = None
    if finite_count >= 3 and len(pos_vals) > 0 and len(neg_vals) > 0:
        val_std = float(np.std(values))
        y_float = y_bin.astype(np.float64)
        y_std = float(np.std(y_float))
        if val_std > 1e-12 and y_std > 1e-12:
            raw_corr = float(np.corrcoef(values, y_float)[0, 1])
            corr_val = _finite_round(raw_corr, 4)

    bins: list[dict[str, Any]] = []
    if abs(max_val - min_val) < 1e-12:
        bins.append(
            {
                "range": _format_bin_range(min_val, max_val, unit),
                "min_edge": _finite_round(min_val, 4),
                "max_edge": _finite_round(max_val, 4),
                "count": finite_count,
                "normal_count": int(len(neg_vals)),
                "failure_count": int(len(pos_vals)),
                "percentage": 100.0,
            }
        )
    else:
        counts, edges = np.histogram(values, bins=_HISTOGRAM_BINS)
        last_idx = len(counts) - 1
        for i in range(len(counts)):
            low = float(edges[i])
            high = float(edges[i + 1])
            if i == last_idx:
                in_bin = (values >= low) & (values <= high)
            else:
                in_bin = (values >= low) & (values < high)
            total_in_bin = int(in_bin.sum())
            pos_in_bin = int((in_bin & y_bin).sum())
            neg_in_bin = total_in_bin - pos_in_bin
            bins.append(
                {
                    "range": _format_bin_range(low, high, unit),
                    "min_edge": _finite_round(low, 4),
                    "max_edge": _finite_round(high, 4),
                    "count": total_in_bin,
                    "normal_count": neg_in_bin,
                    "failure_count": pos_in_bin,
                    "percentage": round((total_in_bin / finite_count) * 100.0, 2),
                }
            )

    return {
        "feature": feature_name,
        "display_name": display_name,
        "unit": unit,
        "count": finite_count,
        "missing_count": missing_count,
        "minimum": _finite_round(min_val, 4),
        "maximum": _finite_round(max_val, 4),
        "average": _finite_round(mean_val, 4),
        "median": _finite_round(median_val, 4),
        "std": _finite_round(std_val, 4),
        "normal_count": int(len(neg_vals)),
        "normal_average": neg_avg,
        "normal_median": neg_med,
        "failure_count": int(len(pos_vals)),
        "failure_average": pos_avg,
        "failure_median": pos_med,
        "mean_difference": mean_diff,
        "target_correlation": corr_val,
        "bins": bins,
    }


def _compute_categorical_breakdown(
    usable_df: pd.DataFrame,
    pos_mask: np.ndarray,
    *,
    feature_name: str,
    is_baseline: bool,
) -> dict[str, Any] | None:
    """Compute per-category totals and positive rates cleanly without empty placeholders."""
    if feature_name not in usable_df.columns:
        return None

    series = usable_df[feature_name]
    non_null_mask = series.notna().to_numpy(dtype=bool)
    if int(non_null_mask.sum()) == 0:
        return None

    labels = series[non_null_mask].map(canonical_label).to_numpy()
    y_sub = pos_mask[non_null_mask]

    unique_vals = pd.unique(labels)
    if len(unique_vals) == 0 or len(unique_vals) > _MAX_CATEGORICAL_CARDINALITY:
        return None

    items: list[dict[str, Any]] = []
    for raw_val in unique_vals:
        val_str = str(raw_val)
        mask = labels == val_str
        tot = int(mask.sum())
        if tot == 0:
            continue
        pos_cnt = int((mask & y_sub).sum())
        neg_cnt = tot - pos_cnt
        items.append(
            {
                "value": val_str,
                "label": f"Type {val_str}" if (is_baseline and feature_name == "Type") else val_str,
                "total": tot,
                "normal_count": neg_cnt,
                "failure_count": pos_cnt,
                "failure_rate": round((pos_cnt / tot) * 100.0, 2),
            }
        )

    if not items:
        return None

    if is_baseline and feature_name == "Type":
        rank_map = {"H": 0, "M": 1, "L": 2}
        items.sort(key=lambda it: (rank_map.get(it["value"], 99), it["value"]))
    else:
        items.sort(key=lambda it: (-it["failure_rate"], -it["total"], it["value"]))

    rates = [it["failure_rate"] for it in items]
    rate_spread = max(rates) - min(rates) if len(rates) > 1 else 0.0

    return {
        "feature": feature_name,
        "display_name": "Product Type Variant" if (is_baseline and feature_name == "Type") else feature_name,
        "category_count": len(items),
        "rate_spread": round(rate_spread, 4),
        "categories": items,
    }


def generate_active_dataset_analytics(
    *,
    dataset_record: dict[str, Any],
    model_record: dict[str, Any],
    resolved_csv_path: Path,
    live_sha256: str,
) -> dict[str, Any]:
    """Compute dynamic analytics from the active model's registered CSV dataset."""
    is_baseline = bool(model_record.get("is_baseline"))

    if not is_baseline:
        expected_sha = str(dataset_record.get("sha256") or "")
        if expected_sha and live_sha256 != expected_sha:
            raise AnalyticsValidationError(
                "Registered dataset CSV failed SHA-256 integrity verification.",
                status_code=500,
            )

    try:
        df = pd.read_csv(resolved_csv_path, encoding="utf-8-sig")
    except Exception as exc:
        raise AnalyticsValidationError(
            f"Unable to parse dataset CSV: {exc}",
            status_code=422,
        ) from exc

    total_records = int(len(df))
    if total_records == 0:
        raise AnalyticsValidationError("Dataset contains zero records.", status_code=422)

    target_column = str(model_record["target_column"])
    if target_column not in df.columns:
        raise AnalyticsValidationError(
            f"Configured target column '{target_column}' was not found in the active dataset.",
            status_code=422,
        )

    duplicate_rows = int(df.duplicated().sum())
    pos_target_val = canonical_label(model_record["positive_label"])
    neg_target_val = canonical_label(model_record["negative_label"])
    if pos_target_val == neg_target_val:
        raise AnalyticsValidationError(
            "Configured positive and negative labels must be distinct.",
            status_code=422,
        )

    non_null_target_mask = df[target_column].notna()
    df_non_null = df[non_null_target_mask]
    if len(df_non_null) == 0:
        raise AnalyticsValidationError(
            f"Target column '{target_column}' contains no usable non-null values.",
            status_code=422,
        )

    y_canon = df_non_null[target_column].map(canonical_label)
    valid_class_mask = y_canon.isin([pos_target_val, neg_target_val])
    usable_df = df_non_null[valid_class_mask]
    usable_y = y_canon[valid_class_mask]

    usable_records = int(len(usable_df))
    if usable_records == 0:
        raise AnalyticsValidationError(
            f"No rows match target labels '{neg_target_val}' or '{pos_target_val}'.",
            status_code=422,
        )

    dropped_target_rows = total_records - usable_records
    pos_mask = (usable_y == pos_target_val).to_numpy(dtype=bool)
    neg_mask = ~pos_mask

    failure_records = int(pos_mask.sum())
    normal_records = int(neg_mask.sum())
    failure_percentage = round((failure_records / usable_records) * 100.0, 2)
    normal_percentage = round((normal_records / usable_records) * 100.0, 2)

    pos_display = "Failure" if is_baseline else str(model_record["positive_label"])
    neg_display = "Normal" if is_baseline else str(model_record["negative_label"])

    class_distribution = [
        {
            "key": "negative",
            "label": neg_display,
            "count": normal_records,
            "percentage": normal_percentage,
            "color": "#10b981",
        },
        {
            "key": "positive",
            "label": pos_display,
            "count": failure_records,
            "percentage": failure_percentage,
            "color": "#f59e0b",
        },
    ]

    feature_schema = _parse_json(model_record.get("feature_schema_json"), [])
    numeric_features: list[dict[str, Any]] = []
    categorical_candidates: list[dict[str, Any]] = []

    for entry in feature_schema:
        feat_name = str(entry.get("name") or "")
        kind = str(entry.get("kind") or "")
        if not feat_name:
            continue
        if kind == "numeric":
            if is_baseline and feat_name in _AI4I_NUMERIC_UNITS:
                disp, unit = _AI4I_NUMERIC_UNITS[feat_name]
            else:
                disp, unit = feat_name, ""
            stat = _compute_numeric_feature_analytics(
                usable_df,
                pos_mask,
                feature_name=feat_name,
                display_name=disp,
                unit=unit,
            )
            if stat is not None:
                numeric_features.append(stat)
        elif kind == "categorical":
            bd = _compute_categorical_breakdown(
                usable_df,
                pos_mask,
                feature_name=feat_name,
                is_baseline=is_baseline,
            )
            if bd is not None:
                categorical_candidates.append(bd)

    if is_baseline:
        categorical_breakdowns = categorical_candidates[:1]
    else:
        # Surface up to top 3 informative low-cardinality categorical features cleanly.
        categorical_candidates.sort(
            key=lambda bd: (-float(bd.get("rate_spread") or 0.0), str(bd["feature"]))
        )
        categorical_breakdowns = categorical_candidates[:_MAX_CUSTOM_CATEGORICAL_PANELS]

    for bd in categorical_breakdowns:
        bd.pop("rate_spread", None)

    failure_modes: list[dict[str, Any]] | None = None
    total_mode_events: int | None = None
    if is_baseline:
        required_modes = [code for code, _ in _AI4I_FAILURE_MODE_META]
        if all(code in usable_df.columns for code in required_modes):
            mode_counts = [
                (code, name, int(pd.to_numeric(usable_df[code], errors="coerce").fillna(0).sum()))
                for code, name in _AI4I_FAILURE_MODE_META
            ]
            total_events = sum(cnt for _, _, cnt in mode_counts)
            total_mode_events = total_events
            mode_counts.sort(key=lambda item: (-item[2], item[0]))
            failure_modes = [
                {
                    "code": code,
                    "name": name,
                    "count": cnt,
                    "share_of_events": round((cnt / total_events) * 100.0, 2)
                    if total_events > 0
                    else 0.0,
                    "share_of_failures": round((cnt / failure_records) * 100.0, 2)
                    if failure_records > 0
                    else 0.0,
                }
                for code, name, cnt in mode_counts
            ]

    insights: list[str] = [
        f"{pos_display} cases represent {failure_percentage:.2f}% "
        f"({failure_records:,} of {usable_records:,} usable records)."
    ]

    if dropped_target_rows > 0:
        insights.append(
            f"{dropped_target_rows:,} row(s) had missing or non-matching target labels and were excluded."
        )

    if categorical_breakdowns:
        first_bd = categorical_breakdowns[0]
        top_cat = max(
            first_bd["categories"],
            key=lambda c: (float(c["failure_rate"]), int(c["failure_count"])),
        )
        insights.append(
            f"Highest {pos_display} rate in {first_bd['display_name']}: "
            f"{top_cat['label']} at {top_cat['failure_rate']:.2f}% "
            f"({top_cat['failure_count']:,} of {top_cat['total']:,})."
        )

    corr_features = [
        nf
        for nf in numeric_features
        if nf.get("target_correlation") is not None
        and nf.get("failure_average") is not None
        and nf.get("normal_average") is not None
    ]
    if corr_features:
        top_num = max(corr_features, key=lambda nf: abs(float(nf["target_correlation"])))
        if abs(float(top_num["target_correlation"])) >= 0.05:
            unit_sfx = f" {top_num['unit']}" if top_num["unit"] else ""
            insights.append(
                f"Largest numeric class separation in {top_num['display_name']}: "
                f"{pos_display} avg {top_num['failure_average']}{unit_sfx} vs "
                f"{neg_display} avg {top_num['normal_average']}{unit_sfx}."
            )

    if is_baseline and failure_modes:
        top_mode = failure_modes[0]
        insights.append(
            f"Most frequent recorded failure mode: {top_mode['code']} — {top_mode['name']} "
            f"({top_mode['count']:,} occurrences across {failure_records:,} failed records)."
        )

    return {
        "dataset_id": str(dataset_record["dataset_id"]),
        "dataset_name": str(dataset_record["name"]),
        "dataset_version": int(dataset_record["version"]),
        "dataset_sha256": live_sha256,
        "model_id": str(model_record["model_id"]),
        "model_name": str(model_record["name"]),
        "model_version": str(model_record["version"]),
        "is_baseline": is_baseline,
        "algorithm": str(model_record["algorithm"]),
        "target_column": target_column,
        "positive_label": pos_display,
        "negative_label": neg_display,
        "computed_at": utc_now_iso(),
        "cached": False,
        "total_records": total_records,
        "usable_records": usable_records,
        "dropped_target_rows": dropped_target_rows,
        "duplicate_rows": duplicate_rows,
        "normal_records": normal_records,
        "failure_records": failure_records,
        "normal_percentage": normal_percentage,
        "failure_percentage": failure_percentage,
        "class_distribution": class_distribution,
        "categorical_breakdowns": categorical_breakdowns,
        "numeric_features": numeric_features,
        "failure_modes": failure_modes,
        "total_mode_events": total_mode_events,
        "insights": insights,
    }
