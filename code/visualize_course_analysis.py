#!/usr/bin/env python3
"""Generate analysis visuals for the ride-booking time series project.

The script intentionally needs only pandas and numpy. If STUMPY is installed,
it uses the exact STUMP Matrix Profile implementation. Otherwise it falls back
to an approximate sampled nearest-neighbor profile so the visual analysis can
still be generated.

Example:
    python visualize_course_analysis.py --csv ncr_ride_bookings.csv
"""

from __future__ import annotations

import argparse
import html
import math
from dataclasses import dataclass
from pathlib import Path
from statistics import NormalDist
from typing import Iterable, Sequence

np = None
pd = None


@dataclass
class MethodResult:
    name: str
    scores: pd.Series
    anomaly_times: pd.DatetimeIndex
    threshold: float
    score_direction: str
    note: str


COLORS = {
    "demand": "#4b5563",
    "mp": "#2563eb",
    "sax": "#f97316",
    "overlap": "#dc2626",
    "threshold": "#111827",
    "normal": "#9ca3af",
    "grid": "#e5e7eb",
    "text": "#111827",
    "muted": "#6b7280",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate visual analysis for Matrix Profile and SAX demand anomaly detection."
    )
    parser.add_argument("--csv", default="ncr_ride_bookings.csv", help="Input ride-booking CSV file.")
    parser.add_argument("--output", default="analysis_outputs", help="Output directory.")
    parser.add_argument("--freq", default="15min", help="Resampling frequency for demand.")
    parser.add_argument("--dayfirst", action="store_true", help="Parse dates with day-first ordering.")
    parser.add_argument("--window-size", type=int, default=16, help="Sliding-window length.")
    parser.add_argument("--mp-percentile", type=float, default=95.0, help="Matrix Profile anomaly percentile.")
    parser.add_argument("--demand-quantile", type=float, default=0.90, help="High-demand proxy quantile.")
    parser.add_argument("--lookback-minutes", type=int, default=240, help="Lead-time lookback window.")
    parser.add_argument("--sax-paa", type=int, default=4, help="Number of PAA segments per SAX window.")
    parser.add_argument("--sax-alphabet", type=int, default=5, help="SAX alphabet size.")
    parser.add_argument("--sax-percentile", type=float, default=5.0, help="Rare-word percentile for SAX anomalies.")
    parser.add_argument("--focus-days", type=float, default=7.0, help="Default number of days shown in time-series charts.")
    parser.add_argument("--focus-start", default=None, help="Optional chart focus start datetime, e.g. 2024-03-01.")
    parser.add_argument("--focus-end", default=None, help="Optional chart focus end datetime, e.g. 2024-03-08.")
    parser.add_argument(
        "--mp-reference-stride",
        type=int,
        default=16,
        help="Fallback Matrix Profile reference stride when STUMPY is unavailable.",
    )
    parser.add_argument("--no-stumpy", action="store_true", help="Force the approximate fallback profile.")
    return parser.parse_args()


def ensure_dependencies() -> None:
    global np, pd
    try:
        import numpy as numpy_module
    except Exception as exc:
        raise SystemExit(
            "Missing dependency: numpy. Install it with `pip install numpy pandas python-dateutil`."
        ) from exc
    try:
        import pandas as pandas_module
    except Exception as exc:
        raise SystemExit(
            "Missing or incomplete dependency: pandas. Install the needed packages with "
            "`pip install pandas numpy python-dateutil`."
        ) from exc
    np = numpy_module
    pd = pandas_module


def find_column(df: pd.DataFrame, names: Sequence[str]) -> str | None:
    lookup = {str(col).lower().strip(): col for col in df.columns}
    for name in names:
        match = lookup.get(name.lower())
        if match is not None:
            return str(match)
    return None


def load_demand(csv_path: Path, freq: str, dayfirst: bool) -> pd.Series:
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Could not find {csv_path}. Put ncr_ride_bookings.csv beside this script "
            "or pass --csv path/to/file.csv."
        )

    df = pd.read_csv(csv_path)
    date_col = find_column(df, ["Date"])
    time_col = find_column(df, ["Time"])
    datetime_col = find_column(df, ["datetime", "date_time", "timestamp", "booking_time"])

    if date_col and time_col:
        raw_datetime = df[date_col].astype(str).str.strip() + " " + df[time_col].astype(str).str.strip()
    elif datetime_col:
        raw_datetime = df[datetime_col].astype(str).str.strip()
    else:
        raise ValueError(
            "Could not find Date/Time columns or a datetime/timestamp column in the CSV."
        )

    df["datetime"] = pd.to_datetime(raw_datetime, errors="coerce", dayfirst=dayfirst)
    before = len(df)
    df = df.dropna(subset=["datetime"]).sort_values("datetime")
    dropped = before - len(df)
    if df.empty:
        raise ValueError("No valid datetimes were parsed from the CSV.")

    demand = df.set_index("datetime").resample(freq).size().astype(float)
    demand = demand.asfreq(freq, fill_value=0.0)
    demand.name = "bookings"
    print(f"Loaded {len(df):,} valid rows; dropped {dropped:,} rows with invalid datetimes.")
    print(f"Created demand series with {len(demand):,} {freq} intervals.")
    return demand


def z_normalize_series(series: pd.Series) -> pd.Series:
    std = float(series.std())
    if std == 0 or math.isnan(std):
        raise ValueError("Demand series has zero variance; cannot normalize.")
    return (series - float(series.mean())) / std


def rolling_z_windows(ts: np.ndarray, window_size: int) -> np.ndarray:
    windows = np.lib.stride_tricks.sliding_window_view(ts, window_size).astype(np.float32)
    means = windows.mean(axis=1, keepdims=True)
    stds = windows.std(axis=1, keepdims=True)
    normalized = np.zeros_like(windows, dtype=np.float32)
    valid = (stds[:, 0] > 1e-8)
    normalized[valid] = (windows[valid] - means[valid]) / stds[valid]
    return normalized.astype(np.float32)


def approximate_matrix_profile(ts: np.ndarray, window_size: int, reference_stride: int) -> np.ndarray:
    windows = rolling_z_windows(ts, window_size)
    n_windows = len(windows)
    reference_stride = max(1, reference_stride)
    ref_idx = np.arange(0, n_windows, reference_stride)
    refs = windows[ref_idx]
    refs_sq = np.einsum("ij,ij->i", refs, refs)
    profile = np.full(n_windows, np.inf, dtype=np.float32)
    exclusion_zone = max(1, window_size // 2)
    chunk_size = 512

    for start in range(0, n_windows, chunk_size):
        end = min(start + chunk_size, n_windows)
        chunk = windows[start:end]
        chunk_sq = np.einsum("ij,ij->i", chunk, chunk)
        d2 = chunk_sq[:, None] + refs_sq[None, :] - 2.0 * (chunk @ refs.T)
        close = np.abs(np.arange(start, end)[:, None] - ref_idx[None, :]) <= exclusion_zone
        d2[close] = np.inf
        d2 = np.maximum(d2, 0.0)
        mins = np.nanmin(d2, axis=1)
        profile[start:end] = np.sqrt(mins)

    profile[~np.isfinite(profile)] = np.nan
    return profile


def compute_matrix_profile(
    ts: np.ndarray,
    index: pd.DatetimeIndex,
    window_size: int,
    percentile: float,
    reference_stride: int,
    no_stumpy: bool,
) -> MethodResult:
    note = ""
    if not no_stumpy:
        try:
            import stumpy  # type: ignore

            print("Computing Matrix Profile with STUMPY.")
            mp_values = stumpy.stump(ts, m=window_size)[:, 0].astype(float)
            note = "Exact Matrix Profile computed with STUMPY."
        except Exception as exc:
            print(f"STUMPY unavailable or failed ({exc}). Using approximate fallback.")
            mp_values = approximate_matrix_profile(ts, window_size, reference_stride)
            note = (
                "Approximate sampled nearest-neighbor profile. Install STUMPY for the exact "
                "Matrix Profile used in the notebook."
            )
    else:
        print("Using approximate Matrix Profile fallback because --no-stumpy was passed.")
        mp_values = approximate_matrix_profile(ts, window_size, reference_stride)
        note = "Approximate sampled nearest-neighbor profile forced by --no-stumpy."

    score_index = index[window_size - 1 :]
    scores = pd.Series(mp_values, index=score_index, name="matrix_profile_score")
    threshold = float(np.nanpercentile(scores.values.astype(float), percentile))
    anomaly_times = pd.DatetimeIndex(scores[scores > threshold].index)
    return MethodResult(
        name="Matrix Profile",
        scores=scores,
        anomaly_times=anomaly_times,
        threshold=threshold,
        score_direction="higher",
        note=note,
    )


def compute_sax(
    ts: np.ndarray,
    index: pd.DatetimeIndex,
    window_size: int,
    paa_size: int,
    alphabet_size: int,
    percentile: float,
) -> MethodResult:
    if paa_size <= 0 or paa_size > window_size:
        raise ValueError("--sax-paa must be between 1 and --window-size.")
    if alphabet_size < 2:
        raise ValueError("--sax-alphabet must be at least 2.")

    normal = NormalDist()
    breakpoints = np.array(
        [normal.inv_cdf(i / alphabet_size) for i in range(1, alphabet_size)],
        dtype=float,
    )
    words: list[str] = []
    sax_index: list[pd.Timestamp] = []

    for start in range(0, len(ts) - window_size + 1):
        subseq = ts[start : start + window_size]
        std = float(np.std(subseq))
        sub_norm = np.zeros_like(subseq) if std == 0 else (subseq - float(np.mean(subseq))) / std
        paa_values = [float(np.mean(chunk)) for chunk in np.array_split(sub_norm, paa_size)]
        word = "".join(chr(97 + int(code)) for code in np.digitize(paa_values, breakpoints))
        words.append(word)
        sax_index.append(index[start + window_size - 1])

    sax_series = pd.Series(words, index=pd.DatetimeIndex(sax_index), name="sax_word")
    word_counts = sax_series.value_counts()
    frequencies = sax_series.map(word_counts).astype(float)
    frequencies.name = "sax_word_frequency"
    threshold = float(np.percentile(frequencies.values, percentile))
    anomaly_times = pd.DatetimeIndex(frequencies[frequencies <= threshold].index)
    note = (
        f"SAX with PAA={paa_size}, alphabet={alphabet_size}; rare words at or below "
        f"the {percentile:g}th frequency percentile are anomalies."
    )
    return MethodResult(
        name="SAX",
        scores=frequencies,
        anomaly_times=anomaly_times,
        threshold=threshold,
        score_direction="lower",
        note=note,
    )


def evaluate_method(
    result: MethodResult,
    demand: pd.Series,
    high_demand: pd.Series,
    lookback_minutes: int,
) -> dict[str, float | int | str]:
    y_true = high_demand.astype(int)
    y_pred = pd.Series(0, index=demand.index, dtype=int)
    y_pred.loc[y_pred.index.intersection(result.anomaly_times)] = 1

    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    accuracy = (tp + tn) / len(y_true) if len(y_true) else 0.0
    lead_times = compute_lead_times(result.anomaly_times, high_demand[high_demand].index, lookback_minutes)

    return {
        "method": result.name,
        "total_anomalies": int(y_pred.sum()),
        "true_high_demand": int(y_true.sum()),
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "accuracy": accuracy,
        "mean_lead_time_minutes": float(np.mean(lead_times)) if lead_times else 0.0,
        "matched_lead_time_events": len(lead_times),
        "note": result.note,
    }


def compute_lead_times(
    anomaly_times: pd.DatetimeIndex,
    alert_times: pd.DatetimeIndex,
    lookback_minutes: int,
) -> list[float]:
    if len(anomaly_times) == 0 or len(alert_times) == 0:
        return []
    anomalies = pd.DatetimeIndex(sorted(anomaly_times))
    lookback = pd.Timedelta(minutes=lookback_minutes)
    lead_times: list[float] = []
    for alert_time in alert_times:
        pos = anomalies.searchsorted(alert_time) - 1
        if pos >= 0 and anomalies[pos] >= alert_time - lookback:
            lead_times.append((alert_time - anomalies[pos]).total_seconds() / 60.0)
    return lead_times


def sample_line(values: Sequence[float], max_points: int = 1200) -> tuple[np.ndarray, np.ndarray]:
    arr = np.asarray(values, dtype=float)
    if len(arr) == 0:
        return np.array([]), np.array([])
    if len(arr) <= max_points:
        idx = np.arange(len(arr))
    else:
        idx = np.linspace(0, len(arr) - 1, max_points).astype(int)
    return idx, arr[idx]


def scale(values: np.ndarray, source_min: float, source_max: float, target_min: float, target_max: float) -> np.ndarray:
    if not np.isfinite(source_min) or not np.isfinite(source_max) or source_max == source_min:
        return np.full_like(values, (target_min + target_max) / 2, dtype=float)
    return target_min + (values - source_min) * (target_max - target_min) / (source_max - source_min)


def svg_header(width: int, height: int, title: str, subtitle: str = "") -> list[str]:
    parts = [
        f'<svg viewBox="0 0 {width} {height}" width="100%" height="auto" role="img" '
        f'aria-label="{html.escape(title)}" xmlns="http://www.w3.org/2000/svg">',
        '<rect width="100%" height="100%" fill="white"/>',
        f'<text x="24" y="30" font-size="18" font-weight="700" fill="{COLORS["text"]}">{html.escape(title)}</text>',
    ]
    if subtitle:
        parts.append(
            f'<text x="24" y="52" font-size="12" fill="{COLORS["muted"]}">{html.escape(subtitle)}</text>'
        )
    return parts


def line_chart_svg(
    title: str,
    index: pd.DatetimeIndex,
    values: Sequence[float],
    y_label: str,
    markers: list[dict[str, object]] | None = None,
    threshold: float | None = None,
    subtitle: str = "",
    width: int = 1000,
    height: int = 360,
) -> str:
    markers = markers or []
    left, right, top, bottom = 62, 24, 66, 48
    plot_w, plot_h = width - left - right, height - top - bottom
    arr = np.asarray(values, dtype=float)
    finite = arr[np.isfinite(arr)]
    extra_values = []
    if threshold is not None and np.isfinite(threshold):
        extra_values.append(float(threshold))
    for marker_i, marker in enumerate(markers):
        marker_y = np.asarray(marker.get("y", []), dtype=float)
        extra_values.extend(marker_y[np.isfinite(marker_y)].tolist())
    if len(finite) == 0:
        y_min, y_max = 0.0, 1.0
    else:
        y_min = float(min(np.nanmin(finite), *extra_values)) if extra_values else float(np.nanmin(finite))
        y_max = float(max(np.nanmax(finite), *extra_values)) if extra_values else float(np.nanmax(finite))
    padding = (y_max - y_min) * 0.08 if y_max > y_min else 1.0
    y_min -= padding
    y_max += padding

    parts = svg_header(width, height, title, subtitle)
    for frac in [0.0, 0.25, 0.5, 0.75, 1.0]:
        y = top + plot_h * frac
        val = y_max - (y_max - y_min) * frac
        parts.append(f'<line x1="{left}" y1="{y:.1f}" x2="{width-right}" y2="{y:.1f}" stroke="{COLORS["grid"]}"/>')
        parts.append(f'<text x="{left-8}" y="{y+4:.1f}" text-anchor="end" font-size="11" fill="{COLORS["muted"]}">{val:.2f}</text>')
    parts.append(f'<line x1="{left}" y1="{top}" x2="{left}" y2="{height-bottom}" stroke="#9ca3af"/>')
    parts.append(f'<line x1="{left}" y1="{height-bottom}" x2="{width-right}" y2="{height-bottom}" stroke="#9ca3af"/>')

    line_idx, line_values = sample_line(arr)
    x = left + scale(line_idx.astype(float), 0, max(1, len(arr) - 1), 0, plot_w)
    y = top + scale(line_values, y_min, y_max, plot_h, 0)
    points = " ".join(f"{px:.1f},{py:.1f}" for px, py in zip(x, y) if np.isfinite(py))
    parts.append(f'<polyline fill="none" stroke="{COLORS["demand"]}" stroke-width="1.3" points="{points}"/>')

    if threshold is not None and np.isfinite(threshold):
        ty = top + float(scale(np.array([threshold]), y_min, y_max, plot_h, 0)[0])
        parts.append(
            f'<line x1="{left}" y1="{ty:.1f}" x2="{width-right}" y2="{ty:.1f}" '
            f'stroke="{COLORS["threshold"]}" stroke-width="1.5" stroke-dasharray="5 5"/>'
        )
        parts.append(f'<text x="{width-right-4}" y="{ty-6:.1f}" text-anchor="end" font-size="11" fill="{COLORS["threshold"]}">threshold</text>')

    for marker_i, marker in enumerate(markers):
        idx = np.asarray(marker.get("x", []), dtype=float)
        marker_y = np.asarray(marker.get("y", []), dtype=float)
        color = str(marker.get("color", COLORS["mp"]))
        radius = float(marker.get("radius", 2.6))
        label = str(marker.get("label", "marker"))
        if len(idx) == 0:
            continue
        mx = left + scale(idx, 0, max(1, len(arr) - 1), 0, plot_w)
        my = top + scale(marker_y, y_min, y_max, plot_h, 0)
        for px, py in zip(mx, my):
            if np.isfinite(px) and np.isfinite(py):
                parts.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="{radius}" fill="{color}" opacity="0.72"/>')
        legend_x = left + 8 + 130 * marker_i
        parts.append(f'<circle cx="{legend_x}" cy="{height-18}" r="4" fill="{color}" opacity="0.8"/>')
        parts.append(
            f'<text x="{legend_x + 10}" y="{height-14}" font-size="11" fill="{COLORS["muted"]}">{html.escape(label)}</text>'
        )

    if len(index) > 0:
        labels = [(0, index[0]), (len(index) // 2, index[len(index) // 2]), (len(index) - 1, index[-1])]
        for pos, ts in labels:
            lx = left + scale(np.array([pos], dtype=float), 0, max(1, len(index) - 1), 0, plot_w)[0]
            parts.append(f'<text x="{lx:.1f}" y="{height-24}" text-anchor="middle" font-size="11" fill="{COLORS["muted"]}">{ts:%Y-%m-%d}</text>')
    parts.append(
        f'<text transform="translate(16,{top + plot_h / 2:.1f}) rotate(-90)" text-anchor="middle" font-size="12" fill="{COLORS["muted"]}">{html.escape(y_label)}</text>'
    )
    parts.append("</svg>")
    return "\n".join(parts)


def histogram_svg(title: str, values: Sequence[float], x_label: str, width: int = 820, height: int = 320) -> str:
    arr = np.asarray(values, dtype=float)
    parts = svg_header(width, height, title)
    left, right, top, bottom = 58, 24, 58, 46
    plot_w, plot_h = width - left - right, height - top - bottom
    if len(arr) == 0:
        parts.append(f'<text x="{width/2}" y="{height/2}" text-anchor="middle" fill="{COLORS["muted"]}">No lead-time matches found.</text>')
        parts.append("</svg>")
        return "\n".join(parts)
    counts, bins = np.histogram(arr, bins=min(16, max(4, int(np.sqrt(len(arr))))))
    max_count = max(1, int(counts.max()))
    bar_w = plot_w / len(counts)
    for i, count in enumerate(counts):
        h = plot_h * count / max_count
        x = left + i * bar_w
        y = top + plot_h - h
        parts.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_w-2:.1f}" height="{h:.1f}" fill="{COLORS["mp"]}" opacity="0.78"/>')
    parts.append(f'<line x1="{left}" y1="{top+plot_h}" x2="{width-right}" y2="{top+plot_h}" stroke="#9ca3af"/>')
    parts.append(f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top+plot_h}" stroke="#9ca3af"/>')
    parts.append(f'<text x="{left}" y="{height-20}" font-size="11" fill="{COLORS["muted"]}">{bins[0]:.0f}</text>')
    parts.append(f'<text x="{width-right}" y="{height-20}" text-anchor="end" font-size="11" fill="{COLORS["muted"]}">{bins[-1]:.0f}</text>')
    parts.append(f'<text x="{width/2}" y="{height-8}" text-anchor="middle" font-size="12" fill="{COLORS["muted"]}">{html.escape(x_label)}</text>')
    parts.append(f'<text x="{left-10}" y="{top+8}" text-anchor="end" font-size="11" fill="{COLORS["muted"]}">count</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def grouped_bar_svg(metrics: list[dict[str, float | int | str]], width: int = 840, height: int = 340) -> str:
    parts = svg_header(width, height, "Proxy Metric Comparison", "Demand above the chosen quantile is only a proxy label.")
    left, right, top, bottom = 72, 30, 70, 60
    plot_w, plot_h = width - left - right, height - top - bottom
    groups = ["precision", "recall", "f1"]
    group_labels = ["Precision", "Recall", "F1"]
    methods = [str(row["method"]) for row in metrics]
    colors = [COLORS["mp"], COLORS["sax"]]
    max_val = 1.0
    for frac in [0, 0.25, 0.5, 0.75, 1.0]:
        y = top + plot_h * (1 - frac)
        parts.append(f'<line x1="{left}" y1="{y:.1f}" x2="{width-right}" y2="{y:.1f}" stroke="{COLORS["grid"]}"/>')
        parts.append(f'<text x="{left-8}" y="{y+4:.1f}" text-anchor="end" font-size="11" fill="{COLORS["muted"]}">{frac*100:.0f}%</text>')
    group_w = plot_w / len(groups)
    bar_w = group_w / (len(metrics) + 1)
    for gi, key in enumerate(groups):
        base_x = left + gi * group_w
        for mi, row in enumerate(metrics):
            val = float(row[key])
            h = plot_h * val / max_val
            x = base_x + (mi + 0.5) * bar_w
            y = top + plot_h - h
            parts.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_w*0.75:.1f}" height="{h:.1f}" fill="{colors[mi % len(colors)]}" opacity="0.82"/>')
            parts.append(f'<text x="{x + bar_w*0.375:.1f}" y="{y-5:.1f}" text-anchor="middle" font-size="10" fill="{COLORS["muted"]}">{val*100:.1f}%</text>')
        parts.append(f'<text x="{base_x + group_w/2:.1f}" y="{height-28}" text-anchor="middle" font-size="12" fill="{COLORS["text"]}">{group_labels[gi]}</text>')
    for mi, method in enumerate(methods):
        lx = left + mi * 210
        parts.append(f'<rect x="{lx}" y="{height-18}" width="10" height="10" fill="{colors[mi % len(colors)]}"/>')
        parts.append(f'<text x="{lx+16}" y="{height-9}" font-size="11" fill="{COLORS["muted"]}">{html.escape(method)}</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def confusion_svg(metrics: dict[str, float | int | str], width: int = 520, height: int = 320) -> str:
    title = f"{metrics['method']} Confusion Matrix"
    parts = svg_header(width, height, title, "Rows are actual proxy labels; columns are predictions.")
    vals = np.array([[metrics["tn"], metrics["fp"]], [metrics["fn"], metrics["tp"]]], dtype=float)
    labels = [["TN", "FP"], ["FN", "TP"]]
    row_labels = ["Actual normal", "Actual high"]
    col_labels = ["Pred normal", "Pred anomaly"]
    left, top, cell = 160, 96, 120
    max_val = max(1.0, float(vals.max()))
    for i in range(2):
        parts.append(f'<text x="{left-14}" y="{top+i*cell+cell/2+4:.1f}" text-anchor="end" font-size="12" fill="{COLORS["muted"]}">{row_labels[i]}</text>')
        for j in range(2):
            if i == 0:
                parts.append(f'<text x="{left+j*cell+cell/2:.1f}" y="{top-14}" text-anchor="middle" font-size="12" fill="{COLORS["muted"]}">{col_labels[j]}</text>')
            intensity = vals[i, j] / max_val
            fill = blend("#dbeafe", "#1d4ed8", intensity)
            x = left + j * cell
            y = top + i * cell
            parts.append(f'<rect x="{x}" y="{y}" width="{cell-4}" height="{cell-4}" fill="{fill}" rx="4"/>')
            parts.append(f'<text x="{x+cell/2-2:.1f}" y="{y+cell/2-8:.1f}" text-anchor="middle" font-size="15" font-weight="700" fill="{COLORS["text"]}">{labels[i][j]}</text>')
            parts.append(f'<text x="{x+cell/2-2:.1f}" y="{y+cell/2+14:.1f}" text-anchor="middle" font-size="16" fill="{COLORS["text"]}">{int(vals[i, j]):,}</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def blend(start_hex: str, end_hex: str, amount: float) -> str:
    amount = max(0.0, min(1.0, amount))
    s = np.array([int(start_hex[i : i + 2], 16) for i in (1, 3, 5)])
    e = np.array([int(end_hex[i : i + 2], 16) for i in (1, 3, 5)])
    rgb = (s + (e - s) * amount).astype(int)
    return f"#{rgb[0]:02x}{rgb[1]:02x}{rgb[2]:02x}"


def overlap_svg(mp_times: pd.DatetimeIndex, sax_times: pd.DatetimeIndex, width: int = 760, height: int = 280) -> str:
    mp_set = set(mp_times)
    sax_set = set(sax_times)
    overlap = mp_set & sax_set
    union = mp_set | sax_set
    parts = svg_header(width, height, "Method Overlap", "Low overlap means the methods detect different anomaly definitions.")
    cx1, cx2, cy, r = 310, 450, 150, 92
    parts.append(f'<circle cx="{cx1}" cy="{cy}" r="{r}" fill="{COLORS["mp"]}" opacity="0.28"/>')
    parts.append(f'<circle cx="{cx2}" cy="{cy}" r="{r}" fill="{COLORS["sax"]}" opacity="0.32"/>')
    parts.append(f'<text x="{cx1-62}" y="{cy}" text-anchor="middle" font-size="24" font-weight="700" fill="{COLORS["mp"]}">{len(mp_set-overlap):,}</text>')
    parts.append(f'<text x="{(cx1+cx2)/2}" y="{cy}" text-anchor="middle" font-size="24" font-weight="700" fill="{COLORS["overlap"]}">{len(overlap):,}</text>')
    parts.append(f'<text x="{cx2+62}" y="{cy}" text-anchor="middle" font-size="24" font-weight="700" fill="{COLORS["sax"]}">{len(sax_set-overlap):,}</text>')
    parts.append(f'<text x="{cx1-62}" y="{cy+24}" text-anchor="middle" font-size="11" fill="{COLORS["muted"]}">MP only</text>')
    parts.append(f'<text x="{(cx1+cx2)/2}" y="{cy+24}" text-anchor="middle" font-size="11" fill="{COLORS["muted"]}">both</text>')
    parts.append(f'<text x="{cx2+62}" y="{cy+24}" text-anchor="middle" font-size="11" fill="{COLORS["muted"]}">SAX only</text>')
    jaccard = len(overlap) / len(union) if union else 0.0
    parts.append(f'<text x="{width/2}" y="{height-30}" text-anchor="middle" font-size="13" fill="{COLORS["text"]}">Jaccard similarity: {jaccard:.3f}</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def heatmap_svg(demand: pd.Series, anomaly_mask: pd.Series, width: int = 900, height: int = 390) -> str:
    frame = pd.DataFrame({"demand": demand, "anomaly": anomaly_mask.reindex(demand.index).fillna(False).astype(int)})
    frame["day"] = frame.index.dayofweek
    frame["hour"] = frame.index.hour
    pivot = frame.pivot_table(index="day", columns="hour", values="demand", aggfunc="mean").reindex(index=range(7), columns=range(24))
    anomaly_pivot = frame.pivot_table(index="day", columns="hour", values="anomaly", aggfunc="mean").reindex(index=range(7), columns=range(24))
    parts = svg_header(width, height, "Average Demand by Day and Hour", "Dark cells show recurring demand structure; this is why threshold-only anomalies are weak.")
    days = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    left, top = 72, 78
    cell_w, cell_h = 31, 32
    vals = pivot.values.astype(float)
    finite = vals[np.isfinite(vals)]
    vmin = float(finite.min()) if len(finite) else 0.0
    vmax = float(finite.max()) if len(finite) else 1.0
    for hour in range(24):
        if hour % 3 == 0:
            parts.append(f'<text x="{left+hour*cell_w+cell_w/2:.1f}" y="{top-10}" text-anchor="middle" font-size="10" fill="{COLORS["muted"]}">{hour}</text>')
    for day in range(7):
        parts.append(f'<text x="{left-10}" y="{top+day*cell_h+cell_h/2+4:.1f}" text-anchor="end" font-size="11" fill="{COLORS["muted"]}">{days[day]}</text>')
        for hour in range(24):
            val = pivot.loc[day, hour]
            amount = 0.0 if not np.isfinite(val) or vmax == vmin else (float(val) - vmin) / (vmax - vmin)
            fill = blend("#eef2ff", "#7c2d12", amount)
            x = left + hour * cell_w
            y = top + day * cell_h
            parts.append(f'<rect x="{x}" y="{y}" width="{cell_w-2}" height="{cell_h-2}" fill="{fill}"/>')
            anomaly_rate = anomaly_pivot.loc[day, hour]
            if np.isfinite(anomaly_rate) and anomaly_rate >= 0.10:
                parts.append(f'<circle cx="{x+cell_w/2:.1f}" cy="{y+cell_h/2:.1f}" r="3" fill="{COLORS["overlap"]}" opacity="0.75"/>')
    parts.append(f'<text x="{left}" y="{height-36}" font-size="11" fill="{COLORS["muted"]}">Red dots mark hour/day cells where at least 10% of intervals are flagged by either method.</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def position_lookup(index: pd.DatetimeIndex) -> pd.Series:
    return pd.Series(np.arange(len(index)), index=index)


def marker_payload(
    demand: pd.Series,
    times: Iterable[pd.Timestamp],
    label: str,
    color: str,
    radius: float = 2.5,
) -> dict[str, object]:
    pos = position_lookup(demand.index)
    valid_times = pd.DatetimeIndex(times).intersection(demand.index)
    return {
        "label": label,
        "x": pos.loc[valid_times].values if len(valid_times) else np.array([]),
        "y": demand.loc[valid_times].values if len(valid_times) else np.array([]),
        "color": color,
        "radius": radius,
    }


def slice_time(series: pd.Series, start: pd.Timestamp, end: pd.Timestamp) -> pd.Series:
    return series.loc[(series.index >= start) & (series.index <= end)]


def choose_focus_window(
    demand: pd.Series,
    mp: MethodResult,
    sax: MethodResult,
    focus_days: float,
    focus_start: str | None,
    focus_end: str | None,
) -> tuple[pd.Timestamp, pd.Timestamp]:
    first = pd.Timestamp(demand.index.min())
    last = pd.Timestamp(demand.index.max())
    duration = pd.Timedelta(days=max(0.25, float(focus_days)))
    start = pd.to_datetime(focus_start) if focus_start else None
    end = pd.to_datetime(focus_end) if focus_end else None

    if start is None and end is None:
        overlap = pd.DatetimeIndex(sorted(set(mp.anomaly_times) & set(sax.anomaly_times))).intersection(demand.index)
        if len(overlap):
            center = overlap[len(overlap) // 2]
        else:
            ranked = mp.scores.dropna().sort_values(ascending=False)
            center = ranked.index[0] if not ranked.empty else demand.index[len(demand) // 2]
        half = pd.Timedelta(days=max(0.25, float(focus_days)) / 2)
        start = center - half
        end = center + half
    elif start is None and end is not None:
        start = end - duration
    elif start is not None and end is None:
        end = start + duration

    start = max(pd.Timestamp(start), first)
    end = min(pd.Timestamp(end), last)
    if start >= end:
        raise ValueError(f"Invalid focus window: start {start} must be before end {end}.")
    return start, end


def sax_frequency_svg(sax: MethodResult, width: int = 820, height: int = 320) -> str:
    values = np.asarray(sax.scores.dropna().values, dtype=float)
    parts = svg_header(
        width,
        height,
        "SAX Word Frequency Distribution",
        "Low-frequency words are rare symbolic patterns and become SAX anomalies.",
    )
    left, right, top, bottom = 62, 26, 64, 48
    plot_w, plot_h = width - left - right, height - top - bottom
    if len(values) == 0:
        parts.append(f'<text x="{width/2}" y="{height/2}" text-anchor="middle" fill="{COLORS["muted"]}">No SAX scores available.</text>')
        parts.append("</svg>")
        return "\n".join(parts)

    counts, bins = np.histogram(values, bins=min(28, max(8, int(np.sqrt(len(values))))))
    max_count = max(1, int(counts.max()))
    x_min, x_max = float(bins[0]), float(bins[-1])
    bar_w = plot_w / len(counts)
    for i, count in enumerate(counts):
        h = plot_h * count / max_count
        x = left + i * bar_w
        y = top + plot_h - h
        fill = COLORS["sax"] if bins[i + 1] <= sax.threshold else COLORS["normal"]
        parts.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_w-2:.1f}" height="{h:.1f}" fill="{fill}" opacity="0.78"/>')
    tx = left + float(scale(np.array([sax.threshold]), x_min, x_max, 0, plot_w)[0])
    parts.append(f'<line x1="{tx:.1f}" y1="{top}" x2="{tx:.1f}" y2="{top+plot_h}" stroke="{COLORS["threshold"]}" stroke-dasharray="5 5"/>')
    parts.append(f'<text x="{tx+6:.1f}" y="{top+12}" font-size="11" fill="{COLORS["threshold"]}">rare-word threshold</text>')
    parts.append(f'<line x1="{left}" y1="{top+plot_h}" x2="{width-right}" y2="{top+plot_h}" stroke="#9ca3af"/>')
    parts.append(f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top+plot_h}" stroke="#9ca3af"/>')
    parts.append(f'<text x="{left}" y="{height-20}" font-size="11" fill="{COLORS["muted"]}">{x_min:.0f}</text>')
    parts.append(f'<text x="{width-right}" y="{height-20}" text-anchor="end" font-size="11" fill="{COLORS["muted"]}">{x_max:.0f}</text>')
    parts.append(f'<text x="{width/2}" y="{height-8}" text-anchor="middle" font-size="12" fill="{COLORS["muted"]}">SAX word frequency</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def local_z(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    mean = float(np.nanmean(values))
    std = float(np.nanstd(values))
    if not np.isfinite(std) or std <= 1e-8:
        return np.zeros_like(values)
    return (values - mean) / std


def anomaly_explanation_svg(
    demand: pd.Series,
    demand_norm: pd.Series,
    mp: MethodResult,
    sax: MethodResult,
    high_demand: pd.Series,
    window_size: int,
    focus_start: pd.Timestamp,
    focus_end: pd.Timestamp,
    width: int = 980,
    height: int = 430,
) -> str:
    focused_scores = slice_time(mp.scores, focus_start, focus_end).dropna()
    focused_anomalies = focused_scores.loc[focused_scores.index.intersection(mp.anomaly_times)]
    if not focused_anomalies.empty:
        target_time = focused_anomalies.sort_values(ascending=False).index[0]
    else:
        target_time = mp.scores.dropna().sort_values(ascending=False).index[0]

    end_pos = int(demand_norm.index.get_loc(target_time))
    start_pos = end_pos - window_size + 1
    if start_pos < 0:
        start_pos = 0
        end_pos = window_size - 1
        target_time = demand_norm.index[end_pos]

    windows = rolling_z_windows(demand_norm.values.astype(float), window_size).astype(float)
    target_idx = end_pos - window_size + 1
    target_shape = windows[target_idx]

    end_times = demand_norm.index[window_size - 1 :]
    anomaly_union = set(mp.anomaly_times) | set(sax.anomaly_times)
    candidate_mask = np.array(
        [
            (end_time not in anomaly_union) and (abs(i - target_idx) > window_size)
            for i, end_time in enumerate(end_times)
        ],
        dtype=bool,
    )
    if not candidate_mask.any():
        candidate_mask = np.ones(len(windows), dtype=bool)
        candidate_mask[max(0, target_idx - window_size) : min(len(windows), target_idx + window_size + 1)] = False

    candidate_windows = windows[candidate_mask]
    dists = np.linalg.norm(candidate_windows - target_shape, axis=1)
    nearest_candidate_pos = int(np.argmin(dists))
    candidate_indices = np.flatnonzero(candidate_mask)
    nearest_idx = int(candidate_indices[nearest_candidate_pos])
    nearest_time = end_times[nearest_idx]
    nearest_shape = windows[nearest_idx]
    typical_shape = np.nanmedian(candidate_windows, axis=0)
    nearest_dist = float(dists[nearest_candidate_pos])

    mp_score = float(mp.scores.loc[target_time])
    score_percentile = float((mp.scores.dropna().values <= mp_score).mean() * 100)
    high_points = int(high_demand.iloc[start_pos : end_pos + 1].sum())
    target_raw = demand.iloc[start_pos : end_pos + 1].values.astype(float)
    nearest_raw = demand.iloc[nearest_idx : nearest_idx + window_size].values.astype(float)

    parts = svg_header(
        width,
        height,
        "Why This Window Is Anomalous",
        "The detected window is compared with its closest non-anomalous window and a typical median shape.",
    )
    left, right, top, bottom = 72, 330, 82, 64
    plot_w, plot_h = width - left - right, height - top - bottom
    shapes = [target_shape, nearest_shape, typical_shape]
    flat = np.concatenate(shapes)
    y_min, y_max = float(np.nanmin(flat)), float(np.nanmax(flat))
    if y_min == y_max:
        y_min, y_max = -1.0, 1.0
    pad = (y_max - y_min) * 0.12
    y_min -= pad
    y_max += pad

    for frac in [0.0, 0.25, 0.5, 0.75, 1.0]:
        y = top + plot_h * frac
        val = y_max - (y_max - y_min) * frac
        parts.append(f'<line x1="{left}" y1="{y:.1f}" x2="{left+plot_w}" y2="{y:.1f}" stroke="{COLORS["grid"]}"/>')
        parts.append(f'<text x="{left-8}" y="{y+4:.1f}" text-anchor="end" font-size="11" fill="{COLORS["muted"]}">{val:.1f}</text>')
    parts.append(f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top+plot_h}" stroke="#9ca3af"/>')
    parts.append(f'<line x1="{left}" y1="{top+plot_h}" x2="{left+plot_w}" y2="{top+plot_h}" stroke="#9ca3af"/>')

    series = [
        ("Detected anomaly", target_shape, COLORS["overlap"], 3.0),
        ("Closest non-anomaly", nearest_shape, COLORS["normal"], 2.2),
        ("Typical median shape", typical_shape, "#059669", 2.2),
    ]
    for label, values, color, stroke_width in series:
        x = left + scale(np.arange(window_size, dtype=float), 0, max(1, window_size - 1), 0, plot_w)
        y = top + scale(values, y_min, y_max, plot_h, 0)
        points = " ".join(f"{px:.1f},{py:.1f}" for px, py in zip(x, y))
        parts.append(f'<polyline fill="none" stroke="{color}" stroke-width="{stroke_width}" points="{points}"/>')

    for i, (label, _values, color, _stroke_width) in enumerate(series):
        legend_y = top + 8 + i * 24
        parts.append(f'<line x1="{left+plot_w+32}" y1="{legend_y}" x2="{left+plot_w+62}" y2="{legend_y}" stroke="{color}" stroke-width="3"/>')
        parts.append(f'<text x="{left+plot_w+70}" y="{legend_y+4}" font-size="12" fill="{COLORS["text"]}">{html.escape(label)}</text>')

    panel_x = left + plot_w + 32
    panel_y = top + 100
    info_lines = [
        ("Anomaly ends", f"{target_time:%Y-%m-%d %H:%M}"),
        ("Closest normal ends", f"{nearest_time:%Y-%m-%d %H:%M}"),
        ("MP score", f"{mp_score:.2f}"),
        ("MP threshold", f"{mp.threshold:.2f}"),
        ("Score percentile", f"{score_percentile:.1f}th"),
        ("Closest shape distance", f"{nearest_dist:.2f}"),
        ("High-demand points in window", f"{high_points}/{window_size}"),
        ("Anomaly raw demand", f"{int(np.nanmin(target_raw))}-{int(np.nanmax(target_raw))} bookings"),
        ("Closest raw demand", f"{int(np.nanmin(nearest_raw))}-{int(np.nanmax(nearest_raw))} bookings"),
    ]
    parts.append(f'<rect x="{panel_x-12}" y="{panel_y-22}" width="292" height="218" fill="#f9fafb" stroke="#e5e7eb" rx="6"/>')
    for i, (name, value) in enumerate(info_lines):
        y = panel_y + i * 22
        parts.append(f'<text x="{panel_x}" y="{y}" font-size="11" fill="{COLORS["muted"]}">{html.escape(name)}</text>')
        parts.append(f'<text x="{panel_x+168}" y="{y}" font-size="11" font-weight="700" fill="{COLORS["text"]}">{html.escape(value)}</text>')

    parts.append(
        f'<text x="{left + plot_w/2:.1f}" y="{height-26}" text-anchor="middle" font-size="12" fill="{COLORS["muted"]}">4-hour window, 15-minute intervals, locally z-normalized</text>'
    )
    parts.append(
        f'<text transform="translate(18,{top + plot_h/2:.1f}) rotate(-90)" text-anchor="middle" font-size="12" fill="{COLORS["muted"]}">shape value</text>'
    )
    parts.append("</svg>")
    return "\n".join(parts)


def build_figure_svgs(
    demand: pd.Series,
    high_demand: pd.Series,
    demand_threshold: float,
    mp: MethodResult,
    sax: MethodResult,
    metrics: list[dict[str, float | int | str]],
    lead_times: list[float],
    anomaly_mask: pd.Series,
    demand_norm: pd.Series,
    window_size: int,
    focus_start: pd.Timestamp,
    focus_end: pd.Timestamp,
) -> dict[str, str]:
    focused_demand = slice_time(demand, focus_start, focus_end)
    focused_high_demand = slice_time(high_demand, focus_start, focus_end)
    focused_mp_scores = slice_time(mp.scores, focus_start, focus_end)
    mp_metrics = next(row for row in metrics if row["method"] == "Matrix Profile")
    sax_metrics = next(row for row in metrics if row["method"] == "SAX")

    focus_label = f"{focus_start:%Y-%m-%d} to {focus_end:%Y-%m-%d}"
    return {
        "01_focused_demand_anomalies.svg": line_chart_svg(
            "Focused Demand With Pattern Anomalies",
            focused_demand.index,
            focused_demand.values,
            "15-min bookings",
            markers=[
                marker_payload(focused_demand, focused_high_demand[focused_high_demand].index, "High-demand proxy", COLORS["threshold"], 2.5),
                marker_payload(focused_demand, mp.anomaly_times, "Matrix Profile", COLORS["mp"], 2.8),
                marker_payload(focused_demand, sax.anomaly_times, "SAX", COLORS["sax"], 2.8),
            ],
            threshold=demand_threshold,
            subtitle=f"Focused period: {focus_label}. This avoids hiding details across the full dataset.",
        ),
        "02_matrix_profile_score.svg": line_chart_svg(
            "Focused Matrix Profile Score",
            focused_mp_scores.index,
            focused_mp_scores.values,
            "distance to nearest subsequence",
            markers=[
                marker_payload(
                    pd.Series(focused_mp_scores.values, index=focused_mp_scores.index),
                    mp.anomaly_times,
                    "MP discord",
                    COLORS["mp"],
                    2.8,
                )
            ],
            threshold=mp.threshold,
            subtitle=mp.note,
        ),
        "03_sax_word_frequency.svg": sax_frequency_svg(sax),
        "04_proxy_metrics.svg": grouped_bar_svg(metrics),
        "05_confusion_matrix_mp.svg": confusion_svg(mp_metrics),
        "06_confusion_matrix_sax.svg": confusion_svg(sax_metrics),
        "07_method_overlap.svg": overlap_svg(mp.anomaly_times, sax.anomaly_times),
        "08_seasonality_heatmap.svg": heatmap_svg(demand, anomaly_mask),
        "09_representative_windows.svg": representative_windows_svg(demand_norm, mp, sax, window_size=window_size),
        "10_lead_time_histogram.svg": histogram_svg("Lead Time Before High-Demand Proxy Events", lead_times, "minutes before high-demand event"),
        "11_why_anomaly_comparison.svg": anomaly_explanation_svg(
            demand=demand,
            demand_norm=demand_norm,
            mp=mp,
            sax=sax,
            high_demand=high_demand,
            window_size=window_size,
            focus_start=focus_start,
            focus_end=focus_end,
        ),
    }


def representative_windows_svg(
    demand_norm: pd.Series,
    mp: MethodResult,
    sax: MethodResult,
    window_size: int,
    width: int = 860,
    height: int = 360,
) -> str:
    mp_set = set(mp.anomaly_times)
    sax_set = set(sax.anomaly_times)
    examples: list[tuple[str, pd.Timestamp, str]] = []

    mp_only = list(mp_set - sax_set)
    sax_only = list(sax_set - mp_set)
    both = list(mp_set & sax_set)
    if mp_only:
        best = mp.scores.loc[pd.DatetimeIndex(mp_only).intersection(mp.scores.index)].sort_values(ascending=False)
        if not best.empty:
            examples.append(("MP only", best.index[0], COLORS["mp"]))
    if sax_only:
        best = sax.scores.loc[pd.DatetimeIndex(sax_only).intersection(sax.scores.index)].sort_values(ascending=True)
        if not best.empty:
            examples.append(("SAX only", best.index[0], COLORS["sax"]))
    if both:
        both_index = pd.DatetimeIndex(both).intersection(demand_norm.index).sort_values()
        if len(both_index):
            examples.append(("Overlap", both_index[len(both_index) // 2], COLORS["overlap"]))

    anomaly_union = mp_set | sax_set
    normal_candidates = [t for t in demand_norm.index[window_size - 1 :] if t not in anomaly_union]
    if normal_candidates:
        examples.append(("Typical", normal_candidates[len(normal_candidates) // 2], COLORS["normal"]))

    parts = svg_header(width, height, "Representative 4-Hour Window Shapes", "Compare anomaly shapes rather than only anomaly counts.")
    left, right, top, bottom = 62, 160, 72, 52
    plot_w, plot_h = width - left - right, height - top - bottom
    parts.append(f'<line x1="{left}" y1="{top}" x2="{left}" y2="{height-bottom}" stroke="#9ca3af"/>')
    parts.append(f'<line x1="{left}" y1="{height-bottom}" x2="{width-right}" y2="{height-bottom}" stroke="#9ca3af"/>')
    for frac in [0.0, 0.5, 1.0]:
        y = top + plot_h * frac
        parts.append(f'<line x1="{left}" y1="{y:.1f}" x2="{width-right}" y2="{y:.1f}" stroke="{COLORS["grid"]}"/>')

    all_windows: list[np.ndarray] = []
    resolved: list[tuple[str, pd.Timestamp, str, np.ndarray]] = []
    for label, end_time, color in examples:
        end_pos = demand_norm.index.get_loc(end_time)
        start_pos = end_pos - window_size + 1
        if start_pos < 0:
            continue
        values = demand_norm.iloc[start_pos : end_pos + 1].values.astype(float)
        values = values - np.nanmean(values)
        std = np.nanstd(values)
        values = values / std if std > 0 else values
        all_windows.append(values)
        resolved.append((label, end_time, color, values))

    if not resolved:
        parts.append(f'<text x="{width/2}" y="{height/2}" text-anchor="middle" fill="{COLORS["muted"]}">No representative windows found.</text>')
        parts.append("</svg>")
        return "\n".join(parts)

    flat = np.concatenate(all_windows)
    y_min, y_max = float(np.nanmin(flat)), float(np.nanmax(flat))
    if y_min == y_max:
        y_min, y_max = -1.0, 1.0
    for label, end_time, color, values in resolved:
        x = left + scale(np.arange(window_size, dtype=float), 0, max(1, window_size - 1), 0, plot_w)
        y = top + scale(values, y_min, y_max, plot_h, 0)
        points = " ".join(f"{px:.1f},{py:.1f}" for px, py in zip(x, y))
        parts.append(f'<polyline fill="none" stroke="{color}" stroke-width="2.2" points="{points}"/>')
    for i, (label, end_time, color, _values) in enumerate(resolved):
        y = top + 22 + i * 42
        parts.append(f'<line x1="{width-right+28}" y1="{y}" x2="{width-right+56}" y2="{y}" stroke="{color}" stroke-width="3"/>')
        parts.append(f'<text x="{width-right+64}" y="{y+4}" font-size="11" fill="{COLORS["text"]}">{html.escape(label)}</text>')
        parts.append(f'<text x="{width-right+64}" y="{y+19}" font-size="10" fill="{COLORS["muted"]}">{end_time:%Y-%m-%d %H:%M}</text>')
    parts.append(f'<text x="{left + plot_w/2:.1f}" y="{height-18}" text-anchor="middle" font-size="12" fill="{COLORS["muted"]}">Window position, 15-minute intervals</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def write_outputs(
    output_dir: Path,
    demand: pd.Series,
    demand_norm: pd.Series,
    high_demand: pd.Series,
    demand_threshold: float,
    mp: MethodResult,
    sax: MethodResult,
    metrics: list[dict[str, float | int | str]],
    lookback_minutes: int,
    window_size: int,
    focus_days: float,
    focus_start_arg: str | None,
    focus_end_arg: str | None,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    anomaly_mask = pd.Series(False, index=demand.index)
    anomaly_mask.loc[anomaly_mask.index.intersection(mp.anomaly_times)] = True
    anomaly_mask.loc[anomaly_mask.index.intersection(sax.anomaly_times)] = True

    details = pd.DataFrame(index=demand.index)
    details["demand"] = demand
    details["demand_z"] = demand_norm
    details["is_high_demand_proxy"] = high_demand
    details["is_matrix_profile_anomaly"] = False
    details["is_sax_anomaly"] = False
    details.loc[details.index.intersection(mp.anomaly_times), "is_matrix_profile_anomaly"] = True
    details.loc[details.index.intersection(sax.anomaly_times), "is_sax_anomaly"] = True
    details["matrix_profile_score"] = mp.scores.reindex(details.index)
    details["sax_word_frequency"] = sax.scores.reindex(details.index)
    details.to_csv(output_dir / "anomaly_details.csv", index_label="datetime")

    metrics_df = pd.DataFrame(metrics)
    metrics_df.to_csv(output_dir / "metrics_summary.csv", index=False)

    mp_leads = compute_lead_times(mp.anomaly_times, high_demand[high_demand].index, lookback_minutes)
    focus_start, focus_end = choose_focus_window(demand, mp, sax, focus_days, focus_start_arg, focus_end_arg)
    figure_svgs = build_figure_svgs(
        demand=demand,
        high_demand=high_demand,
        demand_threshold=demand_threshold,
        mp=mp,
        sax=sax,
        metrics=metrics,
        lead_times=mp_leads,
        anomaly_mask=anomaly_mask,
        demand_norm=demand_norm,
        window_size=window_size,
        focus_start=focus_start,
        focus_end=focus_end,
    )
    image_dir = output_dir / "images"
    image_dir.mkdir(parents=True, exist_ok=True)
    for filename, svg in figure_svgs.items():
        (image_dir / filename).write_text(svg, encoding="utf-8")

    report = build_html_report(
        demand=demand,
        high_demand=high_demand,
        demand_threshold=demand_threshold,
        mp=mp,
        sax=sax,
        metrics=metrics,
        lead_times=mp_leads,
        anomaly_mask=anomaly_mask,
        demand_norm=demand_norm,
        window_size=window_size,
        focus_start=focus_start,
        focus_end=focus_end,
        figure_svgs=figure_svgs,
    )
    (output_dir / "analysis_report.html").write_text(report, encoding="utf-8")
    print(f"Wrote {output_dir / 'analysis_report.html'}")
    print(f"Wrote {image_dir}")
    print(f"Wrote {output_dir / 'metrics_summary.csv'}")
    print(f"Wrote {output_dir / 'anomaly_details.csv'}")


def build_html_report(
    demand: pd.Series,
    high_demand: pd.Series,
    demand_threshold: float,
    mp: MethodResult,
    sax: MethodResult,
    metrics: list[dict[str, float | int | str]],
    lead_times: list[float],
    anomaly_mask: pd.Series,
    demand_norm: pd.Series,
    window_size: int,
    focus_start: pd.Timestamp,
    focus_end: pd.Timestamp,
    figure_svgs: dict[str, str],
) -> str:
    mp_set = set(mp.anomaly_times)
    sax_set = set(sax.anomaly_times)
    overlap = mp_set & sax_set
    demand_svg = figure_svgs["01_focused_demand_anomalies.svg"]
    mp_svg = figure_svgs["02_matrix_profile_score.svg"]
    sax_svg = figure_svgs["03_sax_word_frequency.svg"]
    comparison_svg = figure_svgs["04_proxy_metrics.svg"]
    cm_mp = figure_svgs["05_confusion_matrix_mp.svg"]
    cm_sax = figure_svgs["06_confusion_matrix_sax.svg"]
    overlap_chart = figure_svgs["07_method_overlap.svg"]
    heatmap = figure_svgs["08_seasonality_heatmap.svg"]
    windows = figure_svgs["09_representative_windows.svg"]
    lead_svg = figure_svgs["10_lead_time_histogram.svg"]
    why_anomaly_svg = figure_svgs["11_why_anomaly_comparison.svg"]

    style = """
    body { font-family: Arial, sans-serif; color: #111827; margin: 0; background: #f9fafb; }
    main { max-width: 1120px; margin: 0 auto; padding: 28px; }
    section { background: white; border: 1px solid #e5e7eb; border-radius: 8px; padding: 22px; margin: 18px 0; }
    h1 { margin: 0 0 8px; font-size: 28px; }
    h2 { margin: 0 0 12px; font-size: 20px; }
    p { line-height: 1.55; }
    .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 12px; }
    .card { border: 1px solid #e5e7eb; border-radius: 8px; padding: 14px; background: #ffffff; }
    .metric { font-size: 24px; font-weight: 700; margin-top: 4px; }
    .muted { color: #6b7280; font-size: 13px; }
    table { border-collapse: collapse; width: 100%; }
    th, td { border-bottom: 1px solid #e5e7eb; padding: 9px 8px; text-align: left; }
    th { background: #f3f4f6; }
    .figure { margin-top: 10px; }
    """

    rows = "\n".join(
        f"<tr><td>{html.escape(str(row['method']))}</td>"
        f"<td>{int(row['total_anomalies']):,}</td>"
        f"<td>{float(row['precision']) * 100:.2f}%</td>"
        f"<td>{float(row['recall']) * 100:.2f}%</td>"
        f"<td>{float(row['f1']) * 100:.2f}%</td>"
        f"<td>{float(row['accuracy']) * 100:.2f}%</td>"
        f"<td>{float(row['mean_lead_time_minutes']):.2f}</td></tr>"
        for row in metrics
    )

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>Time Series Course Concept Analysis</title>
<style>{style}</style>
</head>
<body>
<main>
<section>
<h1>Time Series Course Concept Analysis</h1>
<p class="muted">Generated from the ride-booking demand series. Focused charts show {focus_start:%Y-%m-%d %H:%M} to {focus_end:%Y-%m-%d %H:%M}.</p>
<p>This report supports the final-project argument that demand surge detection is not only a threshold problem. Matrix Profile and SAX analyze 4-hour temporal shapes, while the high-demand threshold is used only as a proxy for evaluation.</p>
<div class="grid">
  <div class="card"><div class="muted">Demand samples</div><div class="metric">{len(demand):,}</div></div>
  <div class="card"><div class="muted">High-demand proxy threshold</div><div class="metric">{demand_threshold:.2f}</div></div>
  <div class="card"><div class="muted">Matrix Profile anomalies</div><div class="metric">{len(mp.anomaly_times):,}</div></div>
  <div class="card"><div class="muted">SAX anomalies</div><div class="metric">{len(sax.anomaly_times):,}</div></div>
  <div class="card"><div class="muted">Overlapping anomalies</div><div class="metric">{len(overlap):,}</div></div>
</div>
</section>

<section>
<h2>Metric Summary</h2>
<table>
<thead><tr><th>Method</th><th>Anomalies</th><th>Precision</th><th>Recall</th><th>F1</th><th>Accuracy</th><th>Mean lead time</th></tr></thead>
<tbody>{rows}</tbody>
</table>
<p>The precision and recall are low because the proxy label measures high demand, while Matrix Profile and SAX measure unusual temporal shape. This distinction is central to the analysis.</p>
</section>

<section><h2>Focused Demand Overview</h2><div class="figure">{demand_svg}</div><p>This figure checks whether pattern anomalies are simply high points. The narrowed time range makes individual detections visible instead of compressing the whole dataset into one dense plot.</p></section>
<section><h2>Matrix Profile Evidence</h2><div class="figure">{mp_svg}</div><p>High Matrix Profile values mark windows whose 4-hour shape has no close match elsewhere. This is the direct course-concept evidence for discord discovery.</p></section>
<section><h2>Why This Window Is Anomalous</h2><div class="figure">{why_anomaly_svg}</div><p>This figure compares one detected anomaly with the closest non-anomalous shape and the typical median shape. The key point is that the anomaly is unusual because of its temporal shape, not only because one point is high.</p></section>
<section><h2>SAX/PAA Evidence</h2><div class="figure">{sax_svg}</div><p>SAX converts each window into a symbolic word and flags rare words. This visual supports the dimensionality-reduction and symbolic-representation argument.</p></section>
<section><h2>Lead-Time Evidence</h2><div class="figure">{lead_svg}</div><p>Lead time is operationally important because it shows whether a pattern anomaly can appear before a high-demand proxy event.</p></section>
<section><h2>Proxy Metrics</h2><div class="figure">{comparison_svg}</div><p>Use this figure to explain why accuracy is misleading with imbalanced time series data. Precision, recall, F1, and lead time are more informative.</p></section>
<section><h2>Confusion Matrices</h2><div class="grid"><div>{cm_mp}</div><div>{cm_sax}</div></div></section>
<section><h2>Matrix Profile vs SAX</h2><div class="figure">{overlap_chart}</div><p>Low overlap means the two course concepts are complementary. Matrix Profile detects nearest-neighbor dissimilarity; SAX detects rare symbolic representations.</p></section>
<section><h2>Seasonality Context</h2><div class="figure">{heatmap}</div><p>Regular hour/day structure explains why a high-demand threshold alone is weak. Some high demand is expected, so unusual shape is a better time-series question.</p></section>
<section><h2>Representative Shapes</h2><div class="figure">{windows}</div><p>This is the best figure for qualitative discussion. Compare the shape of typical, Matrix Profile-only, SAX-only, and overlapping windows.</p></section>
</main>
</body>
</html>
"""


def main() -> None:
    args = parse_args()
    ensure_dependencies()
    csv_path = Path(args.csv)
    output_dir = Path(args.output)

    demand = load_demand(csv_path, args.freq, args.dayfirst)
    demand_norm = z_normalize_series(demand)
    ts = demand_norm.values.astype(float)
    demand_threshold = float(demand.quantile(args.demand_quantile))
    high_demand = demand > demand_threshold

    mp = compute_matrix_profile(
        ts=ts,
        index=demand.index,
        window_size=args.window_size,
        percentile=args.mp_percentile,
        reference_stride=args.mp_reference_stride,
        no_stumpy=args.no_stumpy,
    )
    sax = compute_sax(
        ts=ts,
        index=demand.index,
        window_size=args.window_size,
        paa_size=args.sax_paa,
        alphabet_size=args.sax_alphabet,
        percentile=args.sax_percentile,
    )

    metrics = [
        evaluate_method(mp, demand, high_demand, args.lookback_minutes),
        evaluate_method(sax, demand, high_demand, args.lookback_minutes),
    ]

    write_outputs(
        output_dir=output_dir,
        demand=demand,
        demand_norm=demand_norm,
        high_demand=high_demand,
        demand_threshold=demand_threshold,
        mp=mp,
        sax=sax,
        metrics=metrics,
        lookback_minutes=args.lookback_minutes,
        window_size=args.window_size,
        focus_days=args.focus_days,
        focus_start_arg=args.focus_start,
        focus_end_arg=args.focus_end,
    )


if __name__ == "__main__":
    main()
