#!/usr/bin/env python3
"""Parameter sensitivity analysis for the Uber anomaly detection project.

This script generates visual evidence for why the current parameters were
chosen: 15-minute intervals, 4-hour windows, 95th percentile Matrix Profile
threshold, 90th percentile demand proxy, SAX PAA=4, SAX alphabet=5, and
240-minute lead-time lookback.

It uses the lightweight helpers from visualize_course_analysis.py and defaults
to the approximate Matrix Profile fallback so it can run without STUMPY.
"""

from __future__ import annotations

import argparse
import html
from pathlib import Path
from statistics import NormalDist

import visualize_course_analysis as viz


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate parameter sensitivity visuals.")
    parser.add_argument("--csv", default="ncr_ride_bookings.csv", help="Input CSV file.")
    parser.add_argument("--output", default="parameter_outputs", help="Output directory.")
    parser.add_argument("--freq", default="15min", help="Demand resampling interval.")
    parser.add_argument("--dayfirst", action="store_true", help="Parse dates with day-first ordering.")
    parser.add_argument("--reference-stride", type=int, default=16, help="Reference stride for approximate MP.")
    parser.add_argument("--window-sizes", default="8,12,16,24,32", help="Comma-separated window sizes.")
    parser.add_argument("--mp-percentiles", default="90,92.5,95,97.5,99", help="Comma-separated MP thresholds.")
    parser.add_argument("--proxy-quantiles", default="0.85,0.90,0.95", help="Comma-separated demand proxy quantiles.")
    return parser.parse_args()


def parse_ints(raw: str) -> list[int]:
    return [int(part.strip()) for part in raw.split(",") if part.strip()]


def parse_floats(raw: str) -> list[float]:
    return [float(part.strip()) for part in raw.split(",") if part.strip()]


def metric_for_times(name, scores, anomaly_times, threshold, demand, high_demand, lookback_minutes, note):
    result = viz.MethodResult(
        name=name,
        scores=scores,
        anomaly_times=viz.pd.DatetimeIndex(anomaly_times),
        threshold=float(threshold),
        score_direction="higher",
        note=note,
    )
    return viz.evaluate_method(result, demand, high_demand, lookback_minutes)


def sax_words(ts, index, window_size: int, paa_size: int, alphabet_size: int):
    np = viz.np
    normal = NormalDist()
    breakpoints = np.array([normal.inv_cdf(i / alphabet_size) for i in range(1, alphabet_size)], dtype=float)
    words: list[str] = []
    sax_index = []
    for start in range(0, len(ts) - window_size + 1):
        subseq = ts[start : start + window_size]
        std = float(np.std(subseq))
        sub_norm = np.zeros_like(subseq) if std <= 1e-8 else (subseq - float(np.mean(subseq))) / std
        paa_values = [float(np.mean(chunk)) for chunk in np.array_split(sub_norm, paa_size)]
        word = "".join(chr(97 + int(code)) for code in np.digitize(paa_values, breakpoints))
        words.append(word)
        sax_index.append(index[start + window_size - 1])
    return viz.pd.Series(words, index=viz.pd.DatetimeIndex(sax_index), name="sax_word")


def compute_sax_metrics(ts, index, demand, high_demand, window_size, paa_size, alphabet_size, rare_percentile):
    pd = viz.pd
    np = viz.np
    words = sax_words(ts, index, window_size, paa_size, alphabet_size)
    counts = words.value_counts()
    frequencies = words.map(counts).astype(float)
    threshold = float(np.percentile(frequencies.values, rare_percentile))
    anomaly_times = frequencies[frequencies <= threshold].index
    result = viz.MethodResult(
        name="SAX",
        scores=pd.Series(frequencies.values, index=frequencies.index, name="sax_frequency"),
        anomaly_times=pd.DatetimeIndex(anomaly_times),
        threshold=threshold,
        score_direction="lower",
        note=f"PAA={paa_size}, alphabet={alphabet_size}",
    )
    metrics = viz.evaluate_method(result, demand, high_demand, 240)
    metrics["paa_size"] = paa_size
    metrics["alphabet_size"] = alphabet_size
    metrics["unique_words"] = int(len(counts))
    metrics["rare_threshold"] = threshold
    return metrics


def svg_bar_line(title, subtitle, x_labels, bars, lines, y1_label, y2_label, filename_hint=""):
    np = viz.np
    colors = viz.COLORS
    width, height = 940, 390
    left, right, top, bottom = 74, 72, 70, 64
    plot_w, plot_h = width - left - right, height - top - bottom
    parts = viz.svg_header(width, height, title, subtitle)
    x_count = max(1, len(x_labels))
    bar_max = max(1.0, max(float(v) for v in bars))
    line_values = [float(v) for _name, vals, _color in lines for v in vals]
    line_max = max(0.01, max(line_values) if line_values else 1.0)
    line_min = min(0.0, min(line_values) if line_values else 0.0)
    if line_max == line_min:
        line_max = line_min + 1.0

    for frac in [0.0, 0.25, 0.5, 0.75, 1.0]:
        y = top + plot_h * frac
        left_val = bar_max * (1 - frac)
        right_val = line_min + (line_max - line_min) * (1 - frac)
        parts.append(f'<line x1="{left}" y1="{y:.1f}" x2="{width-right}" y2="{y:.1f}" stroke="{colors["grid"]}"/>')
        parts.append(f'<text x="{left-8}" y="{y+4:.1f}" text-anchor="end" font-size="11" fill="{colors["muted"]}">{left_val:.0f}</text>')
        parts.append(f'<text x="{width-right+8}" y="{y+4:.1f}" font-size="11" fill="{colors["muted"]}">{right_val:.2f}</text>')

    slot = plot_w / x_count
    bar_w = slot * 0.48
    for i, value in enumerate(bars):
        h = plot_h * float(value) / bar_max
        x = left + i * slot + (slot - bar_w) / 2
        y = top + plot_h - h
        parts.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_w:.1f}" height="{h:.1f}" fill="{colors["normal"]}" opacity="0.72"/>')
        parts.append(f'<text x="{left+i*slot+slot/2:.1f}" y="{height-36}" text-anchor="middle" font-size="11" fill="{colors["text"]}">{html.escape(str(x_labels[i]))}</text>')

    for name, vals, color in lines:
        points = []
        for i, value in enumerate(vals):
            x = left + i * slot + slot / 2
            y = top + plot_h - ((float(value) - line_min) / (line_max - line_min)) * plot_h
            points.append((x, y))
        point_str = " ".join(f"{x:.1f},{y:.1f}" for x, y in points)
        parts.append(f'<polyline fill="none" stroke="{color}" stroke-width="2.4" points="{point_str}"/>')
        for x, y in points:
            parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.8" fill="{color}"/>')

    legend_x = left
    legend_y = height - 16
    parts.append(f'<rect x="{legend_x}" y="{legend_y-9}" width="10" height="10" fill="{colors["normal"]}" opacity="0.72"/>')
    parts.append(f'<text x="{legend_x+16}" y="{legend_y}" font-size="11" fill="{colors["muted"]}">{html.escape(y1_label)}</text>')
    offset = 180
    for name, _vals, color in lines:
        lx = legend_x + offset
        parts.append(f'<line x1="{lx}" y1="{legend_y-4}" x2="{lx+18}" y2="{legend_y-4}" stroke="{color}" stroke-width="2.4"/>')
        parts.append(f'<text x="{lx+24}" y="{legend_y}" font-size="11" fill="{colors["muted"]}">{html.escape(name)}</text>')
        offset += 150

    parts.append(f'<text transform="translate(18,{top+plot_h/2:.1f}) rotate(-90)" text-anchor="middle" font-size="12" fill="{colors["muted"]}">{html.escape(y1_label)}</text>')
    parts.append(f'<text transform="translate({width-18},{top+plot_h/2:.1f}) rotate(90)" text-anchor="middle" font-size="12" fill="{colors["muted"]}">{html.escape(y2_label)}</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def svg_heat_table(title, subtitle, rows, columns, values, fmt="{:.2f}"):
    np = viz.np
    colors = viz.COLORS
    width, height = 880, 340
    left, top = 144, 82
    cell_w, cell_h = 92, 46
    parts = viz.svg_header(width, height, title, subtitle)
    numeric = np.array(values, dtype=float)
    finite = numeric[np.isfinite(numeric)]
    vmin = float(finite.min()) if len(finite) else 0.0
    vmax = float(finite.max()) if len(finite) else 1.0
    for j, col in enumerate(columns):
        parts.append(f'<text x="{left+j*cell_w+cell_w/2:.1f}" y="{top-16}" text-anchor="middle" font-size="11" fill="{colors["muted"]}">{html.escape(str(col))}</text>')
    for i, row in enumerate(rows):
        parts.append(f'<text x="{left-12}" y="{top+i*cell_h+cell_h/2+4:.1f}" text-anchor="end" font-size="11" fill="{colors["muted"]}">{html.escape(str(row))}</text>')
        for j, _col in enumerate(columns):
            val = numeric[i, j]
            amount = 0.0 if vmax == vmin else (val - vmin) / (vmax - vmin)
            fill = viz.blend("#eff6ff", "#1d4ed8", float(amount))
            x = left + j * cell_w
            y = top + i * cell_h
            parts.append(f'<rect x="{x}" y="{y}" width="{cell_w-3}" height="{cell_h-3}" fill="{fill}"/>')
            parts.append(f'<text x="{x+cell_w/2:.1f}" y="{y+cell_h/2+4:.1f}" text-anchor="middle" font-size="12" fill="{colors["text"]}">{fmt.format(val)}</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def svg_parameter_cards(rows):
    colors = viz.COLORS
    width, height = 1040, 430
    parts = viz.svg_header(width, height, "Recommended Parameter Choices", "Chosen values balance interpretability, operational meaning, and stable anomaly rates.")
    x0, y0 = 42, 78
    card_w, card_h = 300, 96
    for i, row in enumerate(rows):
        col = i % 3
        r = i // 3
        x = x0 + col * (card_w + 28)
        y = y0 + r * (card_h + 28)
        parts.append(f'<rect x="{x}" y="{y}" width="{card_w}" height="{card_h}" fill="#f9fafb" stroke="#d1d5db" rx="8"/>')
        parts.append(f'<text x="{x+16}" y="{y+24}" font-size="12" font-weight="700" fill="{colors["muted"]}">{html.escape(row["parameter"])}</text>')
        parts.append(f'<text x="{x+16}" y="{y+52}" font-size="22" font-weight="700" fill="{colors["text"]}">{html.escape(row["choice"])}</text>')
        parts.append(f'<text x="{x+16}" y="{y+76}" font-size="11" fill="{colors["muted"]}">{html.escape(row["reason"])}</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def build_html_report(figures, tables):
    style = """
    body { font-family: Arial, sans-serif; color: #111827; margin: 0; background: #f9fafb; }
    main { max-width: 1120px; margin: 0 auto; padding: 28px; }
    section { background: white; border: 1px solid #e5e7eb; border-radius: 8px; padding: 22px; margin: 18px 0; }
    h1 { margin: 0 0 8px; font-size: 28px; }
    h2 { margin: 0 0 12px; font-size: 20px; }
    p { line-height: 1.55; }
    .muted { color: #6b7280; font-size: 13px; }
    .figure { margin-top: 10px; }
    """
    sections = [
        ("Recommended Parameters", figures["06_recommended_parameter_summary.svg"], "These are the selected parameters for the final project and the reason each one is defensible."),
        ("Window Size Sensitivity", figures["01_window_size_tradeoff.svg"], "A 4-hour window keeps operational meaning while still detecting enough pattern anomalies for analysis."),
        ("Matrix Profile Threshold Sensitivity", figures["02_mp_threshold_tradeoff.svg"], "The 95th percentile is a middle choice: selective enough to avoid flooding the report, but not so strict that very few events remain."),
        ("SAX Parameter Sensitivity", figures["03_sax_parameter_grid.svg"], "PAA=4 and alphabet=5 keep the symbolic representation interpretable without collapsing every shape into too few patterns."),
        ("Proxy Quantile Sensitivity", figures["04_proxy_quantile_sensitivity.svg"], "Evaluation changes when the high-demand proxy changes, proving that the proxy is not true anomaly ground truth."),
        ("Lead-Time Lookback Sensitivity", figures["05_lead_time_lookback.svg"], "A 240-minute lookback matches the 4-hour analysis window and captures useful early-warning behavior."),
    ]
    body = "\n".join(
        f"<section><h2>{html.escape(title)}</h2><div class=\"figure\">{svg}</div><p>{html.escape(text)}</p></section>"
        for title, svg, text in sections
    )
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>Parameter Sensitivity Analysis</title>
<style>{style}</style>
</head>
<body>
<main>
<section>
<h1>Parameter Sensitivity Analysis</h1>
<p class="muted">Generated for the Uber ride-booking anomaly detection project.</p>
<p>This report explains why the selected parameters are reasonable instead of arbitrary.</p>
</section>
{body}
</main>
</body>
</html>
"""


def write_markdown(output_dir: Path, tables):
    path = Path("parameter_analysis.md")
    content = """# Parameter Selection Analysis

This document explains why the project uses the current parameters for Uber ride-booking demand anomaly detection.

## Final Recommended Parameters

![Recommended parameter choices](parameter_outputs/images/06_recommended_parameter_summary.svg)

| Parameter | Chosen Value | Reason |
| --- | --- | --- |
| Resampling interval | 15 minutes | Fine enough to capture demand changes, but not too noisy for 150,000 records. |
| Matrix Profile/SAX window | 16 intervals = 4 hours | Captures buildup, peak, and decline around ride demand changes. |
| Matrix Profile anomaly threshold | 95th percentile | Selective but still leaves enough anomalies for analysis. |
| High-demand proxy threshold | 90th percentile | Creates a business-oriented comparison label without pretending it is true ground truth. |
| SAX PAA size | 4 | Converts 4 hours into four 1-hour shape segments. |
| SAX alphabet size | 5 | Keeps symbols interpretable while preserving enough pattern variety. |
| SAX rarity threshold | 5th percentile | Matches the Matrix Profile idea of selecting rare/unusual windows. |
| Lead-time lookback | 240 minutes | Matches the 4-hour anomaly window and measures early-warning usefulness. |

## 1. Window Size Choice

![Window size tradeoff](parameter_outputs/images/01_window_size_tradeoff.svg)

The window size controls the meaning of an anomaly. A very short window mostly detects local spikes. A very long window may smooth away short abnormal behavior. The chosen 16-point window represents 4 hours because each point is a 15-minute interval.

This is a defensible middle ground:

- It is long enough to capture a demand buildup, peak, and decline.
- It is short enough to still identify specific operational periods.
- It has direct business meaning for ride-booking supply planning.

## 2. Matrix Profile Threshold Choice

![Matrix Profile threshold tradeoff](parameter_outputs/images/02_mp_threshold_tradeoff.svg)

The Matrix Profile threshold controls how selective the anomaly detector is.

- Lower thresholds, such as the 90th percentile, create too many anomalies and make analysis noisy.
- Higher thresholds, such as the 99th percentile, create very few anomalies and may miss useful cases.
- The 95th percentile is a practical compromise.

The goal is not to maximize one metric blindly. The goal is to choose a threshold that creates a manageable set of unusual windows for interpretation.

## 3. SAX/PAA Parameter Choice

![SAX parameter sensitivity](parameter_outputs/images/03_sax_parameter_grid.svg)

SAX has two important representation parameters:

- PAA size controls how much each window is compressed.
- Alphabet size controls how many symbolic levels are available.

The chosen values are PAA=4 and alphabet=5.

Why this is reasonable:

- PAA=4 turns the 4-hour window into four 1-hour segments.
- Alphabet=5 gives enough symbols to distinguish low, medium, and high normalized demand shapes.
- Larger values can create too many rare words and reduce interpretability.
- Smaller values can over-compress the data and hide meaningful shape differences.

## 4. High-Demand Proxy Threshold Choice

![Proxy quantile sensitivity](parameter_outputs/images/04_proxy_quantile_sensitivity.svg)

The project uses demand above the 90th percentile as a proxy label, not as true anomaly ground truth.

This visualization shows why that distinction matters. When the proxy threshold changes, the evaluation metrics also change. That means the labels are partly a business assumption, not objective truth.

The 90th percentile is chosen because it marks unusually busy periods while keeping enough positive examples for evaluation.

## 5. Lead-Time Lookback Choice

![Lead-time lookback sensitivity](parameter_outputs/images/05_lead_time_lookback.svg)

Lead time measures whether an anomaly appears before a high-demand proxy event.

The 240-minute lookback is chosen because it matches the 4-hour window size. This makes the analysis internally consistent: the same time horizon is used for detecting patterns and evaluating early-warning usefulness.

## Main Parameter Argument

The parameters are chosen for interpretability and consistency:

> 15-minute intervals create the demand series, 4-hour windows define the temporal pattern, 95th percentile Matrix Profile scores identify rare shape anomalies, 90th percentile demand defines a business proxy, and SAX/PAA provides an interpretable symbolic comparison.

The goal is not to tune parameters only to improve metrics. The goal is to choose values that make sense for the time series problem and can be clearly explained in the final report.
"""
    path.write_text(content, encoding="utf-8")
    return path


def main() -> None:
    args = parse_args()
    viz.ensure_dependencies()
    pd = viz.pd
    np = viz.np

    output_dir = Path(args.output)
    image_dir = output_dir / "images"
    output_dir.mkdir(parents=True, exist_ok=True)
    image_dir.mkdir(parents=True, exist_ok=True)

    demand = viz.load_demand(Path(args.csv), args.freq, args.dayfirst)
    demand_norm = viz.z_normalize_series(demand)
    ts = demand_norm.values.astype(float)
    high_demand = demand > float(demand.quantile(0.90))

    window_sizes = parse_ints(args.window_sizes)
    mp_percentiles = parse_floats(args.mp_percentiles)
    proxy_quantiles = parse_floats(args.proxy_quantiles)
    base_window = 16
    base_mp_percentile = 95.0

    print("Computing Matrix Profile sensitivity by window size...")
    window_rows = []
    profile_cache = {}
    for window_size in window_sizes:
        mp_values = viz.approximate_matrix_profile(ts, window_size, args.reference_stride)
        scores = pd.Series(mp_values, index=demand.index[window_size - 1 :], name=f"mp_w{window_size}")
        profile_cache[window_size] = scores
        threshold = float(np.nanpercentile(scores.values, base_mp_percentile))
        anomaly_times = scores[scores > threshold].index
        metrics = metric_for_times(
            "Matrix Profile",
            scores,
            anomaly_times,
            threshold,
            demand,
            high_demand,
            240,
            f"window={window_size}",
        )
        metrics["window_size"] = window_size
        metrics["window_hours"] = window_size * 15 / 60
        window_rows.append(metrics)

    print("Computing Matrix Profile threshold sensitivity...")
    threshold_rows = []
    base_scores = profile_cache.get(base_window)
    if base_scores is None:
        base_scores = pd.Series(
            viz.approximate_matrix_profile(ts, base_window, args.reference_stride),
            index=demand.index[base_window - 1 :],
            name="mp_base",
        )
    for percentile in mp_percentiles:
        threshold = float(np.nanpercentile(base_scores.values, percentile))
        anomaly_times = base_scores[base_scores > threshold].index
        metrics = metric_for_times(
            "Matrix Profile",
            base_scores,
            anomaly_times,
            threshold,
            demand,
            high_demand,
            240,
            f"percentile={percentile}",
        )
        metrics["percentile"] = percentile
        threshold_rows.append(metrics)

    print("Computing SAX parameter sensitivity...")
    sax_rows = []
    for paa_size in [2, 4, 8]:
        for alphabet_size in [3, 5, 7]:
            sax_rows.append(compute_sax_metrics(ts, demand.index, demand, high_demand, base_window, paa_size, alphabet_size, 5.0))

    print("Computing proxy threshold sensitivity...")
    base_threshold = float(np.nanpercentile(base_scores.values, base_mp_percentile))
    base_anomaly_times = base_scores[base_scores > base_threshold].index
    proxy_rows = []
    for quantile in proxy_quantiles:
        proxy_labels = demand > float(demand.quantile(quantile))
        metrics = metric_for_times(
            "Matrix Profile",
            base_scores,
            base_anomaly_times,
            base_threshold,
            demand,
            proxy_labels,
            240,
            f"proxy={quantile}",
        )
        metrics["proxy_quantile"] = quantile
        metrics["positive_count"] = int(proxy_labels.sum())
        proxy_rows.append(metrics)

    print("Computing lead-time lookback sensitivity...")
    lead_rows = []
    for lookback in [60, 120, 240, 360, 480]:
        leads = viz.compute_lead_times(pd.DatetimeIndex(base_anomaly_times), high_demand[high_demand].index, lookback)
        lead_rows.append(
            {
                "lookback_minutes": lookback,
                "matched_events": len(leads),
                "mean_lead_time": float(np.mean(leads)) if leads else 0.0,
            }
        )

    window_df = pd.DataFrame(window_rows)
    threshold_df = pd.DataFrame(threshold_rows)
    sax_df = pd.DataFrame(sax_rows)
    proxy_df = pd.DataFrame(proxy_rows)
    lead_df = pd.DataFrame(lead_rows)
    window_df.to_csv(output_dir / "window_size_sensitivity.csv", index=False)
    threshold_df.to_csv(output_dir / "mp_threshold_sensitivity.csv", index=False)
    sax_df.to_csv(output_dir / "sax_parameter_sensitivity.csv", index=False)
    proxy_df.to_csv(output_dir / "proxy_quantile_sensitivity.csv", index=False)
    lead_df.to_csv(output_dir / "lead_time_sensitivity.csv", index=False)

    figures = {
        "01_window_size_tradeoff.svg": svg_bar_line(
            "Window Size Sensitivity",
            "Bars show anomaly count; lines show proxy precision/recall for each window size.",
            [f"{row['window_hours']:.0f}h" for row in window_rows],
            [row["total_anomalies"] for row in window_rows],
            [
                ("Precision", [row["precision"] for row in window_rows], viz.COLORS["mp"]),
                ("Recall", [row["recall"] for row in window_rows], viz.COLORS["sax"]),
            ],
            "anomaly count",
            "proxy metric",
        ),
        "02_mp_threshold_tradeoff.svg": svg_bar_line(
            "Matrix Profile Threshold Sensitivity",
            "Higher percentiles are more selective and produce fewer anomalies.",
            [f"{row['percentile']:g}" for row in threshold_rows],
            [row["total_anomalies"] for row in threshold_rows],
            [
                ("Precision", [row["precision"] for row in threshold_rows], viz.COLORS["mp"]),
                ("Recall", [row["recall"] for row in threshold_rows], viz.COLORS["sax"]),
            ],
            "anomaly count",
            "proxy metric",
        ),
        "03_sax_parameter_grid.svg": svg_heat_table(
            "SAX Parameter Sensitivity",
            "Cells show unique SAX words. PAA=4 and alphabet=5 balance detail and interpretability.",
            [f"PAA {paa}" for paa in [2, 4, 8]],
            [f"alpha {alpha}" for alpha in [3, 5, 7]],
            [
                [
                    float(sax_df[(sax_df["paa_size"] == paa) & (sax_df["alphabet_size"] == alpha)]["unique_words"].iloc[0])
                    for alpha in [3, 5, 7]
                ]
                for paa in [2, 4, 8]
            ],
            fmt="{:.0f}",
        ),
        "04_proxy_quantile_sensitivity.svg": svg_bar_line(
            "High-Demand Proxy Quantile Sensitivity",
            "Evaluation changes when the proxy definition changes, so the proxy is not true ground truth.",
            [f"{row['proxy_quantile']:.2f}" for row in proxy_rows],
            [row["positive_count"] for row in proxy_rows],
            [
                ("Precision", [row["precision"] for row in proxy_rows], viz.COLORS["mp"]),
                ("Recall", [row["recall"] for row in proxy_rows], viz.COLORS["sax"]),
            ],
            "proxy positive count",
            "proxy metric",
        ),
        "05_lead_time_lookback.svg": svg_bar_line(
            "Lead-Time Lookback Sensitivity",
            "240 minutes matches the 4-hour anomaly window used by Matrix Profile and SAX.",
            [str(row["lookback_minutes"]) for row in lead_rows],
            [row["matched_events"] for row in lead_rows],
            [("Mean lead time", [row["mean_lead_time"] / 240 for row in lead_rows], viz.COLORS["mp"])],
            "matched events",
            "mean lead time / 240",
        ),
        "06_recommended_parameter_summary.svg": svg_parameter_cards(
            [
                {"parameter": "Resampling", "choice": "15 minutes", "reason": "captures demand movement without extreme noise"},
                {"parameter": "Window", "choice": "16 points = 4h", "reason": "captures buildup, peak, and decline"},
                {"parameter": "MP threshold", "choice": "95th percentile", "reason": "selective but enough cases to analyze"},
                {"parameter": "Demand proxy", "choice": "90th percentile", "reason": "business high-demand comparison label"},
                {"parameter": "SAX PAA", "choice": "4 segments", "reason": "one symbolic segment per hour"},
                {"parameter": "SAX alphabet", "choice": "5 symbols", "reason": "interpretable low-to-high states"},
                {"parameter": "SAX rarity", "choice": "5th percentile", "reason": "rare-word anomaly definition"},
                {"parameter": "Lead lookback", "choice": "240 minutes", "reason": "same horizon as 4-hour window"},
            ]
        ),
    }

    for filename, svg in figures.items():
        (image_dir / filename).write_text(svg, encoding="utf-8")

    report = build_html_report(figures, {})
    (output_dir / "parameter_report.html").write_text(report, encoding="utf-8")
    md_path = write_markdown(output_dir, {})

    print(f"Wrote {output_dir / 'parameter_report.html'}")
    print(f"Wrote {image_dir}")
    print(f"Wrote {md_path}")


if __name__ == "__main__":
    main()
