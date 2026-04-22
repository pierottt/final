# Parameter Selection Analysis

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
