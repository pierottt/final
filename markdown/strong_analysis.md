# Strong Analysis Plan: Why These Course Concepts

This project should not be presented as "I ran Matrix Profile and SAX." The stronger argument is:

> Ride-booking demand is an unlabeled time series where the important events are not only high values, but unusual temporal shapes. Therefore, I used unsupervised subsequence-based methods from the course: Matrix Profile for shape-based discord discovery, and SAX/PAA for symbolic dimensionality reduction and rare-pattern analysis.

## Why Matrix Profile Fits This Problem

Matrix Profile is a good primary method because the project is about discovering unusual demand patterns without true anomaly labels.

Reasons:

- The data is one long demand time series, so subsequence analysis is more appropriate than independent row classification.
- Demand surges are temporal patterns, not single isolated records. A 4-hour window can capture buildup, peak, and decline.
- Matrix Profile directly measures how unusual each subsequence is compared with its nearest matching subsequence.
- High Matrix Profile values are interpretable: they mean "this 4-hour demand shape has no close match elsewhere."
- It connects to course concepts: similarity measurement, sliding windows, subsequences, motif/discord discovery, z-normalization, and efficient time series mining.

This is stronger than using only a demand threshold because a threshold only asks "is demand high?" Matrix Profile asks "is this demand pattern unusual?"

Supporting visuals:

![Focused Matrix Profile score](analysis_outputs/images/02_matrix_profile_score.svg)

![Why this window is anomalous](analysis_outputs/images/11_why_anomaly_comparison.svg)

![Representative window shapes](analysis_outputs/images/09_representative_windows.svg)

## Why SAX/PAA Was Added

SAX is useful as a second method because it tests the same problem through a different course concept: representation and dimensionality reduction.

Reasons:

- PAA compresses each 4-hour window into a smaller number of average segments.
- SAX converts the compressed shape into symbols, making patterns easier to count and compare.
- Rare SAX words represent unusual coarse-grained shapes.
- SAX is more interpretable than many black-box models because each anomaly can be described as a rare symbolic pattern.
- Comparing SAX with Matrix Profile helps show whether different course concepts detect the same events or different types of abnormal behavior.

In the current notebook, Matrix Profile and SAX have very low overlap, with only 105 shared anomalies and a Jaccard similarity of 0.030. This is important: it suggests that the methods are not redundant. Matrix Profile is more sensitive to exact subsequence dissimilarity, while SAX is more sensitive to rare simplified shape categories.

Supporting visuals:

![SAX word frequency distribution](analysis_outputs/images/03_sax_word_frequency.svg)

![Method overlap](analysis_outputs/images/07_method_overlap.svg)

## Why Not Only Use a Threshold

A simple high-demand threshold is useful as a business proxy, but it is not enough for time series mining.

Limitations of only using a threshold:

- It ignores temporal shape.
- It treats recurring rush-hour demand as anomalous even if it is normal.
- It cannot detect unusual buildup, sudden drops, or abnormal patterns below the threshold.
- It gives no information about whether a pattern is rare relative to the rest of the series.

In this project, demand above the 90th percentile is used only as a proxy label for evaluation. It is not true ground truth. This explains why anomaly precision and recall are low: the models are detecting unusual patterns, while the proxy label is detecting high volume.

Supporting visuals:

![Focused demand anomalies](analysis_outputs/images/01_focused_demand_anomalies.svg)

![Seasonality heatmap](analysis_outputs/images/08_seasonality_heatmap.svg)

## Why Not DTW First

DTW is useful when similar patterns may happen at different speeds or be misaligned in time. However, it is not the best first choice here.

Reasons:

- The demand series has already been resampled into uniform 15-minute intervals.
- The project compares fixed 4-hour windows, so the timing within each window has a clear operational meaning.
- DTW is more computationally expensive for large sliding-window comparisons.
- Matrix Profile with z-normalized Euclidean distance is easier to interpret and sufficient for a first unsupervised discord analysis.

DTW could be added later as an extension if the project wants to test whether time-warped demand shapes reveal different anomalies.

Supporting visual:

![Representative fixed-window shapes](analysis_outputs/images/09_representative_windows.svg)

## Why Not Classification or Deep Learning

Classification and deep learning are not the best primary methods because the dataset does not contain reliable anomaly labels.

Reasons:

- Supervised classification needs labeled normal/anomaly examples.
- The current "ground truth" is only a threshold proxy, not a true label.
- Deep learning models such as LSTM or Transformer models need more careful validation and can be harder to explain.
- The final project grading emphasizes understanding and methodological reasoning, not just complexity.

For this project, simpler unsupervised methods with strong interpretation are more defensible.

Supporting visuals:

![Proxy metric comparison](analysis_outputs/images/04_proxy_metrics.svg)

![Matrix Profile confusion matrix](analysis_outputs/images/05_confusion_matrix_mp.svg)

## How To Interpret The Current Results

Current results from the notebook:

| Result | Matrix Profile | SAX |
| --- | ---: | ---: |
| Total anomalies | 1,752 | 1,799 |
| Correctly flagged high-demand proxy events | 94 | 79 |
| Recall against high-demand proxy | 4.23% | 3.55% |
| Precision against high-demand proxy | 5.37% | 4.39% |

The low precision and recall should be discussed carefully. They do not automatically mean the methods are bad. They show that the high-demand proxy and the anomaly definitions are measuring different things.

A high-demand point can be normal if it happens during regular peak hours. A Matrix Profile or SAX anomaly can be important even when demand is not above the 90th percentile, because it may represent an unusual shape, sudden change, or rare temporal pattern.

The average Matrix Profile lead time is 111.36 minutes. This is one of the strongest operational findings because it suggests that some pattern anomalies appear before high-demand threshold events.

Supporting visual:

![Lead-time histogram](analysis_outputs/images/10_lead_time_histogram.svg)

## Visual Evidence To Add

Use the generated figures to support these claims:

- Demand overview: shows where anomaly detections occur relative to high-demand periods.
- Matrix Profile score plot: shows why high-score windows are treated as discords.
- Anomaly explanation plot: compares one anomaly against the closest non-anomalous window and a typical median shape.
- Lead-time histogram: supports the early-warning argument.
- Confusion matrix: proves that accuracy alone is misleading because normal periods dominate the dataset.
- Matrix Profile vs SAX comparison: shows that the two methods detect different anomaly types.
- Hour/day heatmap: shows that high demand has regular seasonality, so threshold-only detection is weak.
- Representative window plot: compares the shapes of Matrix Profile-only, SAX-only, overlap, and normal windows.

## Visualization Script

Run this command after `ncr_ride_bookings.csv` is in the project folder:

```bash
python visualize_course_analysis.py --csv ncr_ride_bookings.csv
```

The script creates:

- `analysis_outputs/analysis_report.html`
- `analysis_outputs/images/*.svg`
- `analysis_outputs/metrics_summary.csv`
- `analysis_outputs/anomaly_details.csv`

If STUMPY is installed, the script computes the exact Matrix Profile. If STUMPY is not installed, it uses an approximate sampled nearest-neighbor profile so the visual report can still be created. For the final report, use the exact notebook/STUMPY numbers when possible.

The report now uses a focused 7-day window for messy time-series charts. To change the time range:

```bash
python visualize_course_analysis.py --csv ncr_ride_bookings.csv --focus-days 3
python visualize_course_analysis.py --csv ncr_ride_bookings.csv --focus-start 2024-06-17 --focus-end 2024-06-24
```

## Recommended Final Report Argument

The final report should argue that this is not only a demand spike detection problem. It is a time series pattern analysis problem. Matrix Profile is used because it detects unusual subsequences based on similarity, while SAX is used because it gives a symbolic low-dimensional view of demand shapes. The threshold baseline is kept only as an operational proxy for high demand.

The main insight is that shape anomalies and high-demand events are not the same thing. This explains the low proxy precision/recall and gives the project a stronger analysis: the course concepts reveal patterns that a simple threshold cannot.
