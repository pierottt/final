# PRD: Course Concept Comparison for Uber Ride-Booking Demand Time Series

## 1. Project Overview

This is the recommended PRD for final submission. The existing `prd_uber_anomaly_detection.md` should remain unchanged as a backup anomaly-detection PRD. This document keeps the same Uber-style ride-booking demand application, but reframes the project around course-concept comparison.

The project uses the Uber ride-booking dataset to build a univariate demand time series and compare how several time series mining concepts behave on the same data:

- Matrix Profile for subsequence discord discovery.
- SAX/PAA for symbolic dimensionality reduction and rare-pattern detection.
- A threshold baseline for business-oriented high-demand comparison.
- Z-normalization and fixed windowing for fair temporal-shape comparison.
- Parameter selection experiments for window size, anomaly thresholds, SAX settings, and proxy labels.

The practical task is anomaly detection. The academic focus is explaining why different course concepts identify different kinds of unusual behavior.

## 2. Revised Problem Framing

### Application Context: Uber Demand

Ride-booking platforms care about unusual demand behavior because it can affect driver allocation, wait times, surge pricing, and customer experience. A simple demand threshold can identify busy intervals, but it cannot explain whether a 4-hour demand pattern is rare, whether the pattern shape is unusual, or whether an event is only a normal rush-hour period.

### Main Academic Focus: Course Concept Comparison

The grading-critical research question is:

> How do different time series mining concepts behave on the same Uber demand data, and what are their strengths and weaknesses?

This reframing makes anomaly detection the application, not the only intellectual contribution. The report should show that Matrix Profile, SAX/PAA, thresholding, normalization, windowing, and parameter choices answer related but different questions.

### Core Analytical Questions

- What does Matrix Profile measure that a threshold cannot measure?
- What information is kept or lost when SAX/PAA compresses a 4-hour window into a symbolic word?
- Why is z-normalization required before comparing subsequence shapes?
- How does the 4-hour window determine the meaning of an anomaly?
- Why do Matrix Profile and SAX have low overlap, and why is that useful evidence rather than a failure?
- Why should the high-demand threshold be treated as a proxy label instead of ground truth?

## 3. Dataset and Time Series Construction

### Dataset Source

The project uses the Uber ride analytics dataset linked in `README.md`:

`https://www.kaggle.com/datasets/yashdevladdha/uber-ride-analytics-dashboard?resource=download`

The local working file is:

`ncr_ride_bookings.csv`

### Time Series Construction

The raw booking records are transformed into a demand time series:

1. Load `ncr_ride_bookings.csv`.
2. Combine the `Date` and `Time` fields into one timestamp.
3. Drop rows with invalid timestamps.
4. Sort records chronologically.
5. Resample bookings into 15-minute intervals.
6. Count bookings per interval to create demand.
7. Z-normalize the demand series for shape-based methods.

### Current Dataset Statistics

| Item | Value |
| --- | ---: |
| Valid booking rows | 150,000 |
| Demand series length | 35,038 intervals |
| Sampling interval | 15 minutes |
| Matrix Profile/SAX window | 16 intervals |
| Window duration | 4 hours |

## 4. Course Concepts Under Evaluation

### Matrix Profile

Matrix Profile is the primary shape-based anomaly method. It compares every 4-hour demand subsequence with its nearest matching subsequence in the full series. A high Matrix Profile value means the window has no close match elsewhere, so it is a candidate discord.

Why it matters for the course:

- Uses sliding windows and subsequence similarity.
- Connects to nearest-neighbor search, motifs, and discords.
- Works without labeled anomalies.
- Provides interpretable anomaly scores.

Main strength:

- It detects unusual temporal shapes, not only high demand values.

Main weakness:

- Results depend on window size, normalization, and threshold choice. It can also be sensitive to exact shape differences.

Supporting visuals:

![Matrix Profile score](../analysis_outputs/images/02_matrix_profile_score.svg)

![Why this window is anomalous](../analysis_outputs/images/11_why_anomaly_comparison.svg)

### SAX/PAA

SAX/PAA is the symbolic dimensionality-reduction comparison method. PAA compresses each 4-hour window into a small number of average segments, then SAX converts those segment values into symbols. Rare SAX words are treated as unusual symbolic patterns.

Why it matters for the course:

- Demonstrates dimensionality reduction.
- Converts continuous time series shapes into symbolic representations.
- Supports pattern counting and rare-pattern analysis.
- Provides a complementary comparison to Matrix Profile.

Main strength:

- It is interpretable because each anomaly is tied to a rare symbolic word.

Main weakness:

- Compression loses detail. Results are sensitive to PAA size, alphabet size, and rarity threshold.

Supporting visuals:

![SAX word frequency](../analysis_outputs/images/03_sax_word_frequency.svg)

![Method overlap](../analysis_outputs/images/07_method_overlap.svg)

### Threshold Baseline

The threshold baseline marks demand above the 90th percentile as high-demand proxy events. It is not a true anomaly detector for temporal shape. It is included because it represents the simplest business interpretation: "Is demand unusually high?"

Why it matters for the course:

- Gives a clear baseline for comparison.
- Shows why value-based detection differs from pattern-based detection.
- Provides a proxy label for quantitative evaluation when true labels are unavailable.

Main strength:

- It is simple, transparent, and business-readable.

Main weakness:

- It ignores temporal shape and seasonality. Regular rush-hour demand can exceed the threshold while still being normal.

Supporting visuals:

![Seasonality heatmap](../analysis_outputs/images/08_seasonality_heatmap.svg)

![Anomaly comparison](../analysis_outputs/images/11_why_anomaly_comparison.svg)

### Z-Normalization and Windowing

Z-normalization and fixed windowing are not side details. They define whether the comparison is fair.

Z-normalization is needed because Matrix Profile and SAX should compare shape, not only absolute demand scale. Fixed 4-hour windows are needed because ride demand changes are temporal patterns with buildup, peak, and decline.

Why it matters for the course:

- Links preprocessing to distance-based time series analysis.
- Makes subsequence comparisons more meaningful.
- Forces the report to justify what one "pattern" means.

Main strength:

- It creates a consistent comparison unit across methods.

Main weakness:

- Normalization can reduce the importance of absolute volume, and a fixed window can miss anomalies at other time scales.

Supporting visual:

![Representative windows](../analysis_outputs/images/09_representative_windows.svg)

### Parameter Choices

The project should explicitly defend its parameters:

| Parameter | Chosen Value | Conceptual Reason |
| --- | --- | --- |
| Resampling interval | 15 minutes | Captures demand changes without creating excessive noise. |
| Pattern window | 16 intervals = 4 hours | Captures buildup, peak, and decline. |
| Matrix Profile threshold | 95th percentile | Selective enough for discord analysis while leaving enough examples. |
| High-demand proxy | 90th percentile | Creates a business-readable comparison label without claiming true ground truth. |
| SAX PAA size | 4 | Compresses each 4-hour window into four 1-hour segments. |
| SAX alphabet size | 5 | Preserves low/medium/high symbolic variation while staying interpretable. |
| SAX rarity cutoff | 5th percentile of word frequency | Selects rare symbolic windows in a way comparable to anomaly thresholding. |
| Lead-time lookback | 240 minutes | Matches the 4-hour pattern horizon. |

Supporting visual:

![Recommended parameter summary](../parameter_outputs/images/06_recommended_parameter_summary.svg)

## 5. Concept Comparison Table

| Concept | Course Topic | What It Measures | Why It Was Chosen | Strength | Weakness | Supporting Visualization | Role in Final Project |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Matrix Profile | Subsequence similarity, motif/discord discovery | Distance from each 4-hour window to its nearest neighbor | Best fit for unlabeled shape anomaly detection | Finds rare temporal shapes | Sensitive to window and threshold choices | `analysis_outputs/images/02_matrix_profile_score.svg` | Primary anomaly method |
| SAX/PAA | Dimensionality reduction, symbolic time series | Frequency of compressed symbolic words | Tests a different representation of the same windows | Interpretable rare-pattern view | Loses fine-grained shape detail | `analysis_outputs/images/03_sax_word_frequency.svg` | Complementary anomaly method |
| Threshold baseline | Baseline evaluation, proxy labels | Whether demand exceeds the 90th percentile | Represents simple business high-demand detection | Easy to explain | Ignores temporal shape and seasonality | `analysis_outputs/images/08_seasonality_heatmap.svg` | Proxy comparison label |
| Z-normalization | Preprocessing for shape comparison | Relative shape after removing level and scale effects | Needed for fair subsequence similarity | Makes windows comparable | Can hide absolute-volume differences | `analysis_outputs/images/09_representative_windows.svg` | Supports Matrix Profile and SAX |
| Windowing | Sliding subsequence analysis | 4-hour temporal behavior | Converts point data into temporal patterns | Captures buildup and decline | One window length cannot capture every scale | `parameter_outputs/images/01_window_size_tradeoff.svg` | Defines the unit of analysis |
| Parameter sensitivity | Experimental design | How choices change anomaly behavior | Shows methodological reasoning | Makes choices defensible | More settings could still be tested | `parameter_outputs/images/06_recommended_parameter_summary.svg` | Supports report discussion |

![Course concept comparison matrix](../analysis_outputs/images/concept_comparison_matrix.svg)

## 6. Why Each Concept Was Chosen Over Alternatives

### Why Matrix Profile Instead of Only Thresholding

Thresholding asks whether demand is high. Matrix Profile asks whether a 4-hour shape is unusual compared with the rest of the time series. That makes Matrix Profile more aligned with time series mining concepts because the object of analysis is a subsequence, not an isolated point.

### Why SAX/PAA Was Added

SAX/PAA was added because the project should not rely on only one anomaly definition. Matrix Profile detects windows with weak nearest-neighbor matches. SAX detects rare compressed symbolic patterns. Low overlap between the two methods is useful because it shows that different representations expose different behavior.

### Why the Threshold Baseline Still Matters

The threshold baseline is useful because it is the simplest operational definition of high demand. It gives a comparison point for precision, recall, F1-score, and lead time. However, it should always be described as a proxy label, not true ground truth.

### Why Not Start With Deep Learning or Supervised Classification

The dataset does not contain verified anomaly labels. A supervised model would require true normal/anomaly examples, and deep learning would add complexity without solving the label problem. The course-concept methods are more defensible because they are interpretable, unsupervised, and directly connected to time series mining.

### Why Not Use DTW as the Main Method

Dynamic Time Warping could be a future extension, but the current project compares fixed 4-hour windows at uniform 15-minute intervals. Matrix Profile with z-normalized Euclidean distance is easier to explain, faster for subsequence discord discovery, and sufficient for the first comparison.

## 7. Strengths and Weaknesses

| Method or Concept | Strength | Weakness | Interpretation Guidance |
| --- | --- | --- | --- |
| Matrix Profile | Strong for unlabeled discord discovery | Threshold and window choices affect results | Treat high scores as unusual shapes, not automatically business-critical events. |
| SAX/PAA | Interpretable symbolic compression | Detail is lost during PAA/SAX conversion | Use it to explain rare pattern categories, not exact shape distance. |
| Threshold baseline | Transparent and business-friendly | Confuses normal peak demand with anomaly | Use it as a proxy comparison, not as ground truth. |
| Z-normalization | Enables fair shape comparison | Removes absolute level information | Explain that shape anomalies and high-volume events are different. |
| Fixed 4-hour window | Operationally meaningful horizon | Misses patterns at shorter or longer scales | Justify window choice and show sensitivity analysis. |

## 8. Parameter Selection Analysis

Parameter selection is part of the final argument. The goal is not to tune until one metric looks best. The goal is to choose values that make conceptual and operational sense.

### Window Size

The 4-hour window is the main pattern unit. It is long enough to capture a demand buildup, peak, and decline, but short enough to correspond to a recognizable operational period.

![Window size tradeoff](../parameter_outputs/images/01_window_size_tradeoff.svg)

### Matrix Profile Threshold

The 95th percentile threshold selects the highest Matrix Profile scores as discord candidates. A lower threshold creates too many examples to interpret clearly. A higher threshold may miss useful but less extreme cases.

![Matrix Profile threshold tradeoff](../parameter_outputs/images/02_mp_threshold_tradeoff.svg)

### SAX/PAA Settings

PAA=4 turns a 4-hour window into four 1-hour segments. Alphabet size 5 keeps the symbolic words readable while preserving more variation than a very small alphabet.

![SAX parameter grid](../parameter_outputs/images/03_sax_parameter_grid.svg)

### Recommended Parameter Summary

![Recommended parameter choices](../parameter_outputs/images/06_recommended_parameter_summary.svg)

## 9. Evaluation and Interpretation

Because the dataset has no verified anomaly labels, evaluation uses demand above the 90th percentile as a high-demand proxy label. This is useful for comparison, but it is not true ground truth.

Current exact notebook results documented in the project:

| Metric | Matrix Profile | SAX |
| --- | ---: | ---: |
| Total anomalies | 1,752 | 1,799 |
| Correctly flagged high-demand proxy events | 94 | 79 |
| Recall against high-demand proxy | 4.23% | 3.55% |
| Precision against high-demand proxy | 5.37% | 4.39% |

Additional findings:

- High-demand proxy events: 2,224.
- Matrix Profile average lead time before high-demand proxy events: 111.36 minutes.
- Matrix Profile and SAX overlap: 105 anomalies.
- Jaccard similarity: 0.030.

Interpretation:

The low precision and recall should not be presented as simple model failure. They show that high-demand proxy labels and shape-anomaly methods are measuring different concepts. A regular peak-demand period can exceed the 90th percentile but still be normal. A Matrix Profile or SAX anomaly can be meaningful even if demand is below the high-demand threshold.

The report should state whether results come from the exact STUMPY notebook or from the visualization script fallback. The generated `analysis_outputs/metrics_summary.csv` can differ slightly when the fallback approximate Matrix Profile is used, but the conceptual interpretation is unchanged.

Supporting visuals:

![Method overlap](../analysis_outputs/images/07_method_overlap.svg)

![Seasonality heatmap](../analysis_outputs/images/08_seasonality_heatmap.svg)

![Representative windows](../analysis_outputs/images/09_representative_windows.svg)

![Why anomaly comparison](../analysis_outputs/images/11_why_anomaly_comparison.svg)

## 10. Matrix Profile vs SAX/PAA Result Comparison

Matrix Profile and SAX/PAA were run on the same 15-minute Uber demand series using the same 4-hour window length, but they define "unusual" in different ways. Matrix Profile looks for windows whose full normalized shape has no close nearest neighbor. SAX/PAA compresses each window into a short symbolic word and then looks for words that appear rarely.

| Comparison Point | Matrix Profile Result | SAX/PAA Result | Explanation |
| --- | ---: | ---: | --- |
| Total detected anomalies | 1,752 | 1,799 | Both methods flag about 5% of the timeline, so the comparison is balanced in scale. |
| High-demand proxy events caught | 94 | 79 | Matrix Profile catches slightly more 90th-percentile demand events under the proxy evaluation. |
| Precision vs high-demand proxy | 5.37% | 4.39% | Matrix Profile has a small advantage, but both values are low because the proxy measures high volume, not unusual shape. |
| Recall vs high-demand proxy | 4.23% | 3.55% | Most high-demand periods are not detected by either method because many busy periods are regular seasonal patterns. |
| Shared anomalies | 105 | 105 | Only 105 windows are detected by both methods. |
| Jaccard similarity | 0.030 | 0.030 | The methods have very low overlap, meaning they are complementary rather than redundant. |

### Result Interpretation

Matrix Profile performs slightly better than SAX/PAA against the high-demand proxy. It finds more high-demand proxy events and has higher precision and recall. This makes sense because Matrix Profile keeps the full 4-hour normalized shape, so it can detect unusual buildup, peak, drop, and recovery patterns with more detail than SAX/PAA.

SAX/PAA detects a similar number of anomalies, but fewer of them align with the high-demand proxy. That does not mean SAX/PAA failed. It means SAX/PAA is answering a different question: "Is this compressed symbolic shape rare?" A rare symbolic shape may occur during medium demand, and a high-demand interval may still have a common symbolic pattern.

The low overlap is one of the strongest comparison results. If both methods were detecting the same windows, SAX/PAA would add little value. Instead, the 0.030 Jaccard similarity shows that Matrix Profile and SAX/PAA expose different parts of the time series:

- Matrix Profile-only anomalies are windows that are far from their nearest neighbor in detailed shape space.
- SAX-only anomalies are windows whose coarse symbolic pattern is rare after dimensionality reduction.
- Overlap anomalies are the strongest candidates for qualitative discussion because they are unusual under both detailed shape distance and symbolic rarity.

### Explanation for the Final Report

The final report should describe the two concepts as complementary definitions of anomaly:

> Matrix Profile detects unusual 4-hour demand shapes using subsequence similarity. SAX/PAA detects rare symbolic demand patterns after dimensionality reduction. Their low overlap shows that changing the time series representation changes what the model considers anomalous.

This comparison also explains why both methods score poorly against the high-demand proxy. The proxy label asks whether demand is high. Matrix Profile and SAX/PAA ask whether a temporal pattern is unusual. Those are related but not identical concepts.

Supporting visuals:

![Proxy metric comparison](../analysis_outputs/images/04_proxy_metrics.svg)

![Method overlap](../analysis_outputs/images/07_method_overlap.svg)

![Representative windows](../analysis_outputs/images/09_representative_windows.svg)

## 11. Visual Evidence Map

Use the figures as evidence for specific concept arguments instead of treating them as decoration.

| Figure | Supports This Argument |
| --- | --- |
| `analysis_outputs/images/02_matrix_profile_score.svg` | Matrix Profile anomalies are high-score subsequence discords. |
| `analysis_outputs/images/03_sax_word_frequency.svg` | SAX/PAA identifies rare symbolic words after dimensionality reduction. |
| `analysis_outputs/images/04_proxy_metrics.svg` | Matrix Profile performs slightly better than SAX/PAA under the high-demand proxy, but both metrics are limited by proxy-label mismatch. |
| `analysis_outputs/images/07_method_overlap.svg` | Matrix Profile and SAX are complementary because their anomaly sets barely overlap. |
| `analysis_outputs/images/08_seasonality_heatmap.svg` | High demand can be regular and seasonal, so threshold-only detection is limited. |
| `analysis_outputs/images/09_representative_windows.svg` | Different methods select different 4-hour shapes. |
| `analysis_outputs/images/11_why_anomaly_comparison.svg` | A concrete Matrix Profile anomaly can be explained by shape difference from normal windows. |
| `parameter_outputs/images/01_window_size_tradeoff.svg` | Window size changes the meaning and stability of anomalies. |
| `parameter_outputs/images/02_mp_threshold_tradeoff.svg` | Matrix Profile threshold controls selectivity. |
| `parameter_outputs/images/03_sax_parameter_grid.svg` | SAX/PAA results depend on representation settings. |
| `parameter_outputs/images/06_recommended_parameter_summary.svg` | Final parameters are chosen for interpretability and consistency. |
| `analysis_outputs/images/concept_comparison_matrix.svg` | Summarizes how course concepts differ across interpretability, shape awareness, label requirements, sensitivity, and course role. |

Recommended visual order for a report or presentation:

1. `08_seasonality_heatmap.svg` to show why high demand is not automatically anomalous.
2. `02_matrix_profile_score.svg` to introduce Matrix Profile discord discovery.
3. `11_why_anomaly_comparison.svg` to explain one concrete anomaly.
4. `03_sax_word_frequency.svg` to introduce SAX/PAA symbolic anomaly logic.
5. `07_method_overlap.svg` to show complementary behavior.
6. `09_representative_windows.svg` to compare actual 4-hour shapes.
7. `concept_comparison_matrix.svg` to summarize concept tradeoffs.
8. Parameter figures to justify experimental choices.

## 12. Final Report and Presentation Guidance

The final report should be organized around comparison, not only implementation.

Recommended report structure:

1. Define the Uber demand anomaly-detection context.
2. State that the academic goal is comparing course concepts on the same time series.
3. Explain dataset construction and why 15-minute intervals are used.
4. Explain the 4-hour window as the unit of temporal pattern analysis.
5. Present Matrix Profile as subsequence discord discovery.
6. Present SAX/PAA as symbolic dimensionality reduction and rare-pattern mining.
7. Present thresholding as a business proxy baseline.
8. Compare method outputs quantitatively and visually.
9. Discuss parameter sensitivity and limitations.
10. Conclude with the difference between high demand and unusual temporal shape.

Recommended slide emphasis:

- Start with seasonality and threshold limitations.
- Explain Matrix Profile with one concrete anomaly.
- Explain SAX/PAA with word frequencies.
- Use method overlap to show the methods are complementary.
- Use the concept matrix to make grading alignment explicit.

## 13. Grading Alignment

| Final Project Requirement | How This PRD Addresses It |
| --- | --- |
| Problem definition | Defines Uber demand anomaly detection and reframes it as course-concept comparison. |
| Dataset selection | Uses a public Uber ride-booking dataset transformed into a 15-minute demand series. |
| Technical components | Applies Matrix Profile, SAX/PAA, z-normalization, sliding windows, and threshold baseline evaluation. |
| Methodology | Documents preprocessing, subsequence construction, Matrix Profile, SAX/PAA, proxy labels, and lead-time analysis. |
| Experimental design | Includes parameter choices, sensitivity figures, proxy metrics, overlap analysis, and qualitative visual analysis. |
| Analysis and discussion | Explains strengths, weaknesses, label limitations, seasonality, and why methods disagree. |
| Limitations | States that the high-demand threshold is not true ground truth and that parameters affect results. |
| Presentation alignment | Provides a visual evidence map and recommended slide order. |

## 14. Risks and Limitations

### No True Anomaly Labels

The biggest limitation is that the dataset does not contain verified anomaly labels. The 90th percentile demand threshold is only a proxy. The report should avoid claiming that every high-demand interval is a true anomaly.

### Proxy Metrics Can Be Misleading

Precision and recall are calculated against high demand, while Matrix Profile and SAX detect unusual shapes. Low proxy precision and recall are expected when the target definitions differ.

### Seasonality

Recurring busy periods can look like high demand but may be normal. The seasonality heatmap should be used to support this point.

### Parameter Sensitivity

Results can change with interval length, window size, Matrix Profile threshold, SAX PAA size, alphabet size, and the demand proxy quantile. The parameter figures are included to show this sensitivity and defend the chosen settings.

### Method Scope

Matrix Profile and SAX focus on univariate demand. They do not directly model location, cancellations, fare amount, driver availability, or external causes such as weather or events.

## 15. Final Thesis

The final project should defend this thesis:

> In Uber ride-booking demand data, high demand and pattern anomaly are not the same concept. A threshold baseline identifies high-volume intervals, but Matrix Profile and SAX/PAA reveal unusual 4-hour temporal shapes. Comparing these methods shows how different time series mining concepts behave on the same real-world dataset, including their strengths, weaknesses, and parameter sensitivities.
