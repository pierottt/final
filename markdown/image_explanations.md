# Image Explanation Guide

This file explains each image in `analysis_outputs/images/` and how it supports the project analysis.

## 1. Focused Demand With Pattern Anomalies

![Focused demand anomalies](analysis_outputs/images/01_focused_demand_anomalies.svg)

**File:** `analysis_outputs/images/01_focused_demand_anomalies.svg`

This image shows the ride-booking demand time series over a focused 7-day window instead of the full dataset. The full dataset is too dense to interpret clearly, so this narrowed view helps show where the anomaly methods are firing.

What it shows:

- The gray line is demand, measured as bookings per 15-minute interval.
- The dashed horizontal line is the high-demand threshold.
- Matrix Profile anomalies and SAX anomalies are plotted as colored points.
- High-demand threshold events are also marked.

Why it matters:

This figure supports the argument that the project is not only detecting high demand. Some anomaly points happen near high-demand periods, but others happen because the temporal pattern is unusual. This helps explain why a simple threshold is not enough for time series mining.

Use this image when explaining:

- Why threshold-only detection is limited.
- Why the project uses temporal-pattern methods.
- Why a focused window is easier to interpret than the full time range.

## 2. Focused Matrix Profile Score

![Focused Matrix Profile score](analysis_outputs/images/02_matrix_profile_score.svg)

**File:** `analysis_outputs/images/02_matrix_profile_score.svg`

This image shows the Matrix Profile score over the same focused time period.

What it shows:

- Each score represents how different a 4-hour demand window is from its nearest matching window in the time series.
- Higher scores mean the window is more unusual.
- The dashed threshold line marks the anomaly cutoff.
- Points above the threshold are Matrix Profile discords/anomalies.

Why it matters:

This is the main evidence for using Matrix Profile. It connects directly to course concepts such as subsequence similarity, nearest-neighbor comparison, motif/discord discovery, and z-normalized time series analysis.

Use this image when explaining:

- Why Matrix Profile fits an unlabeled anomaly detection task.
- Why the method detects unusual shapes instead of only high values.
- Why high Matrix Profile scores are interpretable.

## 3. SAX Word Frequency Distribution

![SAX word frequency distribution](analysis_outputs/images/03_sax_word_frequency.svg)

**File:** `analysis_outputs/images/03_sax_word_frequency.svg`

This image explains the SAX/PAA anomaly logic.

What it shows:

- Each 4-hour window is compressed using PAA.
- The compressed shape is converted into a SAX word.
- The chart shows how often SAX words appear.
- Low-frequency words are considered rare patterns.
- The rare-word threshold marks the cutoff for SAX anomalies.

Why it matters:

This figure supports the use of SAX as a course concept. SAX is not just another detector; it is a symbolic dimensionality-reduction method. It turns continuous demand shapes into discrete patterns that can be counted and compared.

Use this image when explaining:

- Why SAX/PAA was added.
- How dimensionality reduction helps simplify time series patterns.
- Why rare symbolic words can represent unusual demand behavior.

## 4. Proxy Metric Comparison

![Proxy metric comparison](analysis_outputs/images/04_proxy_metrics.svg)

**File:** `analysis_outputs/images/04_proxy_metrics.svg`

This image compares Matrix Profile and SAX using the high-demand threshold as a proxy label.

What it shows:

- Precision, recall, and F1-score for both methods.
- Both methods have low precision and recall against the high-demand proxy.
- Matrix Profile performs slightly better than SAX under this proxy.

Why it matters:

This figure should not be interpreted as a simple failure. It shows that the proxy label and the anomaly methods are measuring different things. The proxy label means “high demand,” while Matrix Profile and SAX mean “unusual temporal shape.”

Use this image when explaining:

- Why the evaluation is only a proxy.
- Why accuracy is not enough.
- Why low precision/recall must be interpreted carefully.

## 5. Matrix Profile Confusion Matrix

![Matrix Profile confusion matrix](analysis_outputs/images/05_confusion_matrix_mp.svg)

**File:** `analysis_outputs/images/05_confusion_matrix_mp.svg`

This image shows Matrix Profile predictions against the high-demand proxy labels.

What it shows:

- True negatives dominate because most time intervals are normal.
- False negatives are high because many high-demand points are regular recurring demand, not necessarily unusual shapes.
- True positives are limited because only some high-demand events also look like pattern anomalies.

Why it matters:

This supports the argument that overall accuracy can be misleading in imbalanced anomaly detection. Most intervals are normal, so a model can have high accuracy even when anomaly recall is low.

Use this image when explaining:

- Why class imbalance matters.
- Why precision, recall, F1-score, and qualitative analysis are more useful than accuracy alone.
- Why high demand is not the same as pattern anomaly.

## 6. SAX Confusion Matrix

![SAX confusion matrix](analysis_outputs/images/06_confusion_matrix_sax.svg)

**File:** `analysis_outputs/images/06_confusion_matrix_sax.svg`

This image shows SAX predictions against the same high-demand proxy labels.

What it shows:

- SAX also has many true negatives and many false negatives.
- SAX catches fewer high-demand proxy events than Matrix Profile in the current experiment.
- Its behavior is similar in scale but not identical to Matrix Profile.

Why it matters:

This figure helps compare the two course concepts under the same proxy evaluation. It shows that SAX is not simply duplicating Matrix Profile; it has its own detection behavior.

Use this image when explaining:

- How SAX compares with Matrix Profile.
- Why the two methods should be interpreted as complementary.
- Why proxy labels do not fully capture pattern anomalies.

## 7. Method Overlap

![Method overlap](analysis_outputs/images/07_method_overlap.svg)

**File:** `analysis_outputs/images/07_method_overlap.svg`

This image compares the anomaly sets produced by Matrix Profile and SAX.

What it shows:

- Matrix Profile-only anomalies.
- SAX-only anomalies.
- Anomalies detected by both methods.
- Jaccard similarity between the two anomaly sets.

Why it matters:

Low overlap is important evidence. It means the two methods are detecting different definitions of unusual behavior. Matrix Profile detects subsequences that are far from their nearest neighbor, while SAX detects rare symbolic patterns after dimensionality reduction.

Use this image when explaining:

- Why using both Matrix Profile and SAX is meaningful.
- Why the methods are complementary rather than redundant.
- Why different course concepts reveal different parts of the data.

## 8. Seasonality Heatmap

![Seasonality heatmap](analysis_outputs/images/08_seasonality_heatmap.svg)

**File:** `analysis_outputs/images/08_seasonality_heatmap.svg`

This image shows average demand by day of week and hour of day.

What it shows:

- Demand has recurring time structure.
- Some hours and days naturally have higher demand.
- Red dots mark hour/day cells where anomaly detections are common.

Why it matters:

This supports one of the strongest arguments against threshold-only detection. If high demand happens regularly at certain times, then high demand is not automatically anomalous. A time series method should consider whether the shape is unusual relative to normal recurring patterns.

Use this image when explaining:

- Why high demand can be normal.
- Why seasonality matters.
- Why temporal context is needed.

## 9. Representative 4-Hour Window Shapes

![Representative window shapes](analysis_outputs/images/09_representative_windows.svg)

**File:** `analysis_outputs/images/09_representative_windows.svg`

This image compares example 4-hour window shapes.

What it shows:

- A Matrix Profile-only anomaly shape.
- A SAX-only anomaly shape.
- An overlapping anomaly shape.
- A typical normal shape.

Why it matters:

This is useful for qualitative analysis. It lets you discuss the actual shape of the time series windows instead of only reporting counts and metrics.

Use this image when explaining:

- What the models are detecting visually.
- How different anomaly methods can select different shapes.
- Why fixed 4-hour windows are meaningful for ride-booking demand.

## 10. Lead-Time Histogram

![Lead-time histogram](analysis_outputs/images/10_lead_time_histogram.svg)

**File:** `analysis_outputs/images/10_lead_time_histogram.svg`

This image shows how many minutes before a high-demand proxy event a Matrix Profile anomaly appeared.

What it shows:

- Distribution of lead times.
- Whether anomalies tend to appear shortly before high-demand periods.
- Evidence for early-warning potential.

Why it matters:

Lead time is more operationally meaningful than accuracy alone. If an anomaly is detected before a demand surge, it could help with driver allocation or demand management.

Use this image when explaining:

- The practical value of anomaly detection.
- Why early warning matters.
- Why the project is useful even if proxy precision/recall are low.

## 11. Why This Window Is Anomalous

![Why this window is anomalous](analysis_outputs/images/11_why_anomaly_comparison.svg)

**File:** `analysis_outputs/images/11_why_anomaly_comparison.svg`

This image directly answers the question: why is this window considered an anomaly?

What it shows:

- The detected anomaly window.
- The closest non-anomalous window.
- The typical median window shape.
- Matrix Profile score.
- Matrix Profile threshold.
- Score percentile.
- Closest-shape distance.
- Number of high-demand points inside the window.

Why it matters:

This is one of the most important explanation figures. It shows that the anomaly is not just a random flagged point. It is a 4-hour temporal pattern whose shape differs from normal or typical behavior. This supports the Matrix Profile idea that anomalies are subsequences with weak nearest-neighbor matches.

Use this image when explaining:

- Why a specific example is anomalous.
- Why shape matters more than a single high value.
- Why Matrix Profile is interpretable.
- How the project connects to similarity search and discord discovery.

## Recommended Image Order For Slides

Use this order if you are making a presentation:

1. Seasonality heatmap: show why threshold-only detection is weak.
2. Focused demand anomalies: show the problem visually.
3. Matrix Profile score: explain discord discovery.
4. Why this window is anomalous: explain one concrete example.
5. SAX word frequency: explain the second course concept.
6. Method overlap: show the methods are complementary.
7. Proxy metric comparison: discuss evaluation limitations.
8. Lead-time histogram: end with practical value.

## Main Message

The images should support one clear argument:

> High demand and pattern anomaly are not the same thing. Matrix Profile and SAX were chosen because they analyze temporal shapes, while the threshold baseline only measures volume.
