# Final Project Progress Summary

This summary is based on `FinalProjApr2026-7381-17751578095210.pdf` and the current notebook `uber_test_2 (1).ipynb`.

## What the Final Project Requires

The final project should solve a real-world time series mining problem and show clear reasoning, not only code. The project needs:

- A clear problem definition, such as anomaly detection, forecasting, classification, clustering, motif discovery, or similarity search.
- A suitable dataset, either public, collected, or simulated, with enough complexity to support meaningful analysis.
- At least one course-related technical component, such as Matrix Profile, DTW, lower bounds, dimensionality reduction, uniform scaling, data augmentation, or similarity search.
- A full methodology explaining preprocessing, representation, modeling or algorithm choices, and evaluation.
- Experimental design with task-appropriate metrics.
- Analysis and discussion that interpret the results, explain strengths and weaknesses, and describe possible improvements.
- Proper citations for external datasets, libraries, and methods.

The grading criteria emphasize problem clarity, technical correctness, course concepts, originality, analysis, and presentation.

## Project Direction

The current project is a ride-booking demand surge detection problem. It treats ride bookings as a time series and tries to identify unusual demand patterns that may happen before or during high-demand periods.

The task fits the final project as a time series anomaly detection project. It also uses course-relevant concepts because the current notebook applies Matrix Profile, SAX, Piecewise Aggregate Approximation, normalization, sliding windows, and proxy evaluation.

## Dataset Work Completed

The notebook uses `ncr_ride_bookings.csv`, which appears to come from the Kaggle Uber ride analytics dataset linked in `README.md`.

Work completed:

- Loaded the ride-booking dataset with pandas.
- Combined the `Date` and `Time` columns into one `datetime` column.
- Dropped rows where the datetime could not be parsed.
- Sorted records by datetime.
- Resampled bookings into 15-minute intervals.
- Built a demand time series where each point is the number of bookings in a 15-minute interval.
- Z-normalized the demand series before applying pattern-based methods.

The resulting time series has 35,038 samples.

## Matrix Profile Work Completed

The first main model uses Matrix Profile through `stumpy`.

Implementation details:

- Window size: `16`, representing 4 hours of 15-minute intervals.
- Method: `stumpy.stump`.
- Matrix Profile values are aligned to the end of each window.
- Anomalies are defined as windows above the 95th percentile of Matrix Profile values.
- A high-demand baseline is defined as demand above the 90th percentile.

Results:

- Matrix Profile anomalies detected: 1,752.
- Threshold-based high-demand alerts: 2,224.
- Average lead time before high-demand alerts: 111.36 minutes, using a 240-minute lookback window.

Proxy evaluation results:

- Ground-truth proxy: demand greater than 9 bookings per 15-minute interval.
- True high-demand samples: 2,224, or 6.3% of the data.
- Predicted Matrix Profile anomalies: 1,752, or 5.0% of the data.
- Overall accuracy: 89.19%.
- Anomaly precision: 0.05.
- Anomaly recall: 0.04.
- Anomaly F1-score: 0.05.

Confusion matrix:

| Actual / Predicted | Normal | Anomaly |
| --- | ---: | ---: |
| Normal | 31,156 | 1,658 |
| Anomaly | 2,130 | 94 |

The notebook also creates an interactive Plotly chart showing the demand series, Matrix Profile anomaly points, threshold alert points, and the high-demand threshold.

## SAX Work Completed

The second model adds SAX discord discovery as an alternative anomaly detection approach.

Implementation details:

- SAX window size: `16`, also representing 4 hours.
- PAA size: `4`, reducing each 4-hour window into four average segments.
- Alphabet size: `5`.
- Breakpoints are generated from a standard normal distribution.
- Each window is converted into a SAX word.
- Rare SAX words are treated as anomalies.
- The anomaly threshold is the 5th percentile of SAX word frequencies, chosen to create a similar anomaly rate to the Matrix Profile method.

Results:

- Total window periods evaluated: 35,023.
- Unique SAX patterns identified: 236.
- SAX rarity threshold: 51 occurrences.
- SAX anomalies detected: 1,799.

The notebook creates visual comparisons between Matrix Profile anomalies, SAX anomalies, overlapping anomalies, and the high-demand threshold.

## Comparison Work Completed

The notebook compares Matrix Profile and SAX against the same high-demand proxy.

Results:

| Metric | Matrix Profile | SAX |
| --- | ---: | ---: |
| Total anomalies | 1,752 | 1,799 |
| Surges correctly flagged | 94 | 79 |
| Recall against high-demand proxy | 4.23% | 3.55% |
| Precision against high-demand proxy | 5.37% | 4.39% |

Overlap results:

- Overlapping anomalies between Matrix Profile and SAX: 105.
- Jaccard similarity: 0.030.

This low overlap suggests that Matrix Profile and SAX are detecting different kinds of unusual behavior. Matrix Profile focuses on subsequences that are dissimilar to the rest of the time series, while SAX focuses on symbolic patterns that occur rarely.

## Current Interpretation

The project already demonstrates two time series anomaly detection methods on ride-booking demand data. Matrix Profile performs slightly better than SAX under the current high-demand proxy, but both methods have low precision and recall for detecting simple demand surges.

This does not necessarily mean the methods failed. It may mean that the proxy label, demand above the 90th percentile, is not the same as a true pattern anomaly. A high number of bookings can be normal during recurring peak hours, while a Matrix Profile anomaly may represent an unusual shape or behavior even if demand is not above the threshold.

The overall accuracy is high mostly because the data is imbalanced. Normal periods dominate the dataset, so accuracy is less useful than anomaly precision, recall, F1-score, lead time, and qualitative visual analysis.

## Remaining Work To Finish The Project

Important next steps:

- Write a stronger formal problem statement: detecting unusual demand patterns and early warning signals in ride-booking demand.
- Explain why a 15-minute interval and 4-hour window were chosen.
- Add dataset details, including source, number of records, date range, columns used, and citation.
- Add method explanations for Matrix Profile, SAX, PAA, and z-normalization.
- Discuss why the high-demand threshold is only a proxy label, not true ground truth.
- Add more experiments with different window sizes and thresholds.
- Consider adding another baseline, such as rolling z-score, moving average residuals, or seasonal thresholding.
- Improve the analysis section by explaining representative anomaly examples from the plots.
- Add proper citations for Kaggle, STUMPY, Matrix Profile, and SAX.
- Prepare final presentation slides around problem, data, methods, results, interpretation, and limitations.

## Current Project Status

The project already has a working anomaly detection pipeline and comparative experiment. The strongest part so far is that it uses two different time series mining approaches and compares their behavior. The main weakness is that the current evaluation uses a simple threshold proxy, so the final report should carefully explain that limitation and focus on interpreting what each method detects.
