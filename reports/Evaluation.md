# LeadWise | Evaluation

**Synthetic data only.** Each row represents a different open enquiry. A positive label means
the student joined within 30 days after the snapshot. No intervention was simulated.

## Who appears in the first 20 calls?

| Ordering | Eventual joiners in 20 | Precision@20 |
|---|---:|---:|
| Model probability, highest first | 18 | 90.0% |
| Oldest enquiry first | 5 | 25.0% |

Both orders use the same 300 test records with ID ascending to break ties.
The overall join rate was 39.7%. We fixed the budget at 20 before evaluation.
One outcome changes precision@20 by five percentage points. This estimates how well the
queue concentrates likely joiners. It cannot measure extra enrolments from making calls.
The simulator encodes the relationships the model learns, so real-world performance remains unknown.

## Data and decisions

| Split | Examples | Joined | Rate |
|---|---:|---:|---:|
| test | 300 | 119 | 39.7% |
| train | 1400 | 559 | 39.9% |
| validation | 300 | 120 | 40.0% |

We stratified by outcome with seed 42, fitted preprocessing and both models on training rows
and chose the cutoff on validation rows. The grid covered 0.10 through 0.90 in 0.01 steps.
We maximized F1 (harmonic mean of precision and recall), preferring the higher cutoff in ties.
The chosen cutoff was **0.44** with validation F1 75.8%.
Validation counts by operational band were Low 158, High 74, Medium 68.
We kept the original 40 and 70 display boundaries. These rules guide staff actions separately
from the binary evaluation cutoff. All classifications use full precision.

## Held-out classification

| Method | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Logistic regression | 78.0% | 70.2% | 77.3% | 73.6% |
| Constant training prevalence | 60.3% | 0.0% | 0.0% | 0.0% |

Both models use the selected cutoff. Undefined precision or recall is recorded as zero.
The constant model gives everyone the same score and cannot prioritize individuals.

| Actual outcome | Predicted no | Predicted yes |
|---|---:|---:|
| Did not join | 142 | 39 |
| Joined | 27 | 92 |

**False positive** — LW-0096 (NEET, Walk-in) scored 88 and did not join. Model signals in order of magnitude — First reply in 0 min (Higher) · Walk-in source (Higher) · 277 min since enquiry (Higher). An unnecessary call could use a scarce slot.

**False negative** — LW-0028 (JEE, Instagram) scored 30 and joined. Model signals in order of magnitude — Instagram source (Lower) · 3 follow-ups (Higher) · First reply in 13 min (Higher). A promising student might wait longer.
Even strong signals leave uncertainty because labels include random variation.
The classifier is decision support. Keep lower-ranked enquiries in the follow-up process.

## Do probabilities match observed frequencies?

| Probability | Count | Mean prediction | Joined |
|---|---:|---:|---:|
| 0–20% | 100 | 12.8% | 11.0% |
| 20–40% | 63 | 28.7% | 22.2% |
| 40–60% | 44 | 50.3% | 43.2% |
| 60–80% | 45 | 70.8% | 77.8% |
| 80–100% | 48 | 86.0% | 83.3% |

Lower limits are inclusive and upper limits exclusive except for 100%. Treat gaps in small
bands cautiously. Recheck calibration on recent real cohorts before using scores as forecasts.

## Cost of 100 predictions

Machine — Windows AMD64 AMD64 Family 25 Model 117 Stepping 2, AuthenticAMD / Python 3.12.10. FastAPI TestClient, in process, 10 warm-ups then
100 sequential successful POST requests using different test rows in ID order.
Total measured request time **1.2754 s**, median 12.22 ms,
p95 15.32 ms. Includes validation, inference, explanation and client overhead.
Excludes network transit, startup, training, storage and idle capacity.

External inference fees **₹0 per 100**. At a hypothetical ₹5/hour,
busy-time compute is approximately **₹0.001771 per 100**
(1.2754 × 5 ÷ 3,600). This is an illustration.
An always-on service costs 100 × monthly bill ÷ monthly requests per 100 requests.
Latency and cost estimates vary between machines and runs.

## Before using real admissions data

Collect only consented, necessary fields, limit access and deduplicate people across channels.
Rebuild point-in-time features from reliable timestamps and allow the entire 30-day label
window to mature. Split by time and keep people disjoint. Check drift, missingness,
calibration, precision and recall by course and region, including possible geographic proxies.
Contacts reflect historical staff decisions. Pilot a randomized queue comparison with
follow-up safeguards to measure actual impact and review disparities before rollout.

## Reproduction and audit trail

Run `python -m leadwise.build` from the repository root.
[Split IDs](splits.csv) · [20 cases](cases.csv) · [All predictions](predictions.csv) · [Metrics](metrics.json)

The case sheet uses the first 20 test IDs in ascending order, without filtering by result.
Each includes the inputs, actual label, score, class, correctness, reasons, action and both ranks.
Invalid request tests are separate. Recompute accuracy as correct rows divided by all test rows,
precision as 92/(92+39) and recall as 92/(92+27).
