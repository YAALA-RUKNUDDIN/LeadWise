"""Render the report from measured results so tables stay in sync."""

from .schema import REPORTS


def write_report(m, df):
    def pct(n):
        return f"{n:.1%}" if n is not None else "—"

    def metric_row(name, result):
        values = [pct(result[k]) for k in ("accuracy", "precision", "recall", "f1")]
        return "| " + " | ".join([name, *values]) + " |"

    def mistake(prediction):
        errors = df[(df.predicted == prediction) & ~df.correct]
        if errors.empty:
            return "No such error in this test set."
        r = errors.iloc[0]
        outcome = "did not join" if prediction else "joined"
        return (
            f"{r.enquiry_id} ({r.course}, {r.source}) scored {r.lead_score} and {outcome}. "
            f"Model signals in order of magnitude — {r.reasons.replace('|', '·')}."
        )

    (tn, fp), (fn, tp) = m["model"]["matrix"]
    a, b, k = m["model_hits"], m["oldest_hits"], m["k"]
    timing = m["timing"]
    bands = "\n".join(
        f"| {r['band']} | {r['n']} | {pct(r['expected'])} | {pct(r['actual'])} |"
        for r in m["bands"]
    )
    splits = "\n".join(
        f"| {key} | {r['size']} | {r['sum']} | {pct(r['sum'] / r['size'])} |"
        for key, r in m["splits"].items()
    )
    text = f"""# LeadWise | Evaluation

**Synthetic data only.** Each row represents a different open enquiry. A positive label means
the student joined within 30 days after the snapshot. No intervention was simulated.

## Who appears in the first 20 calls?

| Ordering | Eventual joiners in 20 | Precision@20 |
|---|---:|---:|
| Model probability, highest first | {a} | {pct(a / k)} |
| Oldest enquiry first | {b} | {pct(b / k)} |

Both orders use the same {m["n"]} test records with ID ascending to break ties.
The overall join rate was {pct(m["joined"] / m["n"])}. We fixed the budget at 20 before evaluation.
One outcome changes precision@20 by five percentage points. This estimates how well the
queue concentrates likely joiners. It cannot measure extra enrolments from making calls.
The simulator encodes the relationships the model learns, so real-world performance remains unknown.

## Data and decisions

| Split | Examples | Joined | Rate |
|---|---:|---:|---:|
{splits}

We stratified by outcome with seed 42, fitted preprocessing and both models on training rows
and chose the cutoff on validation rows. The grid covered 0.10 through 0.90 in 0.01 steps.
We maximized F1 (harmonic mean of precision and recall), preferring the higher cutoff in ties.
The chosen cutoff was **{m["threshold"]:.2f}** with validation F1 {pct(m["validation_f1"])}.
Validation counts by operational band were {", ".join(f"{k} {v}" for k, v in m["validation_bands"].items())}.
We kept the original 40 and 70 display boundaries. These rules guide staff actions separately
from the binary evaluation cutoff. All classifications use full precision.

## Held-out classification

| Method | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
{metric_row("Logistic regression", m["model"])}
{metric_row("Constant training prevalence", m["dummy"])}

Both models use the selected cutoff. Undefined precision or recall is recorded as zero.
The constant model gives everyone the same score and cannot prioritize individuals.

| Actual outcome | Predicted no | Predicted yes |
|---|---:|---:|
| Did not join | {tn} | {fp} |
| Joined | {fn} | {tp} |

**False positive** — {mistake(1)} An unnecessary call could use a scarce slot.

**False negative** — {mistake(0)} A promising student might wait longer.
Even strong signals leave uncertainty because labels include random variation.
The classifier is decision support. Keep lower-ranked enquiries in the follow-up process.

## Do probabilities match observed frequencies?

| Probability | Count | Mean prediction | Joined |
|---|---:|---:|---:|
{bands}

Lower limits are inclusive and upper limits exclusive except for 100%. Treat gaps in small
bands cautiously. Recheck calibration on recent real cohorts before using scores as forecasts.

## Cost of 100 predictions

Machine — {timing["machine"]}. FastAPI TestClient, in process, 10 warm-ups then
{timing["n"]} sequential successful POST requests using different test rows in ID order.
Total measured request time **{timing["seconds"]:.4f} s**, median {timing["median_ms"]:.2f} ms,
p95 {timing["p95_ms"]:.2f} ms. Includes validation, inference, explanation and client overhead.
Excludes network transit, startup, training, storage and idle capacity.

External inference fees **₹0 per 100**. At a hypothetical ₹{timing["hourly_inr"]}/hour,
busy-time compute is approximately **₹{timing["cost_inr"]:.6f} per 100**
({timing["seconds"]:.4f} × {timing["hourly_inr"]} ÷ 3,600). This is an illustration.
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
precision as {tp}/({tp}+{fp}) and recall as {tp}/({tp}+{fn}).
"""
    (REPORTS / "Evaluation.md").write_text(text, encoding="utf-8")
