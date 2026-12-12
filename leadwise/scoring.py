"""The UI, API and evaluation all use these scoring functions."""

import numpy as np
import pandas as pd

GROUPS = ["course", "source", "age_minutes", "response_time_minutes", "follow_ups"]
NUMERIC = ["age_minutes", "log_reply", "unanswered", "first_two", "later"]


def features(rows):
    df = pd.DataFrame(rows)
    reply = pd.to_numeric(df.response_time_minutes)
    return pd.DataFrame(
        {
            "course": df.course,
            "source": df.source,
            "age_minutes": df.age_minutes,
            "log_reply": np.log1p(reply.fillna(85)),
            "unanswered": reply.isna().astype(int),
            "first_two": df.follow_ups.clip(upper=2),
            "later": (df.follow_ups - 2).clip(lower=0),
        }
    )


def action(score):
    if score >= 70:
        return "High", "Call today"
    if score >= 40:
        return "Medium", "Send fee details"
    return "Low", "Follow up in 3 days"


def effects(bundle, rows):
    """Return probabilities and signed contributions in original input groups."""
    model = bundle["model"]
    x = model[:-1].transform(rows)
    clf = model[-1]
    p = clf.predict_proba(x)[:, 1]
    pieces = (x - bundle["center"]) * clf.coef_[0]
    contributions = pieces @ bundle["group_map"]
    if not (
        np.isfinite(contributions).all() and np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all()
    ):
        raise ValueError("Invalid model result")
    return p, contributions


def explain(row, contributions):
    reply = row["response_time_minutes"]
    labels = [
        f"{row['course']} course",
        f"{row['source']} source",
        f"{row['age_minutes']:,} min since enquiry",
        "No reply yet" if reply is None else f"First reply in {reply:,} min",
        "1 follow-up" if row["follow_ups"] == 1 else f"{row['follow_ups']} follow-ups",
    ]
    reasons = []
    for i in np.argsort(-np.abs(contributions), kind="stable")[:3]:
        value = contributions[i]
        direction = "Higher" if value > 1e-6 else "Lower" if value < -1e-6 else "Neutral"
        reasons.append({"feature": GROUPS[i], "observed": labels[i], "direction": direction})
    return reasons


def score_rows(bundle, rows):
    probabilities, contributions = effects(bundle, rows)
    results = []
    for row, p, parts in zip(rows, probabilities, contributions, strict=True):
        score = round(float(p) * 100)
        priority, advice = action(score)
        results.append(
            {
                "lead_score": score,
                "priority": priority,
                "suggested_action": advice,
                "reasons": explain(row, parts),
                "probability": float(p),
            }
        )
    return results


def ranked_queue(bundle):
    rows = bundle["queue"]
    scores = score_rows(bundle, rows)
    enriched = [dict(row, **result) for row, result in zip(rows, scores, strict=True)]
    return sorted(enriched, key=lambda r: (-r["probability"], r["enquiry_id"]))
