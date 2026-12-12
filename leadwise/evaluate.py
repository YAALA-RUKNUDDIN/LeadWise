"""Apply the frozen model to the test split and benchmark the actual API code."""

import json
import platform
import time

import joblib
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from .api import create_app
from .generate import inputs, read_data
from .schema import MODEL, REPORTS
from .scoring import score_rows


def metrics(y, predicted):
    return {
        "accuracy": float(accuracy_score(y, predicted)),
        "precision": float(precision_score(y, predicted, zero_division=0)),
        "recall": float(recall_score(y, predicted, zero_division=0)),
        "f1": float(f1_score(y, predicted, zero_division=0)),
        "matrix": confusion_matrix(y, predicted, labels=[0, 1]).tolist(),
    }


def benchmark(rows):
    samples = []
    with TestClient(create_app()) as client:
        for i, row in enumerate(rows[:110]):
            start = time.perf_counter()
            response = client.post("/predict", json=row)
            response.raise_for_status()
            elapsed = time.perf_counter() - start
            if i >= 10:
                samples.append(elapsed)
    total = sum(samples)
    rate = 5
    return {
        "n": len(samples),
        "seconds": total,
        "median_ms": float(np.median(samples) * 1000),
        "p95_ms": float(np.percentile(samples, 95) * 1000),
        "hourly_inr": rate,
        "cost_inr": total * rate / 3600,
        "machine": f"{platform.system()} {platform.machine()} "
        f"{platform.processor()} / Python {platform.python_version()}",
    }


def main():
    bundle = joblib.load(MODEL)
    df = read_data().merge(pd.read_csv(REPORTS / "splits.csv"), validate="1:1", on="enquiry_id")
    test = (
        df[df.split == "test"]
        .sort_values("enquiry_id")
        .drop(columns="split")
        .reset_index(drop=True)
    )
    rows = inputs(test)
    if len(test) != 300 or [dict(r, enquiry_id=k) for r, k in zip(rows, test.enquiry_id)] != sorted(
        bundle["queue"], key=lambda row: row["enquiry_id"]
    ):
        raise ValueError("Stale split or model. Rebuild the pipeline.")
    scores = pd.DataFrame(score_rows(bundle, rows))
    scores["reasons"] = scores.reasons.map(
        lambda items: " | ".join(f"{r['observed']} ({r['direction']})" for r in items)
    )
    results = pd.concat([test, scores], axis=1)
    results["predicted"] = (results.probability >= bundle["threshold"]).astype(int)
    results["correct"] = results.predicted == results.joined
    dummy = bundle["dummy"].predict_proba(rows)[:, 1] >= bundle["threshold"]
    results["dummy_class"] = dummy.astype(int)
    for col, label in [("probability", "model_rank"), ("age_minutes", "oldest_rank")]:
        results[label] = results[col].rank(method="first", ascending=False).astype(int)
    results.to_csv(REPORTS / "predictions.csv", index=False, lineterminator="\n")
    results.head(20).to_csv(REPORTS / "cases.csv", index=False, lineterminator="\n")
    bands = []
    for i in range(5):
        sample = results[(results.probability * 5).astype(int).clip(upper=4) == i]
        bands.append(
            {
                "band": f"{20 * i}–{20 * i + 20}%",
                "n": len(sample),
                "expected": float(sample.probability.mean()) if len(sample) else None,
                "actual": float(sample.joined.mean()) if len(sample) else None,
            }
        )
    summary = {
        "n": len(test),
        "joined": int(test.joined.sum()),
        "threshold": bundle["threshold"],
        "validation_f1": bundle["validation_f1"],
        "validation_bands": bundle["validation_bands"],
        "model": metrics(test.joined, results.predicted),
        "dummy": metrics(test.joined, dummy),
        "splits": df.groupby("split").joined.agg(["size", "sum"]).to_dict("index"),
        "bands": bands,
        "k": 20,
        "model_hits": int(results[results.model_rank <= 20].joined.sum()),
        "oldest_hits": int(results[results.oldest_rank <= 20].joined.sum()),
        "timing": benchmark(rows),
    }
    payload = json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False)
    (REPORTS / "metrics.json").write_text(payload + "\n", encoding="utf-8")
    print(payload)
    from .report import write_report

    write_report(summary, results)


if __name__ == "__main__":
    main()
