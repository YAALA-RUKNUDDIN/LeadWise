"""Simulate one open snapshot per enquiry, then sample a future outcome."""

import numpy as np
import pandas as pd
from scipy.special import expit

from .schema import CITIES, COURSES, DATA, FIELDS, SOURCES, Enquiry


def generate(seed=42):
    rng = np.random.default_rng(seed)
    n = 2000
    course = rng.choice(COURSES, n, p=[0.36, 0.32, 0.18, 0.14])
    source = rng.choice(SOURCES, n, p=[0.18, 0.19, 0.36, 0.27])
    city = rng.choice(CITIES, n, p=[0.4, 0.2, 0.15, 0.25])
    age = rng.integers(1, 2881, n)
    age[rng.random(n) < 0.12] = 0

    # A scheduled reply is observable only if it has already happened.
    delay = rng.lognormal(np.log(85), 1.5, n).astype(int) + 1
    delay[source == "Walk-in"] = 0
    answered = (delay <= age) & (age > 0)
    available = np.where(answered, age - delay, 0)
    contacts = np.minimum(rng.poisson(available / 900), np.minimum(4, available // 60))
    wait = np.where(answered, delay, age + 85)

    # Assumptions for simulation only. Some outcomes remain unpredictable.
    channel = pd.Series(source).map(dict(zip(SOURCES, [1.55, 0.5, -1.15, -0.3]))).to_numpy()
    program = pd.Series(course).map(dict(zip(COURSES, [0.35, 0.15, -0.5, -0.15]))).to_numpy()
    logit = (
        0.65
        + channel
        + program
        - 0.39 * np.log1p(wait)
        - 0.45 * (age / 2880)
        + 0.55 * np.minimum(contacts, 2)
        - 0.38 * np.maximum(contacts - 2, 0)
        + rng.normal(0, 0.65, n)
    )
    joined = rng.binomial(1, expit(logit))
    return pd.DataFrame(
        {
            "enquiry_id": [f"LW-{i:04}" for i in range(1, n + 1)],
            "course": course,
            "source": source,
            "location": city,
            "age_minutes": age,
            "response_time_minutes": pd.array(np.where(answered, delay, np.nan), dtype="Int64"),
            "follow_ups": contacts,
            "joined": joined,
        }
    )


def inputs(df):
    return df[FIELDS].astype(object).where(df[FIELDS].notna(), None).to_dict("records")


def validate(df):
    if len(df) != 2000 or df.enquiry_id.nunique() != 2000 or set(df.joined) != {0, 1}:
        raise ValueError("Expected 2,000 unique IDs and binary outcomes.")
    for row in inputs(df):
        Enquiry.model_validate(row)


def read_data():
    df = pd.read_csv(DATA, dtype={"response_time_minutes": "Int64"})
    validate(df)
    return df


def main():
    df = generate()
    validate(df)
    DATA.parent.mkdir(exist_ok=True)
    df.to_csv(DATA, index=False, lineterminator="\n")
    print(df.describe(include="all").T.to_string())
    print(df.groupby("source").joined.agg(["size", "mean"]))


if __name__ == "__main__":
    main()
