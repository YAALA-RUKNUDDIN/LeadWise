"""Train only on train rows, choose a threshold only on validation rows."""

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from .generate import inputs, read_data
from .schema import MODEL, REPORTS
from .scoring import GROUPS, NUMERIC, action, features


def split(df):
    train, rest = train_test_split(df, test_size=600, random_state=42, stratify=df.joined)
    val, test = train_test_split(rest, test_size=300, random_state=42, stratify=rest.joined)
    return train, val, test


def fit(train, val):
    encode = ColumnTransformer(
        [
            ("categories", OneHotEncoder(sparse_output=False), ["course", "source"]),
            ("continuous", StandardScaler(), NUMERIC),
        ]
    )
    model = make_pipeline(FunctionTransformer(features), encode, LogisticRegression(max_iter=1000))
    rows = inputs(train)
    model.fit(rows, train.joined)
    dummy = DummyClassifier(strategy="prior").fit(rows, train.joined)
    p = model.predict_proba(inputs(val))[:, 1]
    grid = range(10, 91)
    f1 = {i: f1_score(val.joined, p >= i / 100, zero_division=0) for i in grid}
    best = max(grid, key=lambda i: (f1[i], i))
    bands = pd.Series([action(round(float(v) * 100))[0] for v in p]).value_counts().to_dict()

    # ColumnTransformer outputs category blocks followed by the five numeric columns.
    cats = encode.named_transformers_["categories"].categories_
    group_index = [0] * len(cats[0]) + [1] * len(cats[1]) + [2, 3, 3, 4, 4]
    center = model[:-1].transform(rows).mean(axis=0)
    return {
        "model": model,
        "dummy": dummy,
        "threshold": best / 100,
        "validation_f1": float(f1[best]),
        "validation_bands": bands,
        "center": center,
        "group_map": np.eye(len(GROUPS))[group_index],
    }


def main():
    train, val, test = split(read_data())
    bundle = fit(train, val)
    bundle["queue"] = [dict(row, enquiry_id=key) for row, key in zip(inputs(test), test.enquiry_id)]
    REPORTS.mkdir(exist_ok=True)
    splits = pd.concat(
        [
            frame[["enquiry_id"]].assign(split=name)
            for name, frame in [("train", train), ("validation", val), ("test", test)]
        ]
    )
    splits.to_csv(REPORTS / "splits.csv", index=False, lineterminator="\n")
    MODEL.parent.mkdir(exist_ok=True)
    joblib.dump(bundle, MODEL)
    print(
        "Validation cutoff, F1, bands:",
        bundle["threshold"],
        bundle["validation_f1"],
        bundle["validation_bands"],
    )


if __name__ == "__main__":
    main()
