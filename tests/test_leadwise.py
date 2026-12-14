"""Run after python -m leadwise.build. No network or external credentials required."""

import json

import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from scipy.special import expit

from leadwise.api import create_app
from leadwise.generate import generate, inputs, read_data, validate
from leadwise.schema import EXAMPLE, FIELDS, MODEL, REPORTS, SOURCES
from leadwise.scoring import GROUPS, action, effects, features, ranked_queue, score_rows
from leadwise.train import fit, split


@pytest.fixture(scope="module")
def bundle():
    return joblib.load(MODEL)


@pytest.fixture(scope="module")
def client():
    with TestClient(create_app()) as session:
        yield session


def test_generator():
    df = generate()
    validate(df)
    pd.testing.assert_frame_equal(df, generate())
    pd.testing.assert_frame_equal(df, read_data())
    assert set(df.source) == set(SOURCES)
    assert 0 < df.joined.mean() < 1
    assert df.loc[df.age_minutes == 0, "response_time_minutes"].isna().all()
    assert df.age_minutes.eq(0).any() and df.response_time_minutes.eq(0).any()
    df.loc[0, "enquiry_id"] = df.loc[1, "enquiry_id"]
    with pytest.raises(ValueError):
        validate(df)


def test_split_and_retraining(bundle):
    train, val, test = split(read_data())
    manifest = pd.read_csv(REPORTS / "splits.csv")
    assert manifest.enquiry_id.nunique() == len(manifest) == 2000
    assert [len(train), len(val), len(test)] == [1400, 300, 300]
    for name, subset in [("train", train), ("validation", val), ("test", test)]:
        assert set(manifest[manifest.split == name].enquiry_id) == set(
            subset.enquiry_id
        )
    other = fit(train, val)
    assert other["threshold"] == bundle["threshold"]
    np.testing.assert_allclose(
        other["model"].predict_proba(inputs(test)),
        bundle["model"].predict_proba(inputs(test)),
    )
    np.testing.assert_allclose(
        bundle["model"][:-1].transform(inputs(train)).mean(axis=0), bundle["center"]
    )


def test_no_target_or_location_dependency(bundle):
    changed = dict(EXAMPLE, location="Pune", joined=1, enquiry_id="OTHER")
    pd.testing.assert_frame_equal(features([EXAMPLE]), features([changed]))
    assert score_rows(bundle, [EXAMPLE]) == score_rows(bundle, [changed])


def test_explanations_reconstruct_predictions(bundle):
    rows = inputs(read_data())
    model = bundle["model"]
    p, values = effects(bundle, rows)
    baseline = model[-1].intercept_[0] + model[-1].coef_[0] @ bundle["center"]
    np.testing.assert_allclose(
        baseline + values.sum(axis=1), model.decision_function(rows), atol=1e-10
    )
    np.testing.assert_allclose(expit(baseline + values.sum(axis=1)), p)
    np.testing.assert_allclose(model.predict_proba(rows)[:, 1], p)
    assert np.all(bundle["group_map"].sum(axis=1) == 1)
    for result, parts in zip(score_rows(bundle, rows), values):
        top = np.argsort(-np.abs(parts), kind="stable")[:3]
        assert [r["feature"] for r in result["reasons"]] == [GROUPS[i] for i in top]
        for i, reason in zip(top, result["reasons"]):
            assert reason["direction"] == (
                "Higher"
                if parts[i] > 1e-6
                else "Lower"
                if parts[i] < -1e-6
                else "Neutral"
            )


@pytest.mark.parametrize(
    "score,tier",
    [
        (0, "Low"),
        (39, "Low"),
        (40, "Medium"),
        (69, "Medium"),
        (70, "High"),
        (100, "High"),
    ],
)
def test_priority(score, tier):
    advice = {
        "High": "Call today",
        "Medium": "Send fee details",
        "Low": "Follow up in 3 days",
    }
    assert action(score) == (tier, advice[tier])


@pytest.mark.parametrize(
    "change",
    [
        {"joined": 1},
        {"age_minutes": -1},
        {"age_minutes": 2881},
        {"follow_ups": 1},
        {"follow_ups": -1},
        {"follow_ups": 5},
        {"follow_ups": True},
        {"age_minutes": "30"},
        {"source": "Unknown"},
        {"course": "Other"},
        {"location": "Other"},
        {"response_time_minutes": 1},
        {"response_time_minutes": -1},
        {"response_time_minutes": 3, "age_minutes": 62, "follow_ups": 1},
    ],
)
def test_rejects_bad_enquiry(client, change):
    response = client.post("/predict", json=EXAMPLE | change)
    assert response.status_code == 422
    assert "lead_score" not in response.json()


def test_missing_fields(client):
    assert client.post("/predict", json={}).status_code == 422


def test_swagger_omitted_reply_matches_null(client):
    fresh = {key: value for key, value in EXAMPLE.items() if value is not None}
    response = client.post("/predict", json=fresh)
    assert response.status_code == 200
    assert response.json() == client.post("/predict", json=EXAMPLE).json()
    assert client.post("/predict", json=fresh | {"follow_ups": 1}).status_code == 422


@pytest.mark.parametrize(
    "change",
    [
        {},
        {"response_time_minutes": 0},
        {"age_minutes": 2880, "response_time_minutes": 2640, "follow_ups": 4},
    ],
)
def test_valid(client, bundle, change):
    row = EXAMPLE | change
    response = client.post("/predict", json=row)
    assert response.status_code == 200
    res = response.json()
    assert res == score_rows(bundle, [row])[0]
    assert 0 <= res["lead_score"] == round(100 * res["probability"]) <= 100
    assert len({r["feature"] for r in res["reasons"]}) == 3
    assert (res["priority"], res["suggested_action"]) == action(res["lead_score"])


def test_queue_and_dashboard(client, bundle):
    assert client.get("/health").json()["status"] == "ready"
    for route in ["/", "/docs", "/openapi.json", "/static/app.js", "/static/style.css"]:
        assert client.get(route).status_code == 200
    queue = client.get("/queue").json()["rows"]
    assert len(queue) == 300 and all("joined" not in row for row in queue)
    assert queue == sorted(queue, key=lambda r: (-r["probability"], r["enquiry_id"]))
    assert queue == ranked_queue(bundle)
    for row in queue[::25]:
        actual = client.post("/predict", json={k: row[k] for k in FIELDS}).json()
        assert actual["lead_score"] == row["lead_score"]
        assert actual["reasons"] == row["reasons"]


@pytest.mark.parametrize("broken", [False, True])
def test_unavailable(tmp_path, broken):
    path = tmp_path / "missing.joblib"
    if broken:
        path.write_bytes(b"invalid")
    with TestClient(create_app(path)) as session:
        assert session.get("/health").status_code == 503
        assert session.get("/queue").status_code == 503
        assert session.post("/predict", json=EXAMPLE).status_code == 503


def test_evaluation_matches_predictions(client):
    m = json.loads((REPORTS / "metrics.json").read_text(encoding="utf-8"))
    assert client.get("/evaluation").json() == m
    records = pd.read_csv(REPORTS / "predictions.csv")
    assert len(records) == 300
    pd.testing.assert_frame_equal(records.head(20), pd.read_csv(REPORTS / "cases.csv"))
    assert (records.predicted == (records.probability >= m["threshold"])).all()
    assert (records.correct == (records.joined == records.predicted)).all()
    assert records.correct.mean() == pytest.approx(m["model"]["accuracy"])
    assert records[records.predicted == 1].joined.mean() == pytest.approx(
        m["model"]["precision"]
    )
    assert records[records.joined == 1].predicted.mean() == pytest.approx(
        m["model"]["recall"]
    )
    for col, key in [("probability", "model_hits"), ("age_minutes", "oldest_hits")]:
        top = records.sort_values([col, "enquiry_id"], ascending=[False, True]).head(20)
        assert top.joined.sum() == m[key]
    t = m["timing"]
    assert t["n"] == 100 and t["cost_inr"] == pytest.approx(
        t["seconds"] * t["hourly_inr"] / 3600
    )


def test_browser_policy(client):
    response = client.get("/")
    assert "frame-ancestors 'none'" in response.headers["content-security-policy"]
    assert response.headers["x-content-type-options"] == "nosniff"
    assert client.get("/", headers={"host": "unconfigured.invalid"}).status_code == 400


def test_body_limits(client):
    assert client.post("/predict", content="plain text").status_code == 415
    assert client.post("/predict", json={"data": "a" * 4096}).status_code == 413
    assert client.post("/predict", content=iter([b"{}"])).status_code == 411


def test_deployment(monkeypatch):
    monkeypatch.setenv("LEADWISE_MODE", "production")
    monkeypatch.delenv("LEADWISE_HOSTS", raising=False)
    with pytest.raises(ValueError):
        create_app()
    monkeypatch.setenv("LEADWISE_HOSTS", "demo.example.org")
    with TestClient(create_app(), base_url="https://demo.example.org") as session:
        assert session.get("/health").status_code == 200
        assert session.get("/docs").status_code == 404
        assert session.get("/openapi.json").status_code == 404
        assert session.post("/predict", json=EXAMPLE).status_code == 200
