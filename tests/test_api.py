import pytest
from fastapi.testclient import TestClient

from review_sentiment.api import MAX_BATCH_SIZE, app


@pytest.fixture()
def client(model_files, monkeypatch):
    model_path, metrics_path = model_files
    monkeypatch.setenv("MODEL_PATH", str(model_path))
    monkeypatch.setenv("METRICS_PATH", str(metrics_path))
    with TestClient(app) as c:
        yield c


@pytest.fixture()
def client_without_model(tmp_path, monkeypatch):
    monkeypatch.setenv("MODEL_PATH", str(tmp_path / "missing.joblib"))
    monkeypatch.setenv("METRICS_PATH", str(tmp_path / "missing.json"))
    with TestClient(app) as c:
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["model_loaded"] is True


def test_demo_page_is_served(client):
    r = client.get("/")
    assert r.status_code == 200
    assert "text/html" in r.headers["content-type"]


def test_model_card_hides_confusion_matrix(client):
    r = client.get("/model")
    assert r.status_code == 200
    body = r.json()
    assert body["model"]["name"] == "Logistic Regression"
    assert "confusion_matrix" not in body["test"]


@pytest.mark.parametrize(
    ("text", "expected"),
    [("delicious, great taste, I love it", "positive"), ("terrible and stale, waste", "negative")],
)
def test_predict(client, text, expected):
    r = client.post("/predict", json={"text": text})
    assert r.status_code == 200
    body = r.json()
    assert body["sentiment"] == expected
    assert 0.5 <= body["confidence"] <= 1
    assert body["explanation"], "explanation should list contributing terms"
    sign = 1 if expected == "positive" else -1
    assert sign * body["explanation"][0]["weight"] > 0


def test_predict_batch_matches_single(client):
    texts = ["great taste", "awful smell", "love it"]
    batch = client.post("/predict/batch", json={"texts": texts}).json()["predictions"]
    singles = [client.post("/predict", json={"text": t}).json() for t in texts]
    assert [p["probability_positive"] for p in batch] == [
        s["probability_positive"] for s in singles
    ]


@pytest.mark.parametrize(
    "payload",
    [
        {"text": ""},
        {"text": "   "},
        {"text": "a" * 5001},
        {},
    ],
)
def test_predict_rejects_invalid_input(client, payload):
    assert client.post("/predict", json=payload).status_code == 422


def test_batch_size_is_limited(client):
    r = client.post("/predict/batch", json={"texts": ["ok"] * (MAX_BATCH_SIZE + 1)})
    assert r.status_code == 422
    assert client.post("/predict/batch", json={"texts": []}).status_code == 422


def test_returns_503_when_model_missing(client_without_model):
    assert client_without_model.get("/health").status_code == 503
    assert client_without_model.post("/predict", json={"text": "good"}).status_code == 503
