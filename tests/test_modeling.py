import numpy as np

from review_sentiment.evaluation import compute_metrics, top_terms
from review_sentiment.modeling import candidate_models, explain, load_model, save_model


def test_pipeline_separates_obvious_reviews(trained_pipeline):
    proba = trained_pipeline.predict_proba(
        ["delicious, I love it, great taste", "terrible, stale, waste of money"]
    )[:, 1]
    assert proba[0] > 0.5 > proba[1]


def test_pipeline_applies_cleaning(trained_pipeline):
    # Cleaning lives inside the pipeline: raw HTML/casing must not change the output.
    a = trained_pipeline.predict_proba(["GREAT taste!!<br />I LOVE it"])
    b = trained_pipeline.predict_proba(["great taste i love it"])
    np.testing.assert_allclose(a, b)


def test_explain_returns_signed_contributions(trained_pipeline):
    terms = dict(explain(trained_pipeline, "great taste but terrible package", top_k=10))
    assert terms["great"] > 0
    assert terms["terrible"] < 0


def test_explain_unknown_words_is_empty(trained_pipeline):
    assert explain(trained_pipeline, "zzzz qqqq") == []


def test_save_and_load_roundtrip(tmp_path, trained_pipeline):
    path = save_model(trained_pipeline, tmp_path / "sub" / "m.joblib")
    loaded = load_model(path)
    text = ["good value"]
    np.testing.assert_allclose(loaded.predict_proba(text), trained_pipeline.predict_proba(text))


def test_top_terms_are_ordered(trained_pipeline):
    terms = top_terms(trained_pipeline, k=5)
    neg = [w for _, w in terms["negative"]]
    pos = [w for _, w in terms["positive"]]
    assert neg == sorted(neg) and all(w < 0 for w in neg)
    assert pos == sorted(pos, reverse=True) and all(w > 0 for w in pos)


def test_compute_metrics_majority_baseline():
    y_true = np.array([0, 0, 1, 1, 1, 1, 1, 1, 1, 1])
    m = compute_metrics(y_true, np.ones_like(y_true))
    assert m["accuracy"] == 0.8
    assert m["balanced_accuracy"] == 0.5  # accuracy alone hides that negatives are never found
    assert m["per_class"]["negative"]["recall"] == 0.0
    assert m["confusion_matrix"] == [[0, 2], [0, 8]]


def test_candidates_include_baseline_and_unique_labels():
    candidates = candidate_models()
    labels = [c.label for c in candidates]
    assert "Majority class" in labels
    assert len(labels) == len(set(labels))
