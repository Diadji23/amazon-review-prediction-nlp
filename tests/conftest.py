"""Shared fixtures: a tiny synthetic review corpus and a model trained on it.

The real dataset (300 MB) is never needed to run the test-suite, so CI stays fast.
"""

from __future__ import annotations

import json
import random

import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from review_sentiment.modeling import build_vectorizer, make_pipeline, save_model

POSITIVE = [
    "great taste, I love it",
    "delicious and fresh, highly recommend",
    "excellent product, will buy again",
    "my dog loves these treats",
    "perfect snack, very good value",
    "best coffee I have had, amazing",
    "wonderful flavor and fast delivery",
    "really good, the kids love it",
    "nice texture and great price",
    "fantastic quality, love the smell",
]
NEGATIVE = [
    "terrible taste, do not buy",
    "awful, it arrived stale",
    "waste of money, very disappointed",
    "horrible smell, my dog would not eat it",
    "worst product ever, never again",
    "did not like it, too salty",
    "bad quality and broken package",
    "disgusting flavor, returned it",
    "not worth the price, poor",
    "stale and tasteless, disappointed",
]


def _make_reviews(n_per_class: int = 60, seed: int = 0) -> pd.DataFrame:
    rng = random.Random(seed)
    rows = []
    for i in range(n_per_class):
        rows.append({"Text": f"{rng.choice(POSITIVE)} ({i})", "Score": rng.choice([4, 5])})
        rows.append({"Text": f"{rng.choice(NEGATIVE)} ({i})", "Score": rng.choice([1, 2])})
    return pd.DataFrame(rows)


@pytest.fixture(scope="session")
def reviews_df() -> pd.DataFrame:
    return _make_reviews()


@pytest.fixture(scope="session")
def trained_pipeline(reviews_df):
    df = reviews_df
    y = (df["Score"] >= 4).astype(int)
    pipeline = make_pipeline(build_vectorizer(max_features=None, min_df=1), LogisticRegression())
    return pipeline.fit(df["Text"], y)


@pytest.fixture(scope="session")
def model_files(tmp_path_factory, trained_pipeline):
    """Model + metrics written to disk, as the API expects them."""
    root = tmp_path_factory.mktemp("artifacts")
    model_path = save_model(trained_pipeline, root / "model.joblib")
    metrics = {
        "model": {"name": "Logistic Regression", "params": {}},
        "dataset": {"final_rows": 120},
        "test": {"accuracy": 1.0, "f1_macro": 1.0, "confusion_matrix": [[1, 0], [0, 1]]},
        "baseline_majority_class_test": {"accuracy": 0.5},
    }
    metrics_path = root / "metrics.json"
    metrics_path.write_text(json.dumps(metrics))
    return model_path, metrics_path


@pytest.fixture()
def raw_csv(tmp_path, reviews_df) -> str:
    """A Kaggle-shaped CSV including neutral rows and duplicates."""
    df = reviews_df.copy()
    extra = pd.DataFrame(
        [
            {"Text": "it is ok i guess", "Score": 3},
            {"Text": df.loc[0, "Text"], "Score": df.loc[0, "Score"]},
        ]
    )
    df = pd.concat([df, extra], ignore_index=True)
    df.insert(0, "Id", range(1, len(df) + 1))
    path = tmp_path / "Reviews.csv"
    df.to_csv(path, index=False)
    return str(path)
