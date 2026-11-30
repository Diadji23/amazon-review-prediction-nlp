"""Model definitions, persistence and per-prediction explanations."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.base import ClassifierMixin
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from review_sentiment.preprocessing import clean_text

SEED = 42


def build_vectorizer(max_features: int | None = 100_000, min_df: int = 3) -> TfidfVectorizer:
    """TF-IDF over unigrams + bigrams.

    Bigrams are what let a linear model read ``not good`` or ``waste money``;
    ``sublinear_tf`` dampens long, repetitive reviews.
    """
    return TfidfVectorizer(
        preprocessor=clean_text,
        ngram_range=(1, 2),
        min_df=min_df,
        max_df=0.9,
        max_features=max_features,
        sublinear_tf=True,
        dtype=np.float32,
    )


@dataclass(frozen=True)
class Candidate:
    """A classifier configuration compared during model selection."""

    name: str
    factory: Callable[[], ClassifierMixin]
    params: dict[str, Any]

    @property
    def label(self) -> str:
        if not self.params:
            return self.name
        args = ", ".join(f"{k}={v}" for k, v in self.params.items())
        return f"{self.name} ({args})"

    def build(self) -> ClassifierMixin:
        return self.factory()


def candidate_models() -> list[Candidate]:
    """Baseline + three linear text classifiers with a small regularisation grid.

    ``class_weight="balanced"`` compensates for the 84/16 class imbalance:
    without it the models trade negative-class recall for headline accuracy.
    """
    candidates = [
        Candidate("Majority class", lambda: DummyClassifier(strategy="most_frequent"), {}),
    ]
    for alpha in (0.1, 0.3, 1.0):
        candidates.append(
            Candidate("Complement NB", lambda a=alpha: ComplementNB(alpha=a), {"alpha": alpha})
        )
    for c in (2.0, 8.0, 32.0):
        candidates.append(
            Candidate(
                "Logistic Regression",
                lambda c=c: LogisticRegression(
                    C=c,
                    class_weight="balanced",
                    max_iter=2000,
                    solver="liblinear",
                    random_state=SEED,
                ),
                {"C": c},
            )
        )
    for c in (0.1, 0.3, 1.0):
        candidates.append(
            Candidate(
                "Linear SVM",
                lambda c=c: LinearSVC(C=c, class_weight="balanced", random_state=SEED),
                {"C": c},
            )
        )
    return candidates


def make_pipeline(vectorizer: TfidfVectorizer, classifier: ClassifierMixin) -> Pipeline:
    return Pipeline([("tfidf", vectorizer), ("clf", classifier)])


def save_model(pipeline: Pipeline, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, path, compress=3)
    return path


def load_model(path: str | Path) -> Pipeline:
    return joblib.load(path)


def positive_scores(model: Any, X: Any) -> np.ndarray:
    """Continuous score for the positive class (probability if available)."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return model.decision_function(X)


def explain(pipeline: Pipeline, text: str, top_k: int = 5) -> list[tuple[str, float]]:
    """Terms of ``text`` that pushed the prediction the most, with signed weights.

    For a linear model the log-odds are a sum of ``tfidf(term) * coef(term)``,
    so each term's contribution is exact, not an approximation like LIME/SHAP.
    Positive weights push towards *positive*, negative towards *negative*.
    """
    vectorizer: TfidfVectorizer = pipeline.named_steps["tfidf"]
    clf = pipeline.named_steps["clf"]
    if not hasattr(clf, "coef_"):
        return []
    row = vectorizer.transform([text]).tocsr()
    if row.nnz == 0:
        return []
    contributions = row.data * clf.coef_[0, row.indices]
    order = np.argsort(-np.abs(contributions))[:top_k]
    terms = vectorizer.get_feature_names_out()
    return [(str(terms[row.indices[i]]), round(float(contributions[i]), 4)) for i in order]
