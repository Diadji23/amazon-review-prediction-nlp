"""Metrics, report figures and error analysis."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline

from review_sentiment.data import LABEL_NAMES

# Reference palette (validated, see README "Figures"): blue = positive, red = negative.
BLUE = "#257de0"
RED = "#ec4647"
TEXT = "#191919"
TEXT_MUTED = "#666666"
GRID = "#e6e6e6"


def compute_metrics(y_true, y_pred, scores=None) -> dict:
    """Headline + per-class metrics.

    Accuracy alone is misleading at 84% positives (a constant predictor gets 0.84),
    so macro-F1 and negative-class recall are the numbers that drive selection.
    """
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=[0, 1], zero_division=0
    )
    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "f1_macro": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "per_class": {
            LABEL_NAMES[i]: {
                "precision": precision[i],
                "recall": recall[i],
                "f1": f1[i],
                "support": int(support[i]),
            }
            for i in (0, 1)
        },
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist(),
    }
    if scores is not None and len(np.unique(y_true)) == 2:
        metrics["roc_auc"] = roc_auc_score(y_true, scores)
        # Average precision of the minority (negative) class: lower score = more negative.
        metrics["negative_class_avg_precision"] = average_precision_score(
            1 - np.asarray(y_true), -np.asarray(scores)
        )
    return _round(metrics)


def _round(obj, ndigits: int = 4):
    if isinstance(obj, dict):
        return {k: _round(v, ndigits) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_round(v, ndigits) for v in obj]
    if isinstance(obj, (float, np.floating)):
        return round(float(obj), ndigits)
    if isinstance(obj, np.integer):
        return int(obj)
    return obj


def top_terms(pipeline: Pipeline, k: int = 15) -> dict[str, list[tuple[str, float]]]:
    """Most influential n-grams for each class according to the linear model."""
    terms = pipeline.named_steps["tfidf"].get_feature_names_out()
    coef = pipeline.named_steps["clf"].coef_[0]
    order = np.argsort(coef)
    return {
        "negative": [(str(terms[i]), round(float(coef[i]), 3)) for i in order[:k]],
        "positive": [(str(terms[i]), round(float(coef[i]), 3)) for i in order[::-1][:k]],
    }


def error_examples(texts: pd.Series, y_true, proba_pos, n: int = 8) -> dict[str, pd.DataFrame]:
    """Most confident mistakes in each direction, for qualitative analysis."""
    df = pd.DataFrame(
        {"text": texts.to_numpy(), "true": np.asarray(y_true), "p_positive": np.asarray(proba_pos)}
    )
    df["pred"] = (df["p_positive"] >= 0.5).astype(int)
    wrong = df[df["true"] != df["pred"]]
    false_pos = wrong[wrong["true"] == 0].sort_values("p_positive", ascending=False).head(n)
    false_neg = wrong[wrong["true"] == 1].sort_values("p_positive").head(n)
    return {"false_positive": false_pos, "false_negative": false_neg}


# --------------------------------------------------------------------------- figures


def _style(ax) -> None:
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=TEXT_MUTED, length=0)
    ax.xaxis.label.set_color(TEXT_MUTED)
    ax.title.set_color(TEXT)


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "figure.dpi": 150,
            "savefig.bbox": "tight",
            "font.family": "DejaVu Sans",
        }
    )
    return plt


def plot_model_comparison(results: pd.DataFrame, path: Path) -> None:
    """Horizontal bars of validation macro-F1, best configuration per model family."""
    plt = _plt()
    best = results.sort_values("val_f1_macro").groupby("model").tail(1)
    best = best.sort_values("val_f1_macro")
    fig, ax = plt.subplots(figsize=(7, 0.55 * len(best) + 1.0))
    bars = ax.barh(best["model"], best["val_f1_macro"], color=BLUE, height=0.55)
    for bar, value in zip(bars, best["val_f1_macro"], strict=True):
        ax.text(
            value + 0.01,
            bar.get_y() + bar.get_height() / 2,
            f"{value:.3f}",
            va="center",
            color=TEXT,
            fontsize=9,
        )
    ax.set_xlim(0, 1.05)
    ax.set_xlabel("Macro-F1 on validation set (higher is better)")
    ax.set_title("Model comparison")
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    _style(ax)
    fig.savefig(path)
    plt.close(fig)


def plot_confusion_matrix(cm: list[list[int]], path: Path) -> None:
    """Row-normalised confusion matrix (recall per true class) with raw counts."""
    plt = _plt()
    from matplotlib.colors import LinearSegmentedColormap

    cm_arr = np.asarray(cm)
    norm = cm_arr / cm_arr.sum(axis=1, keepdims=True)
    cmap = LinearSegmentedColormap.from_list("blue", ["#f4f8fe", "#84b9f3", "#1757ac"])
    fig, ax = plt.subplots(figsize=(4.6, 3.9))
    ax.imshow(norm, cmap=cmap, vmin=0, vmax=1)
    labels = [LABEL_NAMES[0].capitalize(), LABEL_NAMES[1].capitalize()]
    for i in range(2):
        for j in range(2):
            color = "white" if norm[i, j] > 0.55 else TEXT
            ax.text(
                j,
                i,
                f"{norm[i, j]:.1%}\n{cm_arr[i, j]:,}",
                ha="center",
                va="center",
                color=color,
                fontsize=10,
            )
    ax.set_xticks([0, 1], labels)
    ax.set_yticks([0, 1], labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual", color=TEXT_MUTED)
    ax.set_title("Confusion matrix (test set)")
    ax.spines[:].set_visible(False)
    ax.tick_params(colors=TEXT_MUTED, length=0)
    ax.xaxis.label.set_color(TEXT_MUTED)
    fig.savefig(path)
    plt.close(fig)


def plot_top_terms(terms: dict[str, list[tuple[str, float]]], path: Path, k: int = 12) -> None:
    """Diverging bar chart of the strongest negative and positive n-grams."""
    plt = _plt()
    neg = terms["negative"][:k]
    pos = terms["positive"][:k]
    words = [w for w, _ in neg][::-1] + [w for w, _ in pos]
    weights = [c for _, c in neg][::-1] + [c for _, c in pos]
    # Sort so the most negative sits at the bottom, the most positive at the top.
    order = np.argsort(weights)
    words = [words[i] for i in order]
    weights = [weights[i] for i in order]
    colors = [RED if w < 0 else BLUE for w in weights]
    fig, ax = plt.subplots(figsize=(7, 0.28 * len(words) + 1.2))
    ax.barh(words, weights, color=colors, height=0.7)
    ax.axvline(0, color=TEXT_MUTED, linewidth=0.8)
    ax.set_xlabel("Logistic regression coefficient  (← negative · positive →)")
    ax.set_title("Most influential words and bigrams")
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    _style(ax)
    ax.tick_params(axis="y", labelsize=9, labelcolor=TEXT)
    fig.savefig(path)
    plt.close(fig)
