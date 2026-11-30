"""Loading, labelling, de-duplicating and splitting the review dataset."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

logger = logging.getLogger(__name__)

TEXT_COL = "Text"
SCORE_COL = "Score"
LABEL_COL = "label"
LABEL_NAMES = {0: "negative", 1: "positive"}


@dataclass(frozen=True)
class DatasetReport:
    """Bookkeeping of what each cleaning step removed, for the README / metrics file."""

    raw_rows: int
    neutral_removed: int
    duplicates_removed: int
    conflicting_removed: int
    final_rows: int
    positive_share: float

    def to_dict(self) -> dict:
        return self.__dict__.copy()


@dataclass(frozen=True)
class Splits:
    X_train: pd.Series
    X_val: pd.Series
    X_test: pd.Series
    y_train: pd.Series
    y_val: pd.Series
    y_test: pd.Series


def score_to_label(score: int) -> int | None:
    """Map a 1-5 star rating to a binary label; 3 stars is ambiguous and dropped."""
    if score <= 2:
        return 0
    if score >= 4:
        return 1
    return None


def prepare_dataset(df: pd.DataFrame) -> tuple[pd.DataFrame, DatasetReport]:
    """Turn raw reviews into a de-duplicated binary dataset.

    The Amazon Fine Food dump lists the same review once per product variant,
    so ~31% of non-neutral rows are exact copies. Keeping them lets identical
    texts land in both train and test and inflates every metric, so each text
    is kept once. The handful of texts that appear with both labels are dropped.
    """
    raw_rows = len(df)
    df = df[[TEXT_COL, SCORE_COL]].dropna()
    df = df.assign(**{LABEL_COL: df[SCORE_COL].map(score_to_label)})

    labelled = df.dropna(subset=[LABEL_COL])
    neutral_removed = len(df) - len(labelled)

    labels_per_text = labelled.groupby(TEXT_COL)[LABEL_COL].nunique()
    conflicting = labels_per_text[labels_per_text > 1].index
    consistent = labelled[~labelled[TEXT_COL].isin(conflicting)]
    deduped = consistent.drop_duplicates(subset=TEXT_COL)

    out = deduped[[TEXT_COL, LABEL_COL]].astype({LABEL_COL: int}).reset_index(drop=True)
    report = DatasetReport(
        raw_rows=raw_rows,
        neutral_removed=neutral_removed,
        duplicates_removed=len(consistent) - len(deduped),
        conflicting_removed=len(labelled) - len(consistent),
        final_rows=len(out),
        positive_share=round(float(out[LABEL_COL].mean()), 4),
    )
    logger.info("Dataset prepared: %s", report)
    return out, report


def load_dataset(path: str | Path) -> tuple[pd.DataFrame, DatasetReport]:
    """Read the Kaggle ``Reviews.csv`` file and prepare it."""
    df = pd.read_csv(path, usecols=[TEXT_COL, SCORE_COL])
    return prepare_dataset(df)


def split_dataset(
    df: pd.DataFrame,
    val_size: float = 0.1,
    test_size: float = 0.1,
    seed: int = 42,
) -> Splits:
    """Stratified train / validation / test split.

    Validation is used for model selection; the test set is touched once,
    for the final reported numbers.
    """
    X, y = df[TEXT_COL], df[LABEL_COL]
    X_rest, X_test, y_rest, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=seed
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_rest,
        y_rest,
        test_size=val_size / (1 - test_size),
        stratify=y_rest,
        random_state=seed,
    )
    return Splits(X_train, X_val, X_test, y_train, y_val, y_test)
