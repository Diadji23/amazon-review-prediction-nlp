import pandas as pd
import pytest

from review_sentiment.data import prepare_dataset, score_to_label, split_dataset


@pytest.mark.parametrize(("score", "label"), [(1, 0), (2, 0), (3, None), (4, 1), (5, 1)])
def test_score_to_label(score, label):
    assert score_to_label(score) == label


def test_prepare_dataset_drops_neutral_duplicates_and_conflicts():
    df = pd.DataFrame(
        {
            "Text": ["good", "good", "bad", "meh", "mixed", "mixed", None],
            "Score": [5, 4, 1, 3, 5, 1, 5],
        }
    )
    out, report = prepare_dataset(df)

    assert sorted(out["Text"]) == ["bad", "good"]
    assert report.neutral_removed == 1
    assert report.duplicates_removed == 1
    assert report.conflicting_removed == 2
    assert report.final_rows == 2
    assert set(out.columns) == {"Text", "label"}


def test_split_has_no_overlap_and_keeps_class_balance(reviews_df):
    df, _ = prepare_dataset(reviews_df)
    s = split_dataset(df, val_size=0.2, test_size=0.2)

    train, val, test = set(s.X_train), set(s.X_val), set(s.X_test)
    assert not (train & val) and not (train & test) and not (val & test)
    assert len(train) + len(val) + len(test) == len(df)
    for y in (s.y_train, s.y_val, s.y_test):
        assert y.mean() == pytest.approx(df["label"].mean(), abs=0.05)
