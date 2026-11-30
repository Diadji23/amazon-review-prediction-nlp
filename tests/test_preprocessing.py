import pytest

from review_sentiment.preprocessing import clean_text


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("This is AMAZING!!!", "this is amazing"),
        ("Great.<br /><br />Would buy again", "great would buy again"),
        ("see http://example.com and www.shop.com now", "see and now"),
        ("I didn't like it", "i did not like it"),
        ("It doesn’t work", "it does not work"),  # typographic apostrophe
        ("Salt &amp; pepper", "salt pepper"),
        ("  lots   of\n\twhitespace ", "lots of whitespace"),
        ("5 stars", "5 stars"),
        ("", ""),
    ],
)
def test_clean_text(raw, expected):
    assert clean_text(raw) == expected


def test_clean_text_keeps_sentiment_stopwords():
    # Generic stopword lists drop "not"/"no"; they flip the meaning of a review.
    assert clean_text("Not good, no flavor") == "not good no flavor"


@pytest.mark.parametrize("value", [None, float("nan"), 42])
def test_clean_text_non_string_returns_empty(value):
    assert clean_text(value) == ""
