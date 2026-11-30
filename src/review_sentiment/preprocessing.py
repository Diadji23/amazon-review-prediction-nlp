"""Text normalisation applied identically at training and inference time.

The cleaning function is plugged into the TF-IDF vectorizer as its
``preprocessor``, so the serialized pipeline carries it and the API can never
drift from what the model was trained on.
"""

from __future__ import annotations

import html
import re

_HTML_TAG = re.compile(r"<[^>]+>")
_URL = re.compile(r"(https?://\S+|www\.\S+)")
_NEGATION = re.compile(r"n['’]t\b")
_NON_ALNUM = re.compile(r"[^a-z0-9\s]")
_WHITESPACE = re.compile(r"\s+")


def clean_text(text: str) -> str:
    """Normalise a raw review into lowercase, space-separated tokens.

    Steps:
      1. unescape HTML entities and strip tags (24% of reviews contain ``<br />``),
      2. remove URLs,
      3. expand ``n't`` into `` not`` so negations survive as a token
         (``"didn't work"`` -> ``"did not work"``, which feeds the bigram ``not work``),
      4. drop punctuation and collapse whitespace.

    Stopwords are deliberately kept: words such as *not*, *no* or *but* carry
    sentiment and standard stopword lists remove them.

    >>> clean_text("I didn't like it.<br />Total waste: http://x.co")
    'i did not like it total waste'
    """
    if not isinstance(text, str):
        return ""
    text = html.unescape(text)
    text = _HTML_TAG.sub(" ", text)
    text = text.lower()
    text = _URL.sub(" ", text)
    text = _NEGATION.sub(" not", text)
    text = _NON_ALNUM.sub(" ", text)
    return _WHITESPACE.sub(" ", text).strip()
