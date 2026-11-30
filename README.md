# Amazon Review Sentiment — explainable NLP model + REST API

[![CI](https://github.com/Diadji23/amazon-review-prediction-nlp/actions/workflows/ci.yml/badge.svg)](https://github.com/Diadji23/amazon-review-prediction-nlp/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.7-orange)
![FastAPI](https://img.shields.io/badge/FastAPI-0.120-009688)
[![License: MIT](https://img.shields.io/badge/license-MIT-lightgrey)](LICENSE)

Classifies English product reviews as **positive** or **negative**, returns a calibrated
confidence and **explains which words drove the decision**. Trained on 364k de-duplicated
Amazon Fine Food reviews, served by a tested FastAPI service, shipped as a Docker image.

<p align="center"><img src="docs/demo.png" alt="Browser demo: a review is classified as negative and the words 'not worth' and 'stale' are highlighted as the main reasons" width="720"></p>

## Results

Held-out test set of **36,384 reviews**, never used for training or model selection.

| | Majority-class baseline | **Selected model** |
|---|---:|---:|
| Accuracy | 0.843 | **0.943** |
| Balanced accuracy | 0.500 | **0.920** |
| Macro-F1 | 0.457 | **0.897** |
| ROC-AUC | — | **0.978** |
| Recall on negative reviews | 0.000 | **0.887** |
| Precision on negative reviews | — | **0.778** |

Model: TF-IDF (word 1–2-grams, 100,000 features) + logistic regression
(C = 8, balanced class weights). Median latency **1.1 ms** per review on a laptop CPU.

<p align="center">
  <img src="reports/figures/confusion_matrix.png" alt="Confusion matrix on the test set" width="360">
  <img src="reports/figures/model_comparison.png" alt="Validation macro-F1 of each model family" width="460">
</p>

> **Why not just report accuracy?** 84% of reviews are positive, so a model that always answers
> "positive" already reaches 0.84 accuracy while never detecting an unhappy customer. Models are
> therefore selected on **macro-F1** and the negative-class recall is reported explicitly.

Compared with the first version of this project (same model family, duplicates kept, no class
weighting), accuracy is similar but now honest, and **unhappy customers are detected far more
often: negative-class recall rose from 0.76 to 0.89**.

## What the model learned

The model is linear, so every prediction decomposes exactly into per-word contributions,
with no LIME/SHAP approximation needed. The API returns them with each prediction.

<p align="center"><img src="reports/figures/top_terms.png" alt="Most influential words and bigrams" width="620"></p>

Bigrams are what make the model work on real reviews:

- **negation**: *not worth* and *not recommend* are among the strongest negative signals, while
  *not too* ("not too sweet") and *not disappointed* are positive;
- **contrast**: *nice but* is negative even though *nice* alone is positive (see the demo above);
- *be disappointed* is positive because it almost always appears as "you won't be disappointed".

A unigram model, or a pipeline that removes stopwords such as *not*, cannot learn any of this.

**Error analysis** ([`reports/error_analysis.md`](reports/error_analysis.md)): most of the model's
*most confident* mistakes are actually **label noise**, with texts that are clearly enthusiastic but rated
1–2 ★ (or complaints rated 4–5 ★). The genuine failures are mixed reviews ("I love this salt.
However, I received the wrong grind…") and hedged opinions ("just O.K.", "not that bad").

## Methodology

1. **Exploration**, [`notebooks/01_exploratory_analysis.ipynb`](notebooks/01_exploratory_analysis.ipynb)
2. **Labelling**: 1–2 ★ → negative, 4–5 ★ → positive; the 42,640 three-star reviews are ambiguous and dropped.
3. **De-duplication**: the raw dump lists the same review once per product variant, so
   **31% of rows (161,966) are exact copies**. With a random split, about 40% of the test reviews
   were already seen in training, which inflated macro-F1 by ~4 points (measured in the
   notebook, section 6). Each text is kept once.
4. **Cleaning** ([`preprocessing.py`](src/review_sentiment/preprocessing.py)): strips HTML (24% of
   reviews contain `<br />`) and URLs, expands `n't` → `not`, and keeps stopwords. The function is
   embedded in the serialized pipeline, so training and serving cannot drift apart.
5. **Split**: stratified 80 / 10 / 10 train / validation / test.
6. **Model selection** on validation macro-F1 over a majority baseline, Complement Naive Bayes,
   logistic regression and a linear SVM, each with a small regularisation grid
   ([`reports/model_comparison.csv`](reports/model_comparison.csv)). Logistic regression (C = 8)
   wins (0.899, vs 0.898 for the SVM and 0.854 for Naive Bayes) and also provides the probabilities
   and coefficients the API needs for confidence scores and explanations.
7. **Single final evaluation** on the test set → [`reports/metrics.json`](reports/metrics.json).

## Quick start

```bash
git clone https://github.com/Diadji23/amazon-review-prediction-nlp.git
cd amazon-review-prediction-nlp
```

**Docker** (the trained model is included in the repo, no dataset download needed):

```bash
docker compose up --build
# open http://localhost:8000 for the demo, http://localhost:8000/docs for the API
```

**Local Python (3.11+)**

```bash
python -m venv .venv && source .venv/bin/activate
make install        # pip install -r requirements-dev.txt && pip install -e .
make serve          # uvicorn review_sentiment.api:app --reload
make test           # 42 tests, ~98% coverage
```

**Retrain from scratch**: download `Reviews.csv` from
[Kaggle](https://www.kaggle.com/datasets/snap/amazon-fine-food-reviews) into `data/`, then:

```bash
make train          # ~6 min on 8 CPU cores; regenerates models/ and reports/
```

## API

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/predict` | One review → sentiment, confidence, explanation |
| `POST` | `/predict/batch` | Up to 100 reviews in one vectorised call |
| `GET` | `/model` | Model card: parameters, dataset sizes, test metrics |
| `GET` | `/health` | Readiness probe (503 until the model is loaded) |
| `GET` | `/` · `/docs` | Browser demo · interactive OpenAPI docs |

```bash
curl -s -X POST localhost:8000/predict -H 'Content-Type: application/json' \
     -d '{"text": "The coffee tasted stale. Not worth the price."}'
```

```json
{
  "sentiment": "negative",
  "confidence": 1.0,
  "probability_positive": 0.0,
  "explanation": [
    {
      "term": "not worth",
      "weight": -5.8643
    },
    {
      "term": "stale",
      "weight": -3.1352
    },
    {
      "term": "not",
      "weight": -1.2701
    },
    {
      "term": "tasted",
      "weight": -0.7246
    },
    {
      "term": "worth",
      "weight": 0.704
    },
    {
      "term": "worth the",
      "weight": 0.4106
    }
  ]
}
```

Inputs are validated (1–5,000 characters, non-blank, ≤ 100 reviews per batch) and invalid
requests get a `422`.

## Project structure

```
├── src/review_sentiment/
│   ├── preprocessing.py   # text cleaning (shared by training and serving)
│   ├── data.py            # labelling, de-duplication, stratified splits
│   ├── modeling.py        # TF-IDF pipeline, candidate models, explanations
│   ├── evaluation.py      # metrics, figures, error analysis
│   ├── train.py           # CLI: python -m review_sentiment.train
│   ├── api.py             # FastAPI service
│   └── static/index.html  # browser demo
├── tests/                 # unit + API + end-to-end training tests (synthetic data)
├── notebooks/             # exploratory analysis
├── reports/               # metrics.json, model comparison, figures, error analysis
├── models/                # sentiment_pipeline.joblib (released model)
├── Dockerfile, docker-compose.yml
└── .github/workflows/ci.yml   # lint, tests on 3.11/3.12, Docker build + smoke test
```

## Limitations and next steps

- **Domain**: food products only, 1999–2012. Expect lower accuracy on other categories or recent slang.
- **Bag of n-grams**: no long-range context, so sarcasm and "good but…" reviews remain the main error source.
  A fine-tuned transformer (e.g. DistilBERT) would likely gain a few macro-F1 points at a much
  higher serving cost. That trade-off is the natural next experiment.
- **Binary only**: 3-star reviews are excluded; a third *neutral* class or star-rating regression is a possible extension.
- **No drift monitoring**: in production the score distribution would be tracked over time.

## Author

**Papa Diadji Boye**, engineering student at ENSIIE (Data Science & NLP).
[GitHub](https://github.com/Diadji23)

Licensed under the [MIT License](LICENSE).
