import json

from review_sentiment.modeling import load_model
from review_sentiment.train import main


def test_training_cli_end_to_end(tmp_path, raw_csv):
    model_path = tmp_path / "model.joblib"
    reports = tmp_path / "reports"

    main(
        [
            "--data",
            raw_csv,
            "--model-path",
            str(model_path),
            "--reports-dir",
            str(reports),
            "--max-features",
            "500",
        ]
    )

    metrics = json.loads((reports / "metrics.json").read_text())
    # 60 + 60 unique reviews; the neutral row and the duplicate are removed.
    assert metrics["dataset"]["final_rows"] == 120
    assert metrics["dataset"]["neutral_removed"] == 1
    assert metrics["dataset"]["duplicates_removed"] == 1
    assert metrics["model"]["name"] != "Majority class"
    assert metrics["test"]["f1_macro"] >= metrics["baseline_majority_class_test"]["f1_macro"]

    for fig in ("model_comparison.png", "confusion_matrix.png", "top_terms.png"):
        assert (reports / "figures" / fig).stat().st_size > 0
    assert (reports / "error_analysis.md").exists()
    assert (reports / "model_comparison.csv").exists()

    model = load_model(model_path)
    assert model.predict_proba(["great taste"]).shape == (1, 2)
