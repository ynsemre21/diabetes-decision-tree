from pathlib import Path

from src.train import load_data, save_artifacts, train_model


def test_training_outputs_metrics() -> None:
    df = load_data("data/diabetes.csv")
    result = train_model(df, random_state=42)
    assert 0.0 <= result["metrics"]["accuracy"] <= 1.0
    assert 0.0 <= result["metrics"]["f1_macro"] <= 1.0
    assert len(result["feature_cols"]) > 0


def test_save_artifacts(tmp_path: Path) -> None:
    df = load_data("data/diabetes.csv")
    result = train_model(df, random_state=42)
    save_artifacts(result, out_dir=str(tmp_path))
    assert (tmp_path / "metrics.json").exists()
    assert (tmp_path / "tree_rules.txt").exists()
    assert (tmp_path / "decision_tree.png").exists()
