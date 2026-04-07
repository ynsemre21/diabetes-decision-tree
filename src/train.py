import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree


def load_data(path: str = "data/diabetes.csv") -> pd.DataFrame:
    return pd.read_csv(path)


def train_model(df: pd.DataFrame, random_state: int = 42) -> dict:
    target_col = "Outcome"
    feature_cols = [c for c in df.columns if c != target_col]

    # In this dataset, some medical measurements contain 0 as invalid missing values.
    zero_as_missing_cols = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
    processed = df.copy()
    processed[zero_as_missing_cols] = processed[zero_as_missing_cols].replace(0, np.nan)

    x = processed[feature_cols]
    y = processed[target_col]

    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, random_state=random_state, stratify=y
    )

    pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("classifier", DecisionTreeClassifier(max_depth=4, random_state=random_state)),
        ]
    )
    pipeline.fit(x_train, y_train)
    preds = pipeline.predict(x_test)

    metrics = {
        "accuracy": round(float(accuracy_score(y_test, preds)), 4),
        "f1_macro": round(float(f1_score(y_test, preds, average="macro")), 4),
        "confusion_matrix": confusion_matrix(y_test, preds).tolist(),
        "classification_report": classification_report(y_test, preds, output_dict=True),
    }

    return {
        "pipeline": pipeline,
        "x_test": x_test,
        "y_test": y_test,
        "preds": preds,
        "metrics": metrics,
        "feature_cols": feature_cols,
    }


def save_artifacts(result: dict, out_dir: str = "artifacts") -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    (out / "metrics.json").write_text(
        json.dumps(result["metrics"], indent=2, ensure_ascii=False), encoding="utf-8"
    )

    classifier = result["pipeline"].named_steps["classifier"]
    tree_text = export_text(classifier, feature_names=result["feature_cols"])
    (out / "tree_rules.txt").write_text(tree_text, encoding="utf-8")

    plt.figure(figsize=(18, 8))
    plot_tree(
        classifier,
        feature_names=result["feature_cols"],
        class_names=["No Diabetes", "Diabetes"],
        filled=True,
        rounded=True,
        fontsize=8,
    )
    plt.tight_layout()
    plt.savefig(out / "decision_tree.png", dpi=200)
    plt.close()


def main() -> None:
    df = load_data()
    result = train_model(df)
    save_artifacts(result)
    print("Training completed.")
    print(f"Accuracy: {result['metrics']['accuracy']}")
    print(f"F1 (macro): {result['metrics']['f1_macro']}")


if __name__ == "__main__":
    main()
