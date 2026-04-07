# Diabetes Decision Tree

This project trains a Decision Tree classifier on the Pima Indians Diabetes dataset and exports model insights as artifacts.

## What It Does

- Loads `data/diabetes.csv`
- Applies basic preprocessing (treats invalid zero values as missing in selected medical features)
- Trains a Decision Tree classifier
- Evaluates the model on a test set
- Exports:
  - `artifacts/metrics.json`
  - `artifacts/tree_rules.txt`
  - `artifacts/decision_tree.png`

## Tech Stack

- Python
- Pandas
- Scikit-learn
- Matplotlib
- Pytest + Ruff + GitHub Actions

## Setup

```bash
python -m venv .venv
```

Windows PowerShell:

```bash
.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
python -m pip install --upgrade pip
pip install -e .[dev]
```

## Train

```bash
py src/train.py
```

## Test & Lint

```bash
py -m pytest
py -m ruff check .
```

## Notes

- Target column is `Outcome`.
- Model hyperparameter currently uses `max_depth=4` for interpretability.
- You can tune hyperparameters and compare metrics in `artifacts/metrics.json`.

## License

MIT
