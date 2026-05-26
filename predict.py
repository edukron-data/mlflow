"""
Load a registered model version from MLflow and run predictions.

Examples:
    python predict.py --version 3
    python predict.py --stage Production
"""

from __future__ import annotations

import argparse
from pathlib import Path

import mlflow
import pandas as pd
from sklearn.datasets import load_iris

REGISTERED_MODEL_NAME = "IrisClassifier"
MLRUNS = Path(__file__).resolve().parent / "mlruns"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Score with a registered MLflow model")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--version", type=int, help="Model registry version number")
    group.add_argument(
        "--stage",
        choices=["Production", "Staging", "Archived", "None"],
        help="Model registry stage",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    mlflow.set_tracking_uri(MLRUNS.as_uri())

    if args.version is not None:
        uri = f"models:/{REGISTERED_MODEL_NAME}/{args.version}"
    else:
        uri = f"models:/{REGISTERED_MODEL_NAME}/{args.stage}"

    model = mlflow.sklearn.load_model(uri)
    iris = load_iris()
    sample = pd.DataFrame(iris.data[:5], columns=iris.feature_names)
    preds = model.predict(sample)

    print(f"Loaded: {uri}")
    print("Sample predictions:")
    for i, pred in enumerate(preds):
        print(f"  row {i}: class={pred} ({iris.target_names[pred]})")


if __name__ == "__main__":
    main()
