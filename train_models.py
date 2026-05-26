"""
Train multiple model versions and register them in MLflow Model Registry.

Run:
    python train_models.py

Then open the dashboard:
    python launch_dashboard.py
"""

from __future__ import annotations

import json
from pathlib import Path

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from mlflow.models import infer_signature
from sklearn.datasets import load_iris
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

EXPERIMENT_NAME = "iris-multi-version-demo"
REGISTERED_MODEL_NAME = "IrisClassifier"
ARTIFACT_DIR = Path(__file__).resolve().parent / "mlruns"


def load_data(test_size: float = 0.25, random_state: int = 42):
    iris = load_iris()
    X = pd.DataFrame(iris.data, columns=iris.feature_names)
    y = pd.Series(iris.target, name="species")
    return train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )


def evaluate(model, X_test, y_test) -> dict[str, float]:
    preds = model.predict(X_test)
    return {
        "accuracy": float(accuracy_score(y_test, preds)),
        "precision_macro": float(precision_score(y_test, preds, average="macro")),
        "recall_macro": float(recall_score(y_test, preds, average="macro")),
        "f1_macro": float(f1_score(y_test, preds, average="macro")),
    }


def build_model_configs() -> list[dict]:
    """Each dict defines one model version (algorithm + hyperparameters)."""
    return [
        {
            "version_label": "v1-logistic-baseline",
            "model_type": "logistic_regression",
            "params": {"C": 1.0, "max_iter": 200},
            "estimator": Pipeline(
                [
                    ("scaler", StandardScaler()),
                    (
                        "clf",
                        LogisticRegression(C=1.0, max_iter=200, random_state=42),
                    ),
                ]
            ),
        },
        {
            "version_label": "v2-rf-small",
            "model_type": "random_forest",
            "params": {"n_estimators": 50, "max_depth": 3},
            "estimator": RandomForestClassifier(
                n_estimators=50, max_depth=3, random_state=42
            ),
        },
        {
            "version_label": "v3-rf-large",
            "model_type": "random_forest",
            "params": {"n_estimators": 200, "max_depth": 8},
            "estimator": RandomForestClassifier(
                n_estimators=200, max_depth=8, random_state=42
            ),
        },
        {
            "version_label": "v4-svm-rbf",
            "model_type": "svm",
            "params": {"C": 1.0, "kernel": "rbf", "gamma": "scale"},
            "estimator": Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("clf", SVC(C=1.0, kernel="rbf", gamma="scale", random_state=42)),
                ]
            ),
        },
        {
            "version_label": "v5-gbm-tuned",
            "model_type": "gradient_boosting",
            "params": {
                "n_estimators": 120,
                "learning_rate": 0.08,
                "max_depth": 3,
            },
            "estimator": GradientBoostingClassifier(
                n_estimators=120,
                learning_rate=0.08,
                max_depth=3,
                random_state=42,
            ),
        },
    ]


def train_all_versions() -> list[dict]:
    mlflow.set_tracking_uri(ARTIFACT_DIR.as_uri())
    mlflow.set_experiment(EXPERIMENT_NAME)

    X_train, X_test, y_train, y_test = load_data()
    signature = infer_signature(X_train, y_train)
    results: list[dict] = []

    for cfg in build_model_configs():
        model = cfg["estimator"]
        label = cfg["version_label"]

        with mlflow.start_run(run_name=label) as run:
            mlflow.set_tags(
                {
                    "version_label": label,
                    "model_family": cfg["model_type"],
                    "stage": "development",
                }
            )
            mlflow.log_params(cfg["params"])
            mlflow.log_param("model_type", cfg["model_type"])

            model.fit(X_train, y_train)
            metrics = evaluate(model, X_test, y_test)
            mlflow.log_metrics(metrics)

            # Confusion-style counts as simple artifact
            preds = model.predict(X_test)
            report = pd.DataFrame(
                {
                    "y_true": y_test.values,
                    "y_pred": preds,
                }
            )
            report_path = Path("predictions_sample.csv")
            report.head(50).to_csv(report_path, index=False)
            mlflow.log_artifact(str(report_path))
            report_path.unlink(missing_ok=True)

            model_info = mlflow.sklearn.log_model(
                sk_model=model,
                name="model",
                registered_model_name=REGISTERED_MODEL_NAME,
                signature=signature,
                input_example=X_train.head(3),
            )

            results.append(
                {
                    "run_id": run.info.run_id,
                    "version_label": label,
                    "model_version": model_info.registered_model_version,
                    "metrics": metrics,
                }
            )
            print(
                f"[OK] {label} -> run={run.info.run_id[:8]}... "
                f"registry_version={model_info.registered_model_version} "
                f"accuracy={metrics['accuracy']:.4f}"
            )

    return results


def promote_best_version(results: list[dict]) -> str | None:
    """Move the highest-accuracy version to Production in Model Registry."""
    if not results:
        return None

    best = max(results, key=lambda r: r["metrics"]["accuracy"])
    version = best["model_version"]
    if version is None:
        return None

    client = mlflow.MlflowClient()
    client.transition_model_version_stage(
        name=REGISTERED_MODEL_NAME,
        version=int(version),
        stage="Production",
        archive_existing_versions=True,
    )
    print(
        f"\n[Production] Promoted {best['version_label']} "
        f"(registry v{version}, accuracy={best['metrics']['accuracy']:.4f})"
    )
    return str(version)


def write_summary(results: list[dict], production_version: str | None) -> None:
    summary = {
        "experiment": EXPERIMENT_NAME,
        "registered_model": REGISTERED_MODEL_NAME,
        "tracking_uri": mlflow.get_tracking_uri(),
        "production_version": production_version,
        "runs": results,
    }
    out = Path(__file__).resolve().parent / "training_summary.json"
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSummary written to {out}")


def main() -> None:
    print(f"Tracking URI: {ARTIFACT_DIR.as_uri()}\n")
    results = train_all_versions()
    production_version = promote_best_version(results)
    write_summary(results, production_version)
    print("\nDone. Start the dashboard with:  python launch_dashboard.py")


if __name__ == "__main__":
    main()
