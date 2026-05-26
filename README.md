# MLflow Multi-Version Model Demo

Train several classifier versions on the Iris dataset, register them in the **MLflow Model Registry**, promote the best one to **Production**, and explore everything in the **MLflow UI dashboard**.

## Quick start

```powershell
cd c:\Users\Admin\mlflow
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python train_models.py
python launch_dashboard.py
```

Open **http://127.0.0.1:5000** in your browser.

## What gets created

| Item | Description |
|------|-------------|
| `train_models.py` | Trains 5 model versions and logs each run |
| `launch_dashboard.py` | Starts MLflow UI on port 5000 |
| `predict.py` | Loads a registry version or Production stage |
| `mlruns/` | Local tracking store (experiments, metrics, artifacts) |
| `training_summary.json` | JSON summary after training |

## Model versions logged

1. **v1-logistic-baseline** — Logistic regression
2. **v2-rf-small** — Random forest (50 trees, depth 3)
3. **v3-rf-large** — Random forest (200 trees, depth 8)
4. **v4-svm-rbf** — SVM with RBF kernel
5. **v5-gbm-tuned** — Gradient boosting

All versions register under the model name **`IrisClassifier`**. The highest-accuracy run is promoted to **Production**.

## Dashboard navigation

1. **Experiments** → `iris-multi-version-demo` → compare runs (metrics, params, artifacts)
2. **Models** → `IrisClassifier` → see versions v1–v5, stages, lineage
3. Click a run → **Artifacts** → `model/` for the saved sklearn model

## Predict with a registered version

```powershell
python predict.py --version 3
python predict.py --stage Production
```

## Files

- `requirements.txt` — Python dependencies
- `train_models.py` — Training + registry + promotion
- `launch_dashboard.py` — MLflow UI
- `predict.py` — Inference helper
