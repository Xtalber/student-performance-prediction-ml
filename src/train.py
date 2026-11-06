"""Model training and evaluation for tabular regression."""
from pathlib import Path
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline


def train_and_evaluate(X_train, X_test, y_train, y_test, preprocessor, models_dir: Path, figures_dir: Path) -> dict:
    models_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    candidates = {
        "Ridge": Ridge(alpha=1.0),
        "RandomForest": RandomForestRegressor(n_estimators=120, random_state=42, n_jobs=-1),
        "HistGradientBoosting": HistGradientBoostingRegressor(random_state=42),
    }

    results = {}
    best_name = None
    best_r2 = -np.inf
    best_pipeline = None
    best_preds = None

    for name, est in candidates.items():
        pipe = Pipeline([("preprocessor", preprocessor), ("model", est)])
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)
        rmse = float(np.sqrt(mean_squared_error(y_test, preds)))
        mae = float(mean_absolute_error(y_test, preds))
        r2 = float(r2_score(y_test, preds))
        results[name] = {"rmse": round(rmse, 4), "mae": round(mae, 4), "r2": round(r2, 4)}
        if r2 > best_r2:
            best_r2 = r2
            best_name = name
            best_pipeline = pipe
            best_preds = preds

    joblib.dump(best_pipeline, models_dir / "best_model.joblib")

    # Figure 1: Model R2 Comparison
    fig, ax = plt.subplots(figsize=(7, 4.5))
    names = list(results.keys())
    scores = [results[n]["r2"] for n in names]
    ax.bar(names, scores, color=["#64748b", "#0ea5e9", "#2563eb"])
    ax.set_ylabel("R2 Score")
    ax.set_title("Regression Model Comparison (Test R2)")
    fig.tight_layout()
    fig.savefig(figures_dir / "model_comparison.png", dpi=150)
    plt.close(fig)

    # Figure 2: Actual vs Predicted
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    ax.scatter(y_test, best_preds, alpha=0.45, color="#2563eb", edgecolors="none")
    lims = [min(float(y_test.min()), float(best_preds.min())), max(float(y_test.max()), float(best_preds.max()))]
    ax.plot(lims, lims, "r--", linewidth=1.5)
    ax.set_xlabel("Actual")
    ax.set_ylabel("Predicted")
    ax.set_title(f"Actual vs Predicted ({best_name})")
    fig.tight_layout()
    fig.savefig(figures_dir / "actual_vs_predicted.png", dpi=150)
    plt.close(fig)

    return {"best_model": best_name, "models": results}
