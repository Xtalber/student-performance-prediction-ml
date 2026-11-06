"""Exploratory Data Analysis for tabular regression."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd


def run_eda(df: pd.DataFrame, target_col: str, figures_dir: Path) -> dict:
    figures_dir.mkdir(parents=True, exist_ok=True)
    numeric_cols = [c for c in df.select_dtypes(include="number").columns if c != target_col]

    # Figure 1: Target distribution
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.histplot(df[target_col].dropna(), bins=30, kde=True, ax=ax, color="#2563eb")
    ax.set_title(f"Target Distribution: {target_col}")
    ax.set_xlabel(target_col)
    fig.tight_layout()
    fig.savefig(figures_dir / "eda_target_distribution.png", dpi=150)
    plt.close(fig)

    # Figure 2: Correlation heatmap (top numeric features)
    top_cols = numeric_cols[:10] + [target_col]
    corr = df[top_cols].corr(numeric_only=True)
    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(corr, annot=len(top_cols) <= 11, fmt=".2f", cmap="coolwarm", ax=ax)
    ax.set_title("Feature Correlation Matrix")
    fig.tight_layout()
    fig.savefig(figures_dir / "eda_correlation_heatmap.png", dpi=150)
    plt.close(fig)

    return {
        "n_rows": int(df.shape[0]),
        "n_cols": int(df.shape[1]),
        "missing_values": int(df.isna().sum().sum()),
        "target_mean": float(df[target_col].mean()),
        "target_std": float(df[target_col].std()),
    }
