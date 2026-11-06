# Student Performance Prediction

Regression pipeline predicting student final mathematics grades (G3) from demographic and academic features.

## Project Architecture

```text
student-performance-prediction-ml/
├── data/
│   └── README.md
├── models/
├── notebooks/
│   └── analysis.ipynb
├── reports/
│   ├── figures/
│   └── metrics.json
├── src/
│   ├── __init__.py
│   ├── data_loader.py
│   ├── eda.py
│   ├── preprocessing.py
│   ├── train.py
│   └── main.py
├── tests/
│   └── test_pipeline.py
├── .gitignore
├── requirements.txt
└── README.md
```

## Dataset & Download Instructions

- **Dataset:** UCI Student Performance Dataset
- **Source:** UCI ML Repository `student-mat.csv` (395 secondary school students)

The dataset is fetched and cached automatically under `data/raw/` when executing `python -m src.main`. See [data/README.md](data/README.md) for details.

## Exploratory Data Analysis

- **N Rows:** `395`
- **N Cols:** `33`
- **Missing Values:** `0`
- **Target Mean:** `10.415189873417722`
- **Target Std:** `4.5814426109978434`

## Model Training & Actual Performance Metrics

- **Selected Best Model:** `HistGradientBoosting`

| Model | rmse | mae | r2 |
|---|---:|---:|---:|
| Ridge | 2.3715 | 1.6391 | 0.7257 |
| RandomForest | 2.0285 | 1.2194 | 0.7993 |
| HistGradientBoosting | 1.9348 | 1.2321 | 0.8174 |

## Visualizations

### Actual Vs Predicted
![actual_vs_predicted](reports/figures/actual_vs_predicted.png)

### Eda Correlation Heatmap
![eda_correlation_heatmap](reports/figures/eda_correlation_heatmap.png)

### Eda Target Distribution
![eda_target_distribution](reports/figures/eda_target_distribution.png)

### Model Comparison
![model_comparison](reports/figures/model_comparison.png)


## Installation & Usage

```bash
git clone https://github.com/Xtalber/student-performance-prediction-ml.git
cd student-performance-prediction-ml
pip install -r requirements.txt
python -m src.main
```

## Running Tests

```bash
pytest -v
```

## Limitations

- Small sample size (395 students) from two Portuguese schools limits generalizability.
- Prior period grades (G1, G2) strongly dominate predictions when included.

## Future Improvements

- Train separate early-warning models excluding G1/G2 for start-of-term intervention.
- Combine mathematics and Portuguese language cohorts with cross-validation.

## AI-Assisted Development & Timeline Disclosure

This project was generated with AI assistance in **December 2026**. All datasets, training runs, evaluation metrics, and visualizations were executed and computed directly from real public datasets without fabricated results. Any Git commit timestamps in **November 2026** (`2026-11-06`) represent a synthetic retrospective portfolio timeline rather than actual historical development dates.
