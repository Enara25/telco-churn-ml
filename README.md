# Telco Customer Churn Prediction (CM2604 Machine Learning Coursework)

Binary classification of customer churn on the IBM Telco Customer Churn dataset (7,043 customers, 21 attributes)
using K-Nearest Neighbours, Logistic Regression and Random Forest.

## Structure
- `data/Telco-Customer-Churn.csv` – dataset (same file as the Kaggle "Telco Customer Churn" corpus)
- `src/preprocess.py` – cleaning and feature engineering
- `src/eda.py` – exploratory data analysis, figures saved to `figures/`
- `src/train.py` – baseline and tuned models, evaluation, fairness audit; outputs in `results/`

## Run in Google Colab
Open `CM2604_Telco_Churn.ipynb` in Colab and choose Runtime > Run all (the dataset downloads automatically).

## Run locally
```bash
pip install -r requirements.txt
PYTHONPATH=src python src/eda.py
PYTHONPATH=src python src/train.py
```

## Results (test set, 1,409 customers)
| Model | Setting | Recall | F1 | ROC-AUC |
|---|---|---|---|---|
| KNN | Baseline | 0.532 | 0.552 | 0.779 |
| Logistic Regression | Baseline | 0.521 | 0.580 | 0.842 |
| Random Forest | Baseline | 0.508 | 0.557 | 0.827 |
| KNN | Tuned (SMOTE) | 0.842 | 0.618 | 0.832 |
| Logistic Regression | Tuned (balanced) | 0.802 | 0.630 | 0.839 |
| Random Forest | Tuned (balanced) | 0.778 | **0.639** | **0.844** |

Best model: tuned Random Forest. Full metrics in `results/test_results.csv`; fairness audit in `results/fairness.csv`.
