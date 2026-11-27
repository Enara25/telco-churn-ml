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
