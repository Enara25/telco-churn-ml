"""Train, tune and evaluate KNN, Logistic Regression and Random Forest churn classifiers."""
import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
                             average_precision_score, confusion_matrix, RocCurveDisplay, PrecisionRecallDisplay)
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from preprocess import load_dataset, RANDOM_STATE

os.makedirs("figures", exist_ok=True)
os.makedirs("results", exist_ok=True)

X, y, numeric, categorical = load_dataset()
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)
print(f"Train {X_train.shape}, Test {X_test.shape}, churn rate train={y_train.mean():.3f} test={y_test.mean():.3f}")


def preprocessor(scale=True):
    num_step = StandardScaler() if scale else "passthrough"
    return ColumnTransformer([("num", num_step, numeric),
                              ("cat", OneHotEncoder(drop="if_binary", handle_unknown="ignore"), categorical)])


cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

# Setting 1: baseline models with default hyperparameters (no imbalance handling)
baseline = {
    "KNN": Pipeline([("prep", preprocessor()), ("clf", KNeighborsClassifier())]),
    "Logistic Regression": Pipeline([("prep", preprocessor()), ("clf", LogisticRegression(max_iter=1000))]),
    "Random Forest": Pipeline([("prep", preprocessor(scale=False)),
                               ("clf", RandomForestClassifier(random_state=RANDOM_STATE))]),
}

def evaluate(model, name, setting):
    proba = model.predict_proba(X_test)[:, 1]
    pred = (proba >= 0.5).astype(int)
    return {"Model": name, "Setting": setting,
            "Accuracy": accuracy_score(y_test, pred), "Precision": precision_score(y_test, pred),
            "Recall": recall_score(y_test, pred), "F1": f1_score(y_test, pred),
            "ROC-AUC": roc_auc_score(y_test, proba), "PR-AUC": average_precision_score(y_test, proba)}


rows = []
for name, model in baseline.items():
    model.fit(X_train, y_train)
    rows.append(evaluate(model, name, "Baseline"))

results = pd.DataFrame(rows).round(4)
print("\nBaseline test-set results:\n", results.to_string(index=False))
