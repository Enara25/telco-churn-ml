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

# Setting 2: tuned models with class-imbalance handling, optimised for F1 on the churn class
tuned_specs = {
    "KNN": (Pipeline([("prep", preprocessor()), ("smote", SMOTE(random_state=RANDOM_STATE)),
                      ("clf", KNeighborsClassifier())]),
            {"clf__n_neighbors": [5, 11, 21, 31, 51, 71, 101], "clf__weights": ["uniform", "distance"],
             "clf__p": [1, 2]}),
    "Logistic Regression": (Pipeline([("prep", preprocessor()),
                                      ("clf", LogisticRegression(max_iter=2000, class_weight="balanced",
                                                                 solver="liblinear"))]),
                            {"clf__C": [0.01, 0.03, 0.1, 0.3, 1, 3, 10], "clf__penalty": ["l1", "l2"]}),
    "Random Forest": (Pipeline([("prep", preprocessor(scale=False)),
                                ("clf", RandomForestClassifier(random_state=RANDOM_STATE, class_weight="balanced",
                                                               n_jobs=-1))]),
                      {"clf__n_estimators": [200, 400], "clf__max_depth": [6, 10, None],
                       "clf__min_samples_leaf": [1, 5, 10], "clf__max_features": ["sqrt", 0.3]}),
}


def evaluate(model, name, setting):
    proba = model.predict_proba(X_test)[:, 1]
    pred = (proba >= 0.5).astype(int)
    return {"Model": name, "Setting": setting,
            "Accuracy": accuracy_score(y_test, pred), "Precision": precision_score(y_test, pred),
            "Recall": recall_score(y_test, pred), "F1": f1_score(y_test, pred),
            "ROC-AUC": roc_auc_score(y_test, proba), "PR-AUC": average_precision_score(y_test, proba)}


rows, fitted, best_params, cv_scores = [], {}, {}, {}
for name, model in baseline.items():
    cv_scores[f"{name} (baseline)"] = cross_val_score(model, X_train, y_train, cv=cv, scoring="f1").mean()
    model.fit(X_train, y_train)
    rows.append(evaluate(model, name, "Baseline"))

for name, (pipe, grid) in tuned_specs.items():
    search = GridSearchCV(pipe, grid, scoring="f1", cv=cv, n_jobs=-1)
    search.fit(X_train, y_train)
    best_params[name] = {k.replace("clf__", ""): v for k, v in search.best_params_.items()}
    cv_scores[f"{name} (tuned)"] = search.best_score_
    fitted[name] = search.best_estimator_
    rows.append(evaluate(search.best_estimator_, name, "Tuned"))
    print(f"{name}: best params {best_params[name]}, CV F1 = {search.best_score_:.4f}")

results = pd.DataFrame(rows).round(4)
print("\nTest-set results:\n", results.to_string(index=False))
print("\nMean 5-fold CV F1:", {k: round(v, 4) for k, v in cv_scores.items()})
results.to_csv("results/test_results.csv", index=False)
json.dump({"best_params": best_params, "cv_f1": {k: float(v) for k, v in cv_scores.items()}}, open("results/tuning.json", "w"), indent=2, default=str)

# Confusion matrices for tuned models
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for ax, (name, model) in zip(axes, fitted.items()):
    cm = confusion_matrix(y_test, model.predict(X_test))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
                xticklabels=["No churn", "Churn"], yticklabels=["No churn", "Churn"])
    ax.set(title=f"{name} (tuned)", xlabel="Predicted", ylabel="Actual")
    print(f"{name} confusion matrix: {cm.tolist()}")
plt.tight_layout(); plt.savefig("figures/07_confusion_matrices.png", dpi=150); plt.close()

# ROC and precision-recall curves for tuned models
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
for name, model in fitted.items():
    RocCurveDisplay.from_estimator(model, X_test, y_test, name=name, ax=axes[0])
    PrecisionRecallDisplay.from_estimator(model, X_test, y_test, name=name, ax=axes[1])
axes[0].plot([0, 1], [0, 1], "k--", lw=1); axes[0].set_title("ROC curves (tuned)")
axes[1].axhline(y_test.mean(), color="k", ls="--", lw=1); axes[1].set_title("Precision-recall curves (tuned)")
plt.tight_layout(); plt.savefig("figures/08_roc_pr_curves.png", dpi=150); plt.close()

# Baseline vs tuned F1/recall comparison
melt = results.melt(id_vars=["Model", "Setting"], value_vars=["Recall", "F1", "ROC-AUC"])
g = sns.catplot(data=melt, x="Model", y="value", hue="Setting", col="variable", kind="bar", height=4)
g.set_axis_labels("", "Score"); g.set_titles("{col_name}")
plt.savefig("figures/09_baseline_vs_tuned.png", dpi=150); plt.close()

# Feature importance (Random Forest) and coefficients (Logistic Regression)
feat_names = fitted["Random Forest"].named_steps["prep"].get_feature_names_out()
imp = pd.Series(fitted["Random Forest"].named_steps["clf"].feature_importances_,
                index=[f.split("__")[1] for f in feat_names]).sort_values(ascending=False).head(15)
lr_names = fitted["Logistic Regression"].named_steps["prep"].get_feature_names_out()
coef = pd.Series(fitted["Logistic Regression"].named_steps["clf"].coef_[0],
                 index=[f.split("__")[1] for f in lr_names])
coef = coef.reindex(coef.abs().sort_values(ascending=False).index).head(15)
fig, axes = plt.subplots(1, 2, figsize=(15, 6))
sns.barplot(x=imp.values, y=imp.index, ax=axes[0], color="#66c2a5"); axes[0].set(title="Random Forest feature importance", ylabel="")
sns.barplot(x=coef.values, y=coef.index, ax=axes[1], palette=["#fc8d62" if v > 0 else "#8da0cb" for v in coef.values])
axes[1].set(title="Logistic Regression coefficients (+ = more churn)", ylabel="")
plt.tight_layout(); plt.savefig("figures/10_feature_importance.png", dpi=150); plt.close()
print("\nTop RF importances:\n", imp.round(4).head(10))
print("\nTop LR coefficients:\n", coef.round(3).head(10))

# Fairness check: recall and positive-prediction rate by sensitive group (best model by F1)
best_name = results[results.Setting == "Tuned"].sort_values("F1", ascending=False).iloc[0]["Model"]
pred = fitted[best_name].predict(X_test)
print(f"\nFairness audit for {best_name}:")
fair_rows = []
for attr in ["gender", "SeniorCitizen"]:
    for grp in X_test[attr].unique():
        m = (X_test[attr] == grp).values
        tn, fp, fn, tp = confusion_matrix(y_test[m], pred[m]).ravel()
        fair_rows.append({"Attribute": attr, "Group": grp, "n": int(m.sum()),
                          "Actual churn rate": y_test[m].mean(), "Predicted churn rate": pred[m].mean(),
                          "Recall": recall_score(y_test[m], pred[m]), "Precision": precision_score(y_test[m], pred[m]),
                          "False alarm rate (FPR)": fp / (fp + tn), "Missed churner rate (FNR)": fn / (fn + tp)})
fair = pd.DataFrame(fair_rows).round(3)
print(fair.to_string(index=False))
fair.to_csv("results/fairness.csv", index=False)
