"""Exploratory data analysis: summary statistics and figures saved to figures/."""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from preprocess import load_raw, clean, engineer_features

os.makedirs("figures", exist_ok=True)
sns.set_theme(style="whitegrid", palette="Set2")


def save(name):
    plt.tight_layout()
    plt.savefig(f"figures/{name}.png", dpi=150)
    plt.close()


raw = load_raw()
print("Shape:", raw.shape)
print(raw.dtypes)
print("Blank TotalCharges:", (raw["TotalCharges"].str.strip() == "").sum())
print("Duplicate IDs:", raw["customerID"].duplicated().sum())

df = engineer_features(clean(raw))
print("\nClass distribution:\n", df["Churn"].value_counts(normalize=True).round(4))
print("\nNumeric summary:\n", df[["tenure", "MonthlyCharges", "TotalCharges"]].describe().round(2))

# 1. Class balance
ax = sns.countplot(x=df["Churn"].map({0: "No", 1: "Yes"}))
for p in ax.patches:
    ax.annotate(f"{p.get_height()} ({p.get_height() / len(df):.1%})",
                (p.get_x() + p.get_width() / 2, p.get_height()), ha="center", va="bottom")
ax.set(title="Churn class distribution", xlabel="Churn", ylabel="Customers")
save("01_class_distribution")

# 2. Numeric distributions by churn
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for ax, col in zip(axes, ["tenure", "MonthlyCharges", "TotalCharges"]):
    sns.kdeplot(data=df, x=col, hue="Churn", common_norm=False, fill=True, ax=ax)
    ax.set_title(f"{col} by churn")
save("02_numeric_kde")

# 3. Churn rate by key categorical attributes
cats = ["Contract", "InternetService", "PaymentMethod", "TenureGroup", "TechSupport", "OnlineSecurity",
        "PaperlessBilling", "SeniorCitizen", "HasFamily"]
fig, axes = plt.subplots(3, 3, figsize=(16, 12))
for ax, col in zip(axes.flat, cats):
    rate = df.groupby(col)["Churn"].mean().sort_values(ascending=False)
    sns.barplot(x=rate.index, y=rate.values, ax=ax)
    ax.set(title=f"Churn rate by {col}", ylabel="Churn rate", xlabel="")
    ax.tick_params(axis="x", rotation=20)
    print(f"\nChurn rate by {col}:\n", rate.round(3))
save("03_churn_rate_categorical")

# 4. Correlation heatmap (numeric + target)
num = df[["tenure", "MonthlyCharges", "TotalCharges", "NumServices", "AvgMonthlySpend", "ChargeIncrease", "Churn"]]
plt.figure(figsize=(8, 6))
sns.heatmap(num.corr(), annot=True, fmt=".2f", cmap="coolwarm", center=0)
plt.title("Correlation matrix (numeric features)")
save("04_correlation")
print("\nCorrelation with churn:\n", num.corr()["Churn"].round(3))

# 5. Tenure vs monthly charges scatter
plt.figure(figsize=(8, 5))
sns.scatterplot(data=df, x="tenure", y="MonthlyCharges", hue="Churn", alpha=0.5, s=12)
plt.title("Tenure vs monthly charges")
save("05_tenure_vs_charges")

# 6. Boxplots for outlier check
fig, axes = plt.subplots(1, 3, figsize=(14, 4))
for ax, col in zip(axes, ["tenure", "MonthlyCharges", "TotalCharges"]):
    sns.boxplot(data=df, x="Churn", y=col, ax=ax)
save("06_boxplots")
