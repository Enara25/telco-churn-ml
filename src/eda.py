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
