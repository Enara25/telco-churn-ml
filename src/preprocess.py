"""Data loading, cleaning and feature engineering for the Telco Customer Churn dataset."""
import numpy as np
import pandas as pd

DATA_PATH = "data/Telco-Customer-Churn.csv"
RANDOM_STATE = 42

SERVICE_COLS = ["PhoneService", "MultipleLines", "OnlineSecurity", "OnlineBackup",
                "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"]


def load_raw(path=DATA_PATH):
    return pd.read_csv(path)


def clean(df):
    df = df.copy()
    # TotalCharges is stored as text; 11 blanks belong to brand-new customers (tenure = 0)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"].str.strip(), errors="coerce")
    df.loc[df["TotalCharges"].isna() & (df["tenure"] == 0), "TotalCharges"] = 0.0
    df = df.drop_duplicates(subset="customerID").drop(columns="customerID")
    df["Churn"] = (df["Churn"] == "Yes").astype(int)
    df["SeniorCitizen"] = df["SeniorCitizen"].map({0: "No", 1: "Yes"})
    # "No internet service" / "No phone service" carry the same information as InternetService/PhoneService
    df = df.replace({"No internet service": "No", "No phone service": "No"})
    return df


def engineer_features(df):
    df = df.copy()
    df["NumServices"] = (df[SERVICE_COLS] == "Yes").sum(axis=1) + (df["InternetService"] != "No").astype(int)
    df["AvgMonthlySpend"] = np.where(df["tenure"] > 0, df["TotalCharges"] / df["tenure"], df["MonthlyCharges"])
    df["ChargeIncrease"] = df["MonthlyCharges"] - df["AvgMonthlySpend"]  # recent price rise vs. historical average
    df["TenureGroup"] = pd.cut(df["tenure"], bins=[-1, 12, 24, 48, 72],
                               labels=["0-12", "13-24", "25-48", "49-72"]).astype(str)
    df["HasFamily"] = ((df["Partner"] == "Yes") | (df["Dependents"] == "Yes")).map({True: "Yes", False: "No"})
    df["AutoPay"] = df["PaymentMethod"].str.contains("automatic").map({True: "Yes", False: "No"})
    return df


def get_feature_lists(df):
    numeric = ["tenure", "MonthlyCharges", "TotalCharges", "NumServices", "AvgMonthlySpend", "ChargeIncrease"]
    categorical = [c for c in df.columns if c not in numeric + ["Churn"]]
    return numeric, categorical


def load_dataset():
    df = engineer_features(clean(load_raw()))
    X, y = df.drop(columns="Churn"), df["Churn"]
    numeric, categorical = get_feature_lists(df)
    return X, y, numeric, categorical
