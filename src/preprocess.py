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

