import os
import pickle
import urllib.request
import zipfile

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, "data", "raw")
MODEL_PATH = os.path.join(ROOT, "models", "final_model.pkl")
MEPS_FILES = {
    "h251": "https://meps.ahrq.gov/mepsweb/data_files/pufs/h251/h251dta.zip",
    "h249": "https://meps.ahrq.gov/mepsweb/data_files/pufs/h249/h249dta.zip",
}

SPENDING = "TOTEXP23"
DEMOGRAPHIC = ["AGE23X", "SEX", "RACETHX", "REGION23", "MARRY23X", "HIDEG"]
SOCIOECONOMIC = ["POVCAT23", "FAMINC23", "EMPST31"]
INSURANCE = ["INSCOV23", "MCREV23", "MCDEV23"]
HEALTH_STATUS = ["RTHLTH31", "MNHLTH31", "WLKLIM31", "ACTLIM31", "COGLIM31", "ADLHLP31", "IADLHP31", "HAVEUS42"]
CONDITIONS = ["HIBPDX", "CHDDX", "ANGIDX", "MIDX", "OHRTDX", "STRKDX", "EMPHDX", "CHOLDX", "CANCERDX", "DIABDX_M18", "ARTHDX", "ASTHDX"]
LEAKY = ["N_CONDITIONS", "N_BODY_SYSTEMS"]
FEATURES = DEMOGRAPHIC + SOCIOECONOMIC + INSURANCE + HEALTH_STATUS + CONDITIONS
CODED = [c for c in FEATURES if c not in ["AGE23X", "FAMINC23"]]
YES_NO = CONDITIONS + ["MCREV23", "MCDEV23", "WLKLIM31", "ACTLIM31", "COGLIM31", "ADLHLP31", "IADLHP31", "HAVEUS42"]
LIMITATIONS = ["WLKLIM31", "ACTLIM31", "COGLIM31", "ADLHLP31", "IADLHP31"]

NUMERIC = ["AGE23X", "FAMINC23", "N_CHRONIC"]
ORDINAL = ["POVCAT23", "RTHLTH31", "MNHLTH31"]
BINARY = ["SEX"] + YES_NO + ["ANY_LIMITATION"]
NOMINAL = ["RACETHX", "REGION23", "MARRY23X", "EMPST31", "INSCOV23", "HIDEG"]
MODEL_FEATURES = NUMERIC + ORDINAL + BINARY + NOMINAL

VARIABLE_NAMES = {
    "AGE23X": "Age", "SEX": "Sex", "RACETHX": "Race/ethnicity", "REGION23": "Census region",
    "MARRY23X": "Marital status", "HIDEG": "Highest degree", "POVCAT23": "Family income vs poverty line",
    "FAMINC23": "Family income ($)", "EMPST31": "Employment status", "INSCOV23": "Insurance coverage",
    "MCREV23": "Any Medicare in 2023", "MCDEV23": "Any Medicaid in 2023", "RTHLTH31": "Self-rated physical health",
    "MNHLTH31": "Self-rated mental health", "WLKLIM31": "Walking limitation", "ACTLIM31": "Activity limitation",
    "COGLIM31": "Cognitive limitation", "ADLHLP31": "Needs help with daily activities (ADL)",
    "IADLHP31": "Needs help with instrumental activities (IADL)", "HAVEUS42": "Has a usual source of care",
    "HIBPDX": "High blood pressure", "CHDDX": "Coronary heart disease", "ANGIDX": "Angina", "MIDX": "Heart attack",
    "OHRTDX": "Other heart disease", "STRKDX": "Stroke", "EMPHDX": "Emphysema", "CHOLDX": "High cholesterol",
    "CANCERDX": "Cancer", "DIABDX_M18": "Diabetes", "ARTHDX": "Arthritis", "ASTHDX": "Asthma",
    "N_CONDITIONS": "Condition records (leaky)", "N_BODY_SYSTEMS": "Body systems with records (leaky)",
    "N_CHRONIC": "Number of chronic conditions", "ANY_LIMITATION": "Any functional limitation",
    "TOTEXP23": "Total health expenditure 2023 ($)", "HIGH_COST": "High-cost user",
}

CATEGORY_LABELS = {
    "SEX": {1: "Male", 2: "Female"},
    "RACETHX": {1: "Hispanic", 2: "White (non-Hispanic)", 3: "Black (non-Hispanic)", 4: "Asian (non-Hispanic)", 5: "Other/multiple"},
    "REGION23": {1: "Northeast", 2: "Midwest", 3: "South", 4: "West"},
    "MARRY23X": {1: "Married", 2: "Widowed", 3: "Divorced", 4: "Separated", 5: "Never married"},
    "HIDEG": {1: "No degree", 2: "GED", 3: "High school diploma", 4: "Bachelor's", 5: "Master's", 6: "Doctorate", 7: "Other degree"},
    "POVCAT23": {1: "Poor", 2: "Near poor", 3: "Low income", 4: "Middle income", 5: "High income"},
    "EMPST31": {1: "Employed", 2: "Job to return to", 3: "Job during period", 4: "Not employed"},
    "INSCOV23": {1: "Any private", 2: "Public only", 3: "Uninsured"},
    "RTHLTH31": {1: "Excellent", 2: "Very good", 3: "Good", 4: "Fair", 5: "Poor"},
    "MNHLTH31": {1: "Excellent", 2: "Very good", 3: "Good", 4: "Fair", 5: "Poor"},
}


@st.cache_data(show_spinner="Loading MEPS 2023 files...")
def load_raw():
    os.makedirs(DATA_DIR, exist_ok=True)
    for name, url in MEPS_FILES.items():
        dta_path = os.path.join(DATA_DIR, f"{name}.dta")
        if not os.path.exists(dta_path):
            zip_path = os.path.join(DATA_DIR, f"{name}dta.zip")
            urllib.request.urlretrieve(url, zip_path)
            with zipfile.ZipFile(zip_path) as z:
                z.extract(f"{name}.dta", DATA_DIR)
    persons = pd.read_stata(os.path.join(DATA_DIR, "h251.dta"), convert_categoricals=False)
    conditions = pd.read_stata(os.path.join(DATA_DIR, "h249.dta"), convert_categoricals=False)
    return persons, conditions


@st.cache_data(show_spinner="Preparing the analysis dataset...")
def load_dataset():
    persons, conditions = load_raw()

    conditions = conditions.copy()
    conditions["BODY_SYSTEM"] = conditions["CCSR1X"].str[:3]
    valid_system = ~conditions["CCSR1X"].str.startswith("-")
    summary = conditions.groupby("DUPERSID").agg(N_CONDITIONS=("CONDIDX", "count")).join(
        conditions[valid_system].groupby("DUPERSID").agg(N_BODY_SYSTEMS=("BODY_SYSTEM", "nunique"))
    ).reset_index()

    df = persons.merge(summary, on="DUPERSID", how="left")
    df[LEAKY] = df[LEAKY].fillna(0)
    adults = df[(df["AGE23X"] >= 18) & (df["PERWT23F"] > 0)].copy()
    data = adults[["DUPERSID"] + FEATURES + LEAKY + [SPENDING]].copy()

    special_codes = (data[CODED] < 0).sum()
    data[CODED] = data[CODED].mask(data[CODED] < 0)
    data[YES_NO] = data[YES_NO].replace({2: 0})

    threshold = data[SPENDING].quantile(0.90)
    data["HIGH_COST"] = (data[SPENDING] > threshold).astype(int)
    data["N_CHRONIC"] = data[CONDITIONS].sum(axis=1)
    data["ANY_LIMITATION"] = data[LIMITATIONS].max(axis=1)

    info = {
        "all_persons": len(df),
        "adults": len(adults),
        "condition_records": len(conditions),
        "threshold": threshold,
        "special_codes": special_codes[special_codes > 0].sort_values(ascending=False),
    }
    return data, info


def split_data(data):
    X = data[MODEL_FEATURES + LEAKY]
    y = data["HIGH_COST"]
    return train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)


def make_preprocessor(numeric_cols):
    return ColumnTransformer([
        ("num", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), numeric_cols),
        ("ord", Pipeline([("impute", SimpleImputer(strategy="most_frequent")), ("scale", StandardScaler())]), ORDINAL),
        ("bin", SimpleImputer(strategy="most_frequent"), BINARY),
        ("nom", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                          ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), NOMINAL),
    ])


@st.cache_resource(show_spinner="Loading the final model...")
def load_model_package():
    with open(MODEL_PATH, "rb") as f:
        return pickle.load(f)


def evaluate(model, X_eval, y_eval, threshold=0.5):
    y_prob = model.predict_proba(X_eval)[:, 1]
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_eval, y_pred, labels=[0, 1]).ravel()
    return {
        "accuracy": accuracy_score(y_eval, y_pred),
        "precision": precision_score(y_eval, y_pred, zero_division=0),
        "recall (TPR)": recall_score(y_eval, y_pred),
        "specificity (TNR)": tn / (tn + fp),
        "F1": f1_score(y_eval, y_pred),
        "ROC-AUC": roc_auc_score(y_eval, y_prob),
        "PR-AUC": average_precision_score(y_eval, y_prob),
    }, np.array([[tn, fp], [fn, tp]])


def label(col):
    return VARIABLE_NAMES.get(col, col)
