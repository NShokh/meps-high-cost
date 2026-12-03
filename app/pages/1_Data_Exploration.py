import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

from meps_pipeline import (BINARY, CATEGORY_LABELS, CONDITIONS, LEAKY, NOMINAL, NUMERIC, ORDINAL,
                           SPENDING, label, load_dataset)

st.set_page_config(page_title="Data Exploration", layout="wide")
st.title("Data Exploration")

data, info = load_dataset()

overview, distributions, categories, diagnoses, correlations = st.tabs(
    ["Overview", "Distributions", "By category", "Spending by diagnosis", "Correlations"]
)

with overview:
    c1, c2, c3 = st.columns(3)
    c1.metric("Persons in HC-251", f"{info['all_persons']:,}")
    c2.metric("Condition records in HC-249", f"{info['condition_records']:,}")
    c3.metric("Adults analysed", f"{info['adults']:,}")
    st.subheader("Sample rows")
    st.dataframe(data.head(20))
    st.subheader("Summary statistics")
    cols = [SPENDING, "AGE23X", "FAMINC23", "N_CHRONIC"] + LEAKY
    st.dataframe(data[cols].agg(["count", "mean", "median", "var", "std", "min", "max", "skew"]).T.round(2))

with distributions:
    numeric_options = [SPENDING] + NUMERIC + LEAKY
    col = st.selectbox("Variable", numeric_options, format_func=label)
    use_log = st.checkbox("Log scale (log(1 + x))", value=(col == SPENDING))
    values = np.log1p(data[col].clip(lower=0)) if use_log else data[col]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    sns.histplot(x=values, hue=data["HIGH_COST"], bins=50, ax=axes[0])
    axes[0].set_title(f"Histogram: {label(col)}")
    sns.boxplot(x=data["HIGH_COST"], y=values, ax=axes[1])
    axes[1].set_title(f"{label(col)} by high-cost group")
    st.pyplot(fig)

with categories:
    cat_options = ORDINAL + NOMINAL + [c for c in BINARY if c not in CONDITIONS]
    col = st.selectbox("Categorical variable", cat_options, format_func=label)
    table = data.groupby(col)["HIGH_COST"].agg(people="count", high_cost_rate="mean")
    if col in CATEGORY_LABELS:
        table = table.rename(index=CATEGORY_LABELS[col])
    elif col != "SEX":
        table = table.rename(index={0: "No", 1: "Yes"})
    fig, ax = plt.subplots(figsize=(10, 4))
    sns.barplot(x=table.index.astype(str), y=table["high_cost_rate"], ax=ax)
    ax.axhline(data["HIGH_COST"].mean(), color="grey", linestyle="--", label="Overall rate")
    ax.set_ylabel("Share high-cost")
    ax.set_xlabel(label(col))
    ax.tick_params(axis="x", rotation=30)
    ax.legend()
    st.pyplot(fig)
    st.dataframe(table.round(3))

with diagnoses:
    rows = []
    for col in CONDITIONS:
        for value, text in [(1, "Yes"), (0, "No")]:
            group = data[data[col] == value]
            rows.append({"condition": label(col), "diagnosed": text, "people": len(group),
                         "mean spending ($)": group[SPENDING].mean(),
                         "median spending ($)": group[SPENDING].median(),
                         "high-cost rate": group["HIGH_COST"].mean()})
    by_condition = pd.DataFrame(rows)
    metric = st.radio("Show", ["median spending ($)", "mean spending ($)", "high-cost rate"], horizontal=True)
    fig, ax = plt.subplots(figsize=(12, 4))
    sns.barplot(data=by_condition, x="condition", y=metric, hue="diagnosed", ax=ax)
    ax.tick_params(axis="x", rotation=45)
    st.pyplot(fig)
    st.dataframe(by_condition.round(2))

with correlations:
    corr_cols = [c for c in NUMERIC + ORDINAL + BINARY] + LEAKY + [SPENDING, "HIGH_COST"]
    corr = data[corr_cols].corr(method="spearman")
    fig, ax = plt.subplots(figsize=(14, 11))
    sns.heatmap(corr, cmap="coolwarm", vmin=-1, vmax=1, center=0, ax=ax)
    ax.set_title("Spearman correlation matrix")
    st.pyplot(fig)
    st.subheader("Strongest correlations with the target")
    top = corr["HIGH_COST"].drop(["HIGH_COST", SPENDING]).sort_values(key=abs, ascending=False).head(15)
    st.dataframe(top.rename(index=label).round(3))
