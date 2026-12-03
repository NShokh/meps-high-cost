import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import streamlit as st

from meps_pipeline import CATEGORY_LABELS, SPENDING, load_dataset, load_model_package

st.set_page_config(page_title="High-Cost Healthcare Users (MEPS 2023)", layout="wide")

data, info = load_dataset()
package = load_model_package()

st.title("Predicting High-Cost Healthcare Users")
st.caption("Medical Expenditure Panel Survey (MEPS) 2023, AHRQ: Full Year Consolidated File (HC-251) joined with the Medical Conditions File (HC-249)")

st.markdown(
    "This app predicts whether a US adult will be in the **top 10% of annual healthcare spending**, "
    "using demographic, socioeconomic, insurance and health-status information. "
    "Use the pages in the sidebar to explore the data, see the preprocessing choices, train models, "
    "make a prediction and review the evaluation."
)

top_share = data.loc[data["HIGH_COST"] == 1, SPENDING].sum() / data[SPENDING].sum()
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Adults analysed", f"{info['adults']:,}")
c2.metric("High-cost threshold", f"${info['threshold']:,.0f}")
c3.metric("Share of spending by top 10%", f"{top_share:.1%}")
c4.metric("Final model", package["model_name"])
c5.metric("Test ROC-AUC", f"{package['test_metrics']['ROC-AUC']:.3f}")

left, right = st.columns(2)
with left:
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.histplot(data=data, x=np.log1p(data[SPENDING]), hue="HIGH_COST", bins=50, ax=ax)
    ax.set_xlabel("log(1 + total expenditure)")
    ax.set_title("Spending distribution by group")
    st.pyplot(fig)
with right:
    rates = data.groupby("RTHLTH31")["HIGH_COST"].mean().rename(index=CATEGORY_LABELS["RTHLTH31"])
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.barplot(x=rates.index, y=rates.values, ax=ax)
    ax.set_ylabel("Share high-cost")
    ax.set_xlabel("Self-rated physical health")
    ax.set_title("High-cost rate by self-rated health")
    st.pyplot(fig)

st.info(
    "Educational project. Predictions describe statistical patterns in survey data and must not be used "
    "for individual medical, insurance or coverage decisions. Data: AHRQ MEPS public-use files."
)
