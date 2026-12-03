import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.base import clone
from sklearn.metrics import PrecisionRecallDisplay, RocCurveDisplay

from meps_pipeline import LEAKY, NUMERIC, evaluate, load_dataset, load_model_package, make_preprocessor, split_data

st.set_page_config(page_title="Evaluation", layout="wide")
st.title("Model Evaluation")

data, info = load_dataset()
package = load_model_package()
model = package["model"]
X_train, X_test, y_train, y_test = split_data(data)

st.write(f"Final model: **{package['model_name']}**, evaluated on the held-out test set "
         f"({len(X_test):,} adults, {int(y_test.sum())} high-cost).")

threshold = st.slider("Decision threshold", 0.05, 0.95, 0.50, 0.05,
                      help="A person is flagged as high-cost when the predicted probability is at least this value.")
metrics, cm = evaluate(model, X_test, y_test, threshold)

left, right = st.columns([2, 1])
with left:
    st.subheader("Metrics at this threshold")
    st.dataframe(pd.DataFrame(metrics, index=[package["model_name"]]).round(3))
    st.caption("ROC-AUC and PR-AUC do not depend on the threshold; the other metrics do.")
with right:
    fig, ax = plt.subplots(figsize=(4, 3.5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
                xticklabels=["Pred 0", "Pred 1"], yticklabels=["True 0", "True 1"])
    ax.set_title("Confusion matrix")
    st.pyplot(fig)

st.subheader("Precision and recall across thresholds")
grid = np.arange(0.05, 0.96, 0.05)
curve = pd.DataFrame([evaluate(model, X_test, y_test, t)[0] for t in grid], index=grid.round(2))
fig, ax = plt.subplots(figsize=(10, 4))
for col in ["precision", "recall (TPR)", "specificity (TNR)", "F1"]:
    ax.plot(curve.index, curve[col], label=col)
ax.axvline(threshold, color="grey", linestyle="--")
ax.set_xlabel("Threshold")
ax.legend()
st.pyplot(fig)

st.subheader("ROC and Precision-Recall curves")
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
RocCurveDisplay.from_estimator(model, X_test, y_test, ax=axes[0], name=package["model_name"])
PrecisionRecallDisplay.from_estimator(model, X_test, y_test, ax=axes[1], name=package["model_name"])
axes[0].plot([0, 1], [0, 1], "k--", label="Random")
axes[1].axhline(y_test.mean(), color="k", linestyle="--", label="Random")
for ax in axes:
    ax.legend()
st.pyplot(fig)

st.subheader("Most important features")
estimator = model.named_steps["model"]
names = model.named_steps["prep"].get_feature_names_out()
values = estimator.feature_importances_ if hasattr(estimator, "feature_importances_") else np.abs(estimator.coef_[0])
top = pd.Series(values, index=names).sort_values(ascending=False).head(15)
fig, ax = plt.subplots(figsize=(8, 5))
sns.barplot(x=top.values, y=top.index, ax=ax)
st.pyplot(fig)


@st.cache_resource(show_spinner="Training the leaky version for comparison...")
def leaky_version():
    leaky = clone(model).set_params(prep=make_preprocessor(NUMERIC + LEAKY))
    return leaky.fit(X_train, y_train)


st.subheader("Leakage experiment")
if st.button("Compare with a model that uses the leaky features"):
    honest, _ = evaluate(model, X_test, y_test)
    leaky, _ = evaluate(leaky_version(), X_test, y_test)
    st.dataframe(pd.DataFrame({"Honest (final)": honest, "With leaky features": leaky}).T.round(3))
    st.write("The leaky model scores higher only because condition records are created by 2023 medical events, "
             "which are not known before the person uses healthcare.")
