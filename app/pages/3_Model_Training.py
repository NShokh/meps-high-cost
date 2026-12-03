import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from meps_pipeline import LEAKY, NUMERIC, evaluate, load_dataset, load_model_package, make_preprocessor, split_data

st.set_page_config(page_title="Model Training", layout="wide")
st.title("Model Training")
st.write("Train a model with your own hyperparameters on the training set (80%) and evaluate it on the test set (20%). "
         "Class imbalance is handled with class weights.")

data, info = load_dataset()
X_train, X_test, y_train, y_test = split_data(data)
pos_weight = (y_train == 0).sum() / (y_train == 1).sum()

algorithm = st.selectbox("Algorithm", ["Logistic Regression", "Random Forest", "XGBoost"])
if algorithm == "Logistic Regression":
    params = {"C": st.select_slider("Regularisation strength C", [0.001, 0.01, 0.1, 1.0, 10.0], value=0.1)}
elif algorithm == "Random Forest":
    params = {
        "n_estimators": st.slider("Number of trees", 50, 400, 200, step=50),
        "max_depth": st.slider("Maximum depth", 2, 30, 20),
        "min_samples_leaf": st.slider("Minimum samples per leaf", 1, 20, 5),
    }
else:
    params = {
        "n_estimators": st.slider("Number of trees", 50, 400, 200, step=50),
        "max_depth": st.slider("Maximum depth", 2, 8, 3),
        "learning_rate": st.select_slider("Learning rate", [0.01, 0.05, 0.1, 0.2, 0.3], value=0.05),
    }
include_leaky = st.checkbox("Include leaky condition-record features (for the leakage experiment)")


@st.cache_resource(show_spinner="Training...")
def train(algorithm, params_items, include_leaky):
    params = dict(params_items)
    if algorithm == "Logistic Regression":
        model = LogisticRegression(class_weight="balanced", max_iter=2000, **params)
    elif algorithm == "Random Forest":
        model = RandomForestClassifier(class_weight="balanced", random_state=42, n_jobs=-1, **params)
    else:
        model = XGBClassifier(scale_pos_weight=pos_weight, subsample=0.8, colsample_bytree=0.8,
                              eval_metric="auc", random_state=42, n_jobs=-1, **params)
    numeric = NUMERIC + LEAKY if include_leaky else NUMERIC
    pipe = Pipeline([("prep", make_preprocessor(numeric)), ("model", model)])
    pipe.fit(X_train, y_train)
    return pipe


if st.button("Train and evaluate", type="primary"):
    model = train(algorithm, tuple(sorted(params.items())), include_leaky)
    metrics, cm = evaluate(model, X_test, y_test)
    final_metrics = load_model_package()["test_metrics"]

    comparison = pd.DataFrame({"Your model": metrics, "Final model (tuned)": final_metrics}).T.round(3)
    st.subheader("Test-set metrics")
    st.dataframe(comparison)
    if include_leaky:
        st.warning("This model uses leaky features. Its scores look better, but these features are not available "
                   "before a person has used healthcare, so the comparison shows why they were excluded.")

    fig, ax = plt.subplots(figsize=(4, 3.5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
                xticklabels=["Pred 0", "Pred 1"], yticklabels=["True 0", "True 1"])
    ax.set_title("Confusion matrix")
    st.pyplot(fig, width="content")
