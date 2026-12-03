import pandas as pd
import streamlit as st

from meps_pipeline import (CATEGORY_LABELS, CONDITIONS, LIMITATIONS, MODEL_FEATURES, label, load_dataset,
                           load_model_package, split_data)

st.set_page_config(page_title="Prediction", layout="wide")
st.title("Predict for a New Person")
st.write("Enter a person's characteristics. Fields not shown are set to the most common value in the training data.")

data, info = load_dataset()
package = load_model_package()
model = package["model"]
X_train, _, _, _ = split_data(data)

person = {}
for col in MODEL_FEATURES:
    if col in ["AGE23X", "FAMINC23", "N_CHRONIC"]:
        person[col] = X_train[col].median()
    else:
        person[col] = X_train[col].mode().iloc[0]


def choose(col, default):
    options = list(CATEGORY_LABELS[col].keys())
    return st.selectbox(label(col), options, index=options.index(default),
                        format_func=lambda v: CATEGORY_LABELS[col][v])


with st.form("person"):
    left, middle, right = st.columns(3)
    with left:
        st.subheader("Demographics and income")
        person["AGE23X"] = st.slider("Age", 18, 85, 55)
        person["SEX"] = choose("SEX", 2)
        person["POVCAT23"] = choose("POVCAT23", 4)
        person["FAMINC23"] = st.number_input("Family income ($)", 0, 750000, 70000, step=5000)
        person["INSCOV23"] = choose("INSCOV23", 1)
        person["MCREV23"] = int(st.checkbox("Any Medicare in 2023"))
        person["MCDEV23"] = int(st.checkbox("Any Medicaid in 2023"))
    with middle:
        st.subheader("Health status")
        person["RTHLTH31"] = choose("RTHLTH31", 3)
        person["MNHLTH31"] = choose("MNHLTH31", 2)
        person["HAVEUS42"] = int(st.checkbox("Has a usual source of care", value=True))
        for col in LIMITATIONS:
            person[col] = int(st.checkbox(label(col)))
    with right:
        st.subheader("Ever diagnosed with")
        for col in CONDITIONS:
            person[col] = int(st.checkbox(label(col)))
    submitted = st.form_submit_button("Predict", type="primary")

if submitted:
    person["N_CHRONIC"] = sum(person[c] for c in CONDITIONS)
    person["ANY_LIMITATION"] = max(person[c] for c in LIMITATIONS)
    row = pd.DataFrame([person])[MODEL_FEATURES]
    probability = model.predict_proba(row)[0, 1]

    c1, c2, c3 = st.columns(3)
    c1.metric("Probability of being high-cost", f"{probability:.1%}")
    c2.metric("Prediction (threshold 50%)", "High-cost" if probability >= 0.5 else "Not high-cost")
    c3.metric("High-cost spending threshold", f"${package['high_cost_threshold']:,.0f} / year")
    st.progress(float(probability))
    st.caption(f"Model: {package['model_name']}. The model was trained with class weights, so probabilities are "
               "shifted upwards compared with the 10% base rate; compare people relative to each other rather than "
               "reading the value as an exact chance.")
