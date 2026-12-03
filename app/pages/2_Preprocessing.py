import numpy as np
import pandas as pd
import streamlit as st
from scipy import stats

from meps_pipeline import (BINARY, LEAKY, NOMINAL, NUMERIC, ORDINAL, SPENDING, label, load_dataset,
                           split_data)

st.set_page_config(page_title="Preprocessing", layout="wide")
st.title("Preprocessing Choices")

data, info = load_dataset()

st.header("1. Study population")
st.write(
    f"From **{info['all_persons']:,}** persons, the analysis keeps **{info['adults']:,}** adults (18+) "
    "with a positive survey weight, because the chronic-condition questions are asked only of adults."
)

st.header("2. MEPS special codes")
st.write("Negative values are survey codes (-1 inapplicable, -7 refused, -8 don't know, -15 cannot be computed), "
         "not real measurements, so they are converted to missing values.")
codes = info["special_codes"].rename(index=label).rename("special-code values")
missing = (data[list(info["special_codes"].index)].isnull().mean() * 100).rename(index=label).rename("% missing after recoding")
st.dataframe(pd.concat([codes, missing.round(2)], axis=1))

st.header("3. Missing values, scaling and encoding")
st.dataframe(pd.DataFrame({
    "Columns": [", ".join(label(c) for c in NUMERIC), ", ".join(label(c) for c in ORDINAL),
                f"{len(BINARY)} yes/no flags", ", ".join(label(c) for c in NOMINAL)],
    "Missing values": ["Median", "Most frequent", "Most frequent", "Most frequent"],
    "Transformation": ["StandardScaler", "StandardScaler", "None (0/1)", "One-hot encoding"],
}, index=["Numeric", "Ordinal", "Binary", "Nominal"]))
st.write("All imputers, scalers and encoders are fitted on the training set only, inside a scikit-learn Pipeline.")

st.header("4. Outliers")
cols = [SPENDING, "AGE23X", "FAMINC23"]
rows = {}
for col in cols:
    q1, q3 = data[col].quantile([0.25, 0.75])
    iqr = q3 - q1
    rows[label(col)] = {
        "IQR outliers": int(((data[col] < q1 - 1.5 * iqr) | (data[col] > q3 + 1.5 * iqr)).sum()),
        "Z-score > 3": int((np.abs(stats.zscore(data[col])) > 3).sum()),
    }
st.dataframe(pd.DataFrame(rows).T)
st.write("Outliers are kept: very high spending is the group the model must find, and high incomes are real values. "
         "Tree models are insensitive to outliers and scaling limits their effect on linear models.")

st.header("5. Feature engineering")
st.dataframe(data.groupby("HIGH_COST")[["N_CHRONIC", "ANY_LIMITATION"]].mean()
             .rename(columns=label, index={0: "Not high-cost", 1: "High-cost"}).round(3))
st.write("**Number of chronic conditions** = count of the 12 diagnosed conditions. "
         "**Any functional limitation** = 1 if the person has any of the 5 limitations.")

st.header("6. Data leakage control")
zero = data[data[SPENDING] == 0]
c1, c2, c3 = st.columns(3)
c1.metric("Adults with zero spending", f"{len(zero):,}")
c2.metric("...with any condition record", int((zero["N_CONDITIONS"] > 0).sum()))
c3.metric("Spearman: condition records vs spending", f"{data['N_CONDITIONS'].corr(data[SPENDING], method='spearman'):.2f}")
st.write("Condition records in HC-249 exist only when a condition is linked to a 2023 medical event, so their count "
         "mostly measures healthcare use. They are excluded from the final model and used only in a comparison "
         f"experiment. Same-year utilisation counts are also excluded. Leaky features: {', '.join(LEAKY)}.")

st.header("7. Train-test split")
X_train, X_test, y_train, y_test = split_data(data)
st.dataframe(pd.DataFrame({
    "rows": [len(X_train), len(X_test)],
    "high-cost share": [round(y_train.mean(), 3), round(y_test.mean(), 3)],
}, index=["Train (80%)", "Test (20%)"]))
