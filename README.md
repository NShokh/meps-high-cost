# Predicting High-Cost Healthcare Users (MEPS 2023)

Binary classification of whether a US adult is in the top 10% of annual healthcare spending, using
demographic, socioeconomic, insurance and health-status information.

**Live app:** _add the Streamlit Community Cloud link here after deployment_

## Data

- **MEPS 2023 Full Year Consolidated Data File (HC-251)**: 18,919 persons, 1,374 variables
- **MEPS 2023 Medical Conditions File (HC-249)**: 63,656 condition records, joined on `DUPERSID`
- Source: Agency for Healthcare Research and Quality (AHRQ), U.S. Department of Health and Human Services,
  https://meps.ahrq.gov/mepsweb/data_stats/download_data_files_detail.jsp?cboPufNumber=HC-251
- The files are downloaded automatically from AHRQ by the notebook and the app the first time they run,
  into `data/raw/` (not stored in the repository).

## Repository structure

```
meps-high-cost/
├── notebooks/meps_high_cost.ipynb   data load, EDA, preparation, models, evaluation
├── app/Home.py                      Streamlit app (dashboard)
├── app/pages/                       Data Exploration, Preprocessing, Model Training, Prediction, Evaluation
├── app/meps_pipeline.py             shared data loading and preprocessing code
├── models/final_model.pkl           final tuned model saved by the notebook
├── data/raw/                        MEPS files (downloaded, git-ignored)
├── requirements.txt                 main dependencies with exact versions
└── requirements-lock.txt            full locked environment (pip freeze)
```

## Setup

Requires Python 3.12.

```bash
git clone https://github.com/NShokh/meps-high-cost.git
cd meps-high-cost
python -m venv venv
```

Activate the environment:

- Windows: `venv\Scripts\activate`
- macOS/Linux: `source venv/bin/activate`

Install the dependencies (use `requirements-lock.txt` instead for the exact full environment):

```bash
pip install -r requirements.txt
```

## Run the notebook

```bash
jupyter notebook notebooks/meps_high_cost.ipynb
```

Run all cells. The notebook downloads the data, trains and evaluates the models, and saves
`models/final_model.pkl`.

## Run the app

```bash
streamlit run app/Home.py
```

## Results (test set)

| Model | Recall | Precision | Specificity | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.725 | 0.251 | 0.759 | 0.372 | 0.818 |
| Random Forest | 0.614 | 0.284 | 0.829 | 0.388 | 0.816 |
| **XGBoost (final)** | 0.729 | 0.246 | 0.753 | 0.368 | **0.821** |

## Licence

Code: MIT (see `LICENSE`). Data: AHRQ MEPS public-use files, used under the MEPS data use agreement.
