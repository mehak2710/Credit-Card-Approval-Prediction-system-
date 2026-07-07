# 💳 Credit Card Approval Predictor

Predicting whether a credit card application gets approved — powered by a tuned Logistic Regression model and served through an interactive Streamlit app.

## Overview

Manually reviewing credit card applications is slow, inconsistent, and error-prone. This project builds a small, reproducible ML pipeline that takes an applicant's details and instantly returns an approval decision with a confidence score — all wrapped in a clean, interactive web app.

It's designed as an end-to-end example: data → preprocessing → imbalance handling → hyperparameter tuning → deployment.

## Features

- **Missing value handling** — median imputation via `SimpleImputer`, so incomplete applications don't break the pipeline
- **Class imbalance handling** — `SMOTE` oversampling applied to the training split only, keeping evaluation clean
- **Automated hyperparameter tuning** — 5-fold `GridSearchCV` over `C` and `penalty`, optimizing ROC-AUC
- **Interactive UI** — Streamlit form for live, single-applicant predictions, with a branded layout, sectioned inputs, and a decision card showing confidence and a stat breakdown

## Tech stack

`Python` · `scikit-learn` · `imbalanced-learn` · `pandas` · `Streamlit` · `joblib`

## Live demo

🔗 [your-app-name.streamlit.app](https://your-app-name.streamlit.app) <!-- replace with your Streamlit Cloud URL after deploying -->

## How it works

1. **Data** — synthetic applicant records (age, income, debt, years employed, credit score, number of cards, marital status), with missing values intentionally injected to mirror real-world data quality issues
2. **Preprocessing** — `SimpleImputer` (median) → `StandardScaler`
3. **Imbalance correction** — `SMOTE` rebalances the training set before fitting
4. **Model selection** — `LogisticRegression` hyperparameters (`C`, `penalty`) tuned via `GridSearchCV`, scored on ROC-AUC with 5-fold cross-validation
5. **Serving** — `app.py` trains the pipeline itself on startup (cached with `@st.cache_resource`) and serves live predictions — no separate training step or saved model files needed

## How to run

```bash
git clone https://github.com/<your-username>/credit-card-approval-predictor.git
cd credit-card-approval-predictor
pip install -r requirements.txt

streamlit run app.py       # opens the app at localhost:8501
```

## Usage

1. Open the app (locally or via the live demo link)
2. Fill in the applicant's details — age, income, debt, years employed, credit score, number of existing cards, marital status
3. Click **Check Approval**
4. View the result: an approval or decline decision, a confidence percentage, and a quick breakdown (credit score category, income, debt ratio)
