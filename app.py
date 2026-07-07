import numpy as np
import pandas as pd
import streamlit as st
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE

st.set_page_config(page_title="Apex Credit | Approval Predictor", page_icon="💳", layout="centered")

RANDOM_STATE = 42

def load_css(path="style.css"):
    with open(path) as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)


load_css()


def generate_data(n=1500):
    rng = np.random.RandomState(RANDOM_STATE)
    age = rng.normal(35, 10, n).clip(18, 70)
    income = rng.gamma(4, 8000, n)
    debt = rng.gamma(2, 3000, n)
    years_employed = rng.exponential(4, n).clip(0, 40)
    credit_score = rng.normal(650, 80, n).clip(300, 850)
    num_cards = rng.poisson(2, n)
    married = rng.binomial(1, 0.5, n)

    score = (
        0.4 * (credit_score - 300) / 550
        + 0.3 * (income - debt) / income.max()
        + 0.2 * (years_employed / 40)
        - 0.1 * (num_cards / 10)
    )
    prob_approved = 1 / (1 + np.exp(-8 * (score - score.mean())))
    approved = rng.binomial(1, prob_approved)

    df = pd.DataFrame({
        "Age": age, "Income": income, "Debt": debt,
        "YearsEmployed": years_employed, "CreditScore": credit_score,
        "NumCreditCards": num_cards, "Married": married,
        "Approved": approved,
    })

    for col in ["Income", "CreditScore", "YearsEmployed"]:
        mask = rng.rand(n) < 0.08
        df.loc[mask, col] = np.nan

    return df


@st.cache_resource
def train():
    df = generate_data()
    X = df.drop(columns="Approved")
    y = df["Approved"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )

    preprocess = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    X_train_p = preprocess.fit_transform(X_train)

    smote = SMOTE(random_state=RANDOM_STATE)
    X_train_bal, y_train_bal = smote.fit_resample(X_train_p, y_train)

    param_grid = {
        "C": [0.01, 0.1, 1, 10, 100],
        "penalty": ["l1", "l2"],
        "solver": ["liblinear"],
    }
    grid = GridSearchCV(
        LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        param_grid, scoring="roc_auc", cv=5, n_jobs=-1,
    )
    grid.fit(X_train_bal, y_train_bal)

    return preprocess, grid.best_estimator_


preprocess, model = train()

# ---------- Header ----------
st.markdown("""
<div class="brand-row">
  <div class="brand-icon">💳</div>
  <div>
    <p class="brand-name">Apex Credit</p>
    <p class="brand-sub">Instant application review</p>
  </div>
</div>
""", unsafe_allow_html=True)

st.markdown("### Card application")
st.caption("Fill in your details to get an instant decision")

# ---------- Form ----------
with st.form("application"):
    st.markdown('<p class="section-label">Personal details</p>', unsafe_allow_html=True)
    col1, col2 = st.columns(2)
    with col1:
        age = st.number_input("📅 Age", 18, 70, 30)
    with col2:
        married = st.selectbox("❤️ Married", ["No", "Yes"])

    st.markdown('<p class="section-label">Financial profile</p>', unsafe_allow_html=True)
    col1, col2 = st.columns(2)
    with col1:
        income = st.number_input("💰 Annual Income ($)", 0, 300000, 45000, step=1000)
        debt = st.number_input("🧾 Existing Debt ($)", 0, 100000, 5000, step=500)
    with col2:
        credit_score = st.number_input("📈 Credit Score", 300, 850, 650)
        years_employed = st.number_input("💼 Years Employed", 0.0, 40.0, 3.0, step=0.5)

    num_cards = st.number_input("💳 Number of Existing Cards", 0, 15, 2)

    submitted = st.form_submit_button("Check approval", use_container_width=True)

# ---------- Result ----------
if submitted:
    row = pd.DataFrame([{
        "Age": age, "Income": income, "Debt": debt,
        "YearsEmployed": years_employed, "CreditScore": credit_score,
        "NumCreditCards": num_cards, "Married": 1 if married == "Yes" else 0,
    }])

    processed = preprocess.transform(row)
    pred = model.predict(processed)[0]
    proba = model.predict_proba(processed)[0][1]

    approved = pred == 1
    confidence = proba if approved else 1 - proba
    debt_ratio = (debt / income * 100) if income > 0 else 0
    score_label = (
        "Excellent" if credit_score >= 750 else
        "Good" if credit_score >= 670 else
        "Fair" if credit_score >= 580 else "Poor"
    )

    card_class = "result-approved" if approved else "result-declined"
    badge_class = "badge-approved" if approved else "badge-declined"
    fill_class = "progress-fill-approved" if approved else "progress-fill-declined"
    icon = "✓" if approved else "✕"
    title = "Approved" if approved else "Not approved"

    st.markdown(f"""
    <div class="result-card {card_class}">
      <div class="result-top">
        <div class="result-left">
          <div class="result-badge {badge_class}">{icon}</div>
          <div>
            <p class="result-title">{title}</p>
            <p class="result-sub">Decision generated instantly</p>
          </div>
        </div>
        <p class="result-pct">{confidence:.0%}</p>
      </div>
      <div class="progress-track">
        <div class="{fill_class}" style="width:{confidence*100:.0f}%; height:100%;"></div>
      </div>
      <div class="stat-grid">
        <div>
          <p class="stat-label">Credit score</p>
          <p class="stat-value">{credit_score} · {score_label}</p>
        </div>
        <div>
          <p class="stat-label">Income</p>
          <p class="stat-value">${income:,.0f}</p>
        </div>
        <div>
          <p class="stat-label">Debt ratio</p>
          <p class="stat-value">{debt_ratio:.0f}%</p>
        </div>
      </div>
    </div>
    <p class="disclaimer">Demo model trained on synthetic data — not a real credit decision</p>
    """, unsafe_allow_html=True)

st.divider()
st.markdown(
    "**How it works:** missing values are median-imputed, features are scaled, "
    "SMOTE balances the training classes, and Logistic Regression hyperparameters "
    "(`C`, `penalty`) are tuned via 5-fold `GridSearchCV` optimizing ROC-AUC."
)