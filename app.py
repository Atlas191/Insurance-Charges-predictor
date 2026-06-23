"""
app.py — Streamlit web app for the Insurance Charges predictor.

Run locally:
    streamlit run app.py

It loads 'model_bundle.joblib' (created by train_model.py), collects the same
inputs the model was trained on, repeats the EXACT preprocessing, and shows a
predicted yearly insurance charge.
"""

import numpy as np
import pandas as pd
import streamlit as st
import joblib

# ---------------------------------------------------------------------------
# Load the trained bundle (model + scaler + feature order)
# ---------------------------------------------------------------------------
@st.cache_resource
def load_bundle():
    return joblib.load("model_bundle.joblib")

bundle = load_bundle()
model = bundle["model"]
scaler = bundle["scaler"]
scale_cols = bundle["scale_cols"]
feature_order = bundle["feature_order"]

# ---------------------------------------------------------------------------
# Page header
# ---------------------------------------------------------------------------
st.set_page_config(page_title="Insurance Charges Predictor", page_icon="💰")
st.title("💰 Medical Insurance Charges Predictor")
st.write(
    "Enter a person's details and the model estimates their yearly medical "
    "insurance charges. Built with a Linear Regression model (R² ≈ 0.85)."
)

# ---------------------------------------------------------------------------
# User inputs
# ---------------------------------------------------------------------------
col1, col2 = st.columns(2)

with col1:
    age = st.slider("Age", min_value=18, max_value=64, value=30)
    sex = st.radio("Sex", ["male", "female"], horizontal=True)
    children = st.slider("Number of children", min_value=0, max_value=5, value=0)

with col2:
    bmi = st.number_input("BMI", min_value=10.0, max_value=60.0, value=28.0, step=0.1)
    smoker = st.radio("Smoker?", ["no", "yes"], horizontal=True)
    region = st.selectbox(
        "Region", ["northeast", "northwest", "southeast", "southwest"]
    )

# ---------------------------------------------------------------------------
# Build ONE feature row that matches training exactly
# ---------------------------------------------------------------------------
def build_features(age, sex, bmi, children, smoker, region):
    is_female = 1 if sex == "female" else 0
    is_smoker = 1 if smoker == "yes" else 0

    # region one-hot — 'northeast' is the baseline (all zeros)
    region_northwest = 1 if region == "northwest" else 0
    region_southeast = 1 if region == "southeast" else 0
    region_southwest = 1 if region == "southwest" else 0

    # scale age/bmi/children with the SAME scaler used in training
    scaled = scaler.transform(pd.DataFrame([[age, bmi, children]], columns=scale_cols))
    age_s, bmi_s, children_s = scaled[0]

    # interactions are built on the SCALED values (same as training)
    smoker_bmi = is_smoker * bmi_s
    smoker_age = is_smoker * age_s

    row = {
        "age": age_s,
        "bmi": bmi_s,
        "children": children_s,
        "is_smoker": is_smoker,
        "is_female": is_female,
        "region_northwest": region_northwest,
        "region_southeast": region_southeast,
        "region_southwest": region_southwest,
        "smoker_bmi": smoker_bmi,
        "smoker_age": smoker_age,
    }
    # return columns in the exact training order
    return pd.DataFrame([row])[feature_order]

# ---------------------------------------------------------------------------
# Predict
# ---------------------------------------------------------------------------
if st.button("Predict charges", type="primary"):
    X_row = build_features(age, sex, bmi, children, smoker, region)
    prediction = model.predict(X_row)[0]
    prediction = max(prediction, 0)  # charges can't be negative

    st.success(f"### Estimated yearly charges: ${prediction:,.0f}")

    if smoker == "yes":
        st.info("🚬 Smoking is the single biggest driver of higher charges in this model.")

    # -----------------------------------------------------------------------
    # Feature #2 — "Why this prediction?"  (linear model: contribution = coef * value)
    # The intercept is the baseline; each factor pushes the cost up or down from it.
    # -----------------------------------------------------------------------
    st.subheader("Why this prediction?")

    contribs = pd.Series(model.coef_ * X_row.iloc[0].values, index=feature_order)
    grouped = pd.Series({
        "Smoking": contribs[["is_smoker", "smoker_bmi", "smoker_age"]].sum(),
        "Age": contribs["age"],
        "BMI": contribs["bmi"],
        "Children": contribs["children"],
        "Sex": contribs["is_female"],
        "Region": contribs[["region_northwest", "region_southeast", "region_southwest"]].sum(),
    })
    grouped = grouped.sort_values(key=lambda s: s.abs(), ascending=False)

    st.caption(
        f"Baseline (average person): ${model.intercept_:,.0f}. "
        "The bars show how each factor moves the estimate up (＋) or down (−) from there."
    )
    st.bar_chart(grouped, horizontal=True)

    # readable dollar list under the chart
    for name, value in grouped.items():
        sign = "＋" if value >= 0 else "−"
        st.write(f"- **{name}:** {sign}${abs(value):,.0f}")

    # -----------------------------------------------------------------------
    # Feature #1 — "What-if" curve: how charges change as BMI rises,
    # smoker vs non-smoker (everything else held at the chosen values).
    # This makes the smoker x bmi interaction visible.
    # -----------------------------------------------------------------------
    st.subheader("How charges change with BMI")
    st.caption(
        "Smoker vs non-smoker, holding age, sex, children and region at your "
        "selected values. Notice the smoker line climbs far more steeply — "
        "that is the engineered smoker × BMI interaction."
    )

    bmi_range = np.arange(15.0, 50.5, 1.0)
    curve = pd.DataFrame({"BMI": bmi_range}).set_index("BMI")
    for smk, col in [("no", "Non-smoker"), ("yes", "Smoker")]:
        curve[col] = [
            max(model.predict(build_features(age, sex, b, children, smk, region))[0], 0)
            for b in bmi_range
        ]
    st.line_chart(curve)

with st.expander("ℹ️ How this works"):
    st.markdown(
        "- The model is **Linear Regression** trained on the classic insurance dataset.\n"
        "- Inputs are scaled with the saved `StandardScaler`, then two interaction "
        "features (`smoker × bmi`, `smoker × age`) are added — these capture that "
        "smoking hurts more at high BMI/age.\n"
        "- Test accuracy: **R² ≈ 0.85** (measured in dollars)."
    )
