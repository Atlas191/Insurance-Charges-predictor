"""
train_model.py
---------------
Trains the insurance-charges Linear Regression model and saves everything
the web app needs (model + scaler + the exact feature order) into one file:
'model_bundle.joblib'.

Run this ONCE before launching the app:
    python train_model.py

This repeats the EXACT preprocessing from the notebook, so the app's
predictions match what you saw during training.
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score
import joblib

# 1. Load + basic clean -------------------------------------------------------
df = pd.read_csv("insurance.csv")
df = df.drop_duplicates()

# 2. Encode categories (same mapping as the notebook) -------------------------
df["is_female"] = df["sex"].map({"male": 0, "female": 1})
df["is_smoker"] = df["smoker"].map({"yes": 1, "no": 0})

# region -> one-hot, dropping 'northeast' as the baseline (drop_first)
region_dummies = pd.get_dummies(df["region"], prefix="region", drop_first=True).astype(int)
df = pd.concat([df, region_dummies], axis=1)
# columns produced: region_northwest, region_southeast, region_southwest

# 3. Scale the numeric columns ------------------------------------------------
scale_cols = ["age", "bmi", "children"]
scaler = StandardScaler()
df[scale_cols] = scaler.fit_transform(df[scale_cols])

# 4. Interaction features (built on the SCALED values) ------------------------
df["smoker_bmi"] = df["is_smoker"] * df["bmi"]
df["smoker_age"] = df["is_smoker"] * df["age"]

# 5. Final feature set + target ----------------------------------------------
feature_order = [
    "age", "bmi", "children", "is_smoker", "is_female",
    "region_northwest", "region_southeast", "region_southwest",
    "smoker_bmi", "smoker_age",
]
X = df[feature_order]
y = df["charges"]  # raw dollars (raw beat log for us)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.33, random_state=42
)

# 6. Train + report -----------------------------------------------------------
model = LinearRegression()
model.fit(X_train, y_train)

r2 = r2_score(y_test, model.predict(X_test))
print(f"Test R² (dollars): {r2:.4f}")

# 7. Save model + scaler + feature order together -----------------------------
bundle = {
    "model": model,
    "scaler": scaler,
    "scale_cols": scale_cols,
    "feature_order": feature_order,
}
joblib.dump(bundle, "model_bundle.joblib")
print("Saved -> model_bundle.joblib")
