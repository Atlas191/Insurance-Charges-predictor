# Medical Insurance Charges Predictor

A machine learning project that predicts a person's yearly medical insurance charges from their age, sex, BMI, number of children, smoking status, and region. The project covers the full lifecycle — exploratory analysis, preprocessing, feature engineering, model training, and a deployed web app that anyone can use.

**Final model:** Linear Regression · **Accuracy:** R² ≈ 0.85 (measured in dollars) · **Live demo:** deployed with Streamlit

## What this project demonstrates

Rather than just calling `.fit()` on a model, this project shows the full workflow a data scientist follows to take a model from "okay" to "good" and then ship it as a usable product. The headline result is that accuracy improved from **R² 0.76 to 0.85 through feature engineering and careful data handling — not by switching to a more complex model.**

## The dataset

The classic `insurance.csv` dataset (1,338 records). Each row is one policyholder:

| Column | Meaning |
|--------|---------|
| age | Age of the policyholder |
| sex | male / female |
| bmi | Body Mass Index |
| children | Number of dependents |
| smoker | yes / no |
| region | northeast / northwest / southeast / southwest |
| charges | Yearly medical charges in dollars (the target) |

## Workflow

**1. Exploratory Data Analysis (EDA).** Histograms, box plots, count plots, and a correlation heatmap were used to understand each feature. Two findings drove the rest of the project: the target `charges` is heavily right-skewed, and the effect of BMI on charges looks very different for smokers vs non-smokers.

**2. Preprocessing.** Duplicates were dropped, categorical columns were encoded (`sex` and `smoker` mapped to 0/1, `region` one-hot encoded with one baseline dropped), and the numeric columns (`age`, `bmi`, `children`) were standardized with `StandardScaler`. A key bug was caught here — an early `astype(int)` step was silently truncating decimals on `bmi` and the target itself, throwing away real signal. Fixing it to only convert the boolean columns recovered that information.

**3. Feature engineering (the biggest win).** A colored scatter plot of BMI vs charges revealed an interaction: for non-smokers the line is nearly flat, but for smokers charges climb steeply as BMI rises. Linear regression cannot capture this on its own, so two interaction features were created:

```python
smoker_bmi = is_smoker * bmi
smoker_age = is_smoker * age
```

These let the model give smokers a different BMI and age slope than non-smokers, which is exactly where most of the accuracy gain came from.

**4. Target transformation experiment.** Because `charges` is skewed, a log transform was tested. The important lesson: a model must be evaluated on the scale of the real goal. The log model scored higher in log-space but lower in dollars, because the interaction features were already handling the expensive high-charge smokers that the log transform was compressing. The raw-dollar target won, and that is what the final model uses.

## How the accuracy changed

| Stage | What changed | R² (dollars) |
|-------|--------------|--------------|
| Baseline | Original pipeline | ~0.76 |
| Data fix | Removed `astype(int)` truncation, dropped redundant BMI-category columns | ~0.77 |
| Feature engineering | Added `smoker_bmi` and `smoker_age` interactions | ~0.84 |
| Final | Kept raw target after testing log, tuned the feature set | **~0.85** |

The takeaway: most of the improvement came from understanding the data and engineering the right features, not from a fancier algorithm.

## Tools and technologies

- **Python, pandas, NumPy** — data handling
- **scikit-learn** — `LinearRegression`, `StandardScaler`, train/test split, R² scoring
- **Matplotlib, Seaborn** — EDA and diagnostic plots
- **joblib** — model persistence. The trained model and the fitted scaler are saved together into a single `model_bundle.joblib` file, so the web app can load them and make predictions without ever retraining. Saving the scaler alongside the model is essential — the app must apply the exact same preprocessing it was trained with.
- **Streamlit** — the web frontend. It turns the model into an interactive app (sliders and dropdowns for the inputs, a predict button, a contribution breakdown showing how each factor moves the estimate, and a what-if chart showing how charges change with BMI for smokers vs non-smokers).

## The web app

The app (`app.py`) loads `model_bundle.joblib`, collects the same inputs the model was trained on, repeats the identical preprocessing, and returns a predicted yearly charge. It also includes two explanatory views: a breakdown of which factors push the cost up or down, and a chart that visually demonstrates the smoker-BMI interaction the model relies on.

## Deployment

The app is deployed on **Streamlit Community Cloud**, which hosts it for free directly from this GitHub repository and provides a public URL. Anyone can open the link and use the predictor in their browser — no setup required.

To deploy your own copy: push this repository to GitHub (including `model_bundle.joblib`), sign in to share.streamlit.io with your GitHub account, point it at `app.py`, and deploy.

## Run it locally

```bash
# 1. install dependencies
pip install -r requirements.txt

# 2. train the model (creates model_bundle.joblib)
python train_model.py

# 3. launch the app
streamlit run app.py
```

The app opens at `http://localhost:8501`.

## Project structure

| File | Purpose |
|------|---------|
| `Insurance_ML.ipynb` | Full notebook: EDA, preprocessing, feature engineering, modeling |
| `train_model.py` | Reproduces the pipeline and saves `model_bundle.joblib` |
| `app.py` | Streamlit web app (the interactive demo) |
| `model_bundle.joblib` | Saved model + scaler + feature order |
| `insurance.csv` | The dataset |
| `requirements.txt` | Python dependencies |

## Key learnings

- Inspect your data after every transformation; a single careless line (`astype(int)`) can quietly destroy accuracy.
- Feature interactions, found through EDA, often beat switching to a more complex model.
- Always evaluate a model on the scale that matches the real-world goal — a higher score on a transformed target is not automatically a better model.
- Saving the model and its preprocessing together with joblib is what makes the jump from notebook to a deployable, reusable product.
