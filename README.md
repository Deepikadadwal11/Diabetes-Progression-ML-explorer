# Diabetes Progression — ML Explorer

An end-to-end machine-learning mini-project that compares regression algorithms on scikit-learn's built-in diabetes dataset and provides an interactive prediction interface.

> **Important:** This is an educational ML demonstration, not a medical tool. Outputs must not be used for diagnosis or treatment decisions.

## Features
- Loads a real, built-in scikit-learn dataset (442 samples, 10 baseline features).
- Reproducible 80/20 train-test split.
- Trains and compares Ridge Regression, Random Forest and Gradient Boosting.
- Reports MAE, RMSE and R² on held-out test data.
- Selects the lowest-RMSE model for interactive predictions.
- Visualizes permutation feature importance.

## Run locally
Python 3.10+ recommended.

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
streamlit run app.py
```

The dataset is bundled with scikit-learn, so no manual dataset download is required.

## Tech stack
Python, pandas, NumPy, scikit-learn, Matplotlib, Streamlit.

## Suggested GitHub description
Interactive machine-learning dashboard comparing regression models with evaluation metrics, feature-importance analysis and a live prediction interface.

## Resume bullet (use after running and verifying)
**Diabetes Progression ML Explorer | Python, Scikit-learn, Streamlit**
- Built an interactive regression dashboard comparing Ridge, Random Forest and Gradient Boosting models using MAE, RMSE and R².
- Implemented a reproducible train-test pipeline, model selection by RMSE, and permutation-based feature-importance visualization.

## Project structure
```
diabetes_progression_ml/
├── app.py
├── requirements.txt
├── README.md
└── .gitignore
```
