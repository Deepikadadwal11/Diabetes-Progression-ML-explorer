import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.inspection import permutation_importance

st.set_page_config(page_title="Diabetes Progression ML Explorer", page_icon="📊", layout="wide")
st.title("📊 Diabetes Progression — ML Explorer")
st.caption("An educational regression project using scikit-learn's built-in diabetes dataset. Predictions are not medical advice.")

@st.cache_data
def load_data():
    bunch = load_diabetes(as_frame=True)
    return bunch.data, bunch.target, list(bunch.feature_names)

@st.cache_resource
def train_models():
    X, y, names = load_data()
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    models = {
        "Ridge Regression": make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
        "Random Forest": RandomForestRegressor(n_estimators=250, max_depth=5, min_samples_leaf=3, random_state=42, n_jobs=-1),
        "Gradient Boosting": GradientBoostingRegressor(n_estimators=150, learning_rate=0.04, max_depth=2, random_state=42)
    }
    scores, fitted = [], {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        predictions = pred
        scores.append({"Model": name, "MAE": mean_absolute_error(y_test, pred),
                       "RMSE": mean_squared_error(y_test, pred) ** 0.5, "R²": r2_score(y_test, pred)})
        fitted[name] = model
    return X, y, names, X_test, y_test, fitted, pd.DataFrame(scores), {
        name: model.predict(X_test) for name, model in fitted.items()
    }

X, y, features, X_test, y_test, models, results, all_predictions= train_models()
best_name = results.sort_values("RMSE").iloc[0]["Model"]
best_model = models[best_name]

with st.sidebar:
    st.header("About this project")
    st.write("Compares three regression algorithms, evaluates held-out test data, and explains model features.")
    st.write("Dataset: 442 samples · 10 baseline features")
    st.write("Split: 80% train / 20% test · random_state=42")

c1, c2, c3 = st.columns(3)
c1.metric("Dataset rows", f"{len(X):,}")
c2.metric("Input features", len(features))
c3.metric("Best model by RMSE", best_name)

tab1, tab2, tab3 = st.tabs(["Model comparison", "Try a prediction", "Feature insights"])
with tab1:
    st.subheader("Held-out test-set performance")
    st.dataframe(results.style.format({"MAE":"{:.2f}", "RMSE":"{:.2f}", "R²":"{:.3f}"}), use_container_width=True)
    fig, ax = plt.subplots()
    ax.bar(results["Model"], results["RMSE"])
    ax.set_ylabel("RMSE (lower is better)")
    ax.set_title("Model comparison")
    ax.tick_params(axis="x", rotation=15)
    st.pyplot(fig)
    st.subheader("Actual vs Predicted Values")

    fig2, ax2 = plt.subplots()

    pred = all_predictions[best_name]

    ax2.scatter(y_test, pred, alpha=0.7)
    ax2.plot(
        [y_test.min(), y_test.max()],
        [y_test.min(), y_test.max()],
        linestyle="--"
    )

    ax2.set_xlabel("Actual Values")
    ax2.set_ylabel("Predicted Values")
    ax2.set_title(f"Actual vs Predicted - {best_name}")

    st.pyplot(fig2)
    st.info(f"Selected model: **{best_name}** (lowest test RMSE). Metrics are from a fixed hold-out split.")

with tab2:
    st.subheader("Enter baseline feature values")
    st.write("Values use the normalized feature scale of the original scikit-learn dataset. Defaults are the dataset averages.")
    defaults = X.mean()
    cols = st.columns(2)
    values = {}
    for i, feature in enumerate(features):
        with cols[i % 2]:
            values[feature] = st.number_input(feature, value=float(defaults[feature]), format="%.4f", step=0.01)
    if st.button("Predict progression score", type="primary"):
        row = pd.DataFrame([values], columns=features)
        prediction = float(best_model.predict(row)[0])
        st.metric("Predicted progression measure", f"{prediction:.1f}")
        result_df = pd.DataFrame({
            "Predicted Progression": [prediction],
            "Selected Model": [best_name]
        })

        csv = result_df.to_csv(index=False).encode("utf-8")

        st.download_button(
            label="Download Prediction Result",
            data=csv,
            file_name="diabetes_prediction.csv",
            mime="text/csv"
        )
        st.caption("This is a model estimate on the dataset's target scale, not a diagnosis, health risk score, or treatment recommendation.")

with tab3:
    st.subheader("Permutation feature importance")
    with st.spinner("Calculating feature importance..."):
        importance = permutation_importance(best_model, X_test, y_test, n_repeats=10, random_state=42, scoring="neg_mean_squared_error")
    imp = pd.DataFrame({"Feature": features, "Importance": importance.importances_mean}).sort_values("Importance")
    fig, ax = plt.subplots()
    ax.barh(imp["Feature"], imp["Importance"])
    ax.set_xlabel("Decrease in negative MSE when feature is shuffled")
    ax.set_title("Permutation importance on test data")
    st.pyplot(fig)
    st.write("Importance describes model dependence, not causation.")

st.divider()
st.caption("Built with Python, pandas, scikit-learn, Matplotlib and Streamlit.")
