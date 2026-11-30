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


# PAGE CONFIGURATION
st.set_page_config(
    page_title="Diabetes ML Explorer",
    page_icon="📊",
    layout="wide"
)

# CUSTOM CSS
st.markdown("""
<style>
.stApp {
    background-color: #F4F7FB;
}

[data-testid="stSidebar"] {
    background-color: #10243A;
}

[data-testid="stSidebar"] * {
    color: white !important;
}

.main-title {
    font-size: 34px;
    font-weight: 800;
    color: #142D4E;
    margin-bottom: 4px;
}

.subtitle {
    color: #64748B;
    font-size: 15px;
    margin-bottom: 25px;
}

.section-title {
    color: #142D4E;
    font-size: 23px;
    font-weight: 700;
}

.metric-card {
    background: white;
    padding: 20px;
    border-radius: 13px;
    border: 1px solid #E2E8F0;
    box-shadow: 0 3px 12px rgba(20,45,78,0.05);
}

.metric-label {
    color: #64748B;
    font-size: 14px;
}

.metric-value {
    color: #142D4E;
    font-size: 26px;
    font-weight: 800;
    margin-top: 5px;
}

.stButton > button {
    background-color: #167D9A;
    color: white;
    border-radius: 9px;
    border: none;
    padding: 10px 20px;
    font-weight: 600;
}

.stButton > button:hover {
    background-color: #105C78;
    color: white;
}

h1, h2, h3 {
    color: #142D4E;
}

[data-testid="stMetric"] {
    background: white;
    padding: 15px;
    border-radius: 12px;
    border: 1px solid #E2E8F0;
}

.stTabs [data-baseweb="tab"] {
    font-weight: 600;
}
</style>
""", unsafe_allow_html=True)


# HEADER
st.markdown(
    '<div class="main-title">📊 Diabetes Progression ML Explorer</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Machine Learning Analytics | Model Evaluation | Predictive Insights</div>',
    unsafe_allow_html=True
)

st.divider()


# DATASET
@st.cache_data
def load_data():
    data = load_diabetes(as_frame=True)
    return data.data, data.target, list(data.feature_names)


# MODEL TRAINING
@st.cache_resource
def train_models():

    X, y, features = load_data()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    models = {
        "Ridge Regression": make_pipeline(
            StandardScaler(),
            Ridge(alpha=1.0)
        ),

        "Random Forest": RandomForestRegressor(
            n_estimators=250,
            max_depth=5,
            min_samples_leaf=3,
            random_state=42,
            n_jobs=-1
        ),

        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=150,
            learning_rate=0.04,
            max_depth=2,
            random_state=42
        )
    }

    fitted = {}
    scores = []
    predictions = {}

    for name, model in models.items():

        model.fit(X_train, y_train)

        pred = model.predict(X_test)

        predictions[name] = pred
        fitted[name] = model

        scores.append({
            "Model": name,
            "MAE": mean_absolute_error(y_test, pred),
            "RMSE": mean_squared_error(y_test, pred) ** 0.5,
            "R²": r2_score(y_test, pred)
        })

    results = pd.DataFrame(scores)

    return X, y, features, X_test, y_test, fitted, results, predictions


X, y, features, X_test, y_test, models, results, predictions = train_models()

best_name = results.sort_values("RMSE").iloc[0]["Model"]
best_model = models[best_name]
best_metrics = results[results["Model"] == best_name].iloc[0]


# SIDEBAR
with st.sidebar:

    st.markdown("## 📊 ML EXPLORER")

    st.write("Diabetes Progression Analysis")

    st.divider()

    st.markdown("### Project Information")

    st.write("**Dataset:** Scikit-learn Diabetes")
    st.write("**Samples:** 442")
    st.write("**Features:** 10")
    st.write("**Algorithms:** 3")

    st.divider()

    st.markdown("### Technologies")

    st.write("🐍 Python")
    st.write("📚 Scikit-learn")
    st.write("📊 Pandas & NumPy")
    st.write("📈 Matplotlib")
    st.write("🖥️ Streamlit")

    st.divider()

    st.caption("Developed by Deepika Dadwal")


# TOP METRICS
c1, c2, c3, c4 = st.columns(4)

with c1:
    st.metric("Total Samples", len(X))

with c2:
    st.metric("Input Features", len(features))

with c3:
    st.metric("ML Models", len(models))

with c4:
    st.metric("Best Model", best_name)


st.divider()


# NAVIGATION TABS
tab1, tab2, tab3 = st.tabs([
    "📈 Model Analytics",
    "🔮 Prediction Studio",
    "🎯 Feature Insights"
])


# TAB 1: MODEL COMPARISON
with tab1:

    st.markdown(
        '<div class="section-title">Model Performance Analytics</div>',
        unsafe_allow_html=True
    )

    st.write("Compare the performance of three machine learning algorithms.")

    col1, col2, col3 = st.columns(3)

    col1.metric("Best Model", best_name)
    col2.metric("Best RMSE", f"{best_metrics['RMSE']:.2f}")
    col3.metric("Best R²", f"{best_metrics['R²']:.3f}")

    st.markdown("### Performance Comparison")

    st.dataframe(
        results.style.format({
            "MAE": "{:.2f}",
            "RMSE": "{:.2f}",
            "R²": "{:.3f}"
        }),
        use_container_width=True,
        hide_index=True
    )

    st.markdown("### Model RMSE Comparison")

    fig, ax = plt.subplots(figsize=(10, 4))

    ax.bar(
        results["Model"],
        results["RMSE"],
        color=["#167D9A", "#244D70", "#35A6A0"],
        width=0.55
    )

    ax.set_ylabel("RMSE")
    ax.set_title("Model Performance (Lower RMSE is Better)")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    st.pyplot(fig)
    plt.close(fig)

    st.divider()

    st.markdown("### Actual vs Predicted Analysis")

    pred = predictions[best_name]

    fig2, ax2 = plt.subplots(figsize=(10, 5))

    ax2.scatter(
        y_test,
        pred,
        alpha=0.7,
        color="#167D9A",
        edgecolors="white"
    )

    ax2.plot(
        [y_test.min(), y_test.max()],
        [y_test.min(), y_test.max()],
        linestyle="--",
        color="#E07A5F",
        label="Perfect Prediction"
    )

    ax2.set_xlabel("Actual Values")
    ax2.set_ylabel("Predicted Values")
    ax2.set_title(f"Actual vs Predicted - {best_name}")
    ax2.legend()

    st.pyplot(fig2)
    plt.close(fig2)

    st.download_button(
        "⬇ Download Model Comparison CSV",
        data=results.to_csv(index=False).encode("utf-8"),
        file_name="model_comparison.csv",
        mime="text/csv"
    )


# TAB 2: PREDICTION
with tab2:

    st.markdown(
        '<div class="section-title">Prediction Studio</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Enter the baseline dataset feature values to generate a model prediction."
    )

    st.info(
        "Input values use the normalized feature scale of the original dataset."
    )

    defaults = X.mean()

    with st.form("prediction_form"):

        st.markdown("### Patient Baseline Features")

        cols = st.columns(2)
        values = {}

        for i, feature in enumerate(features):

            with cols[i % 2]:

                values[feature] = st.number_input(
                    feature,
                    value=float(defaults[feature]),
                    format="%.4f",
                    step=0.01,
                    key=f"input_{feature}"
                )

        selected_model = st.selectbox(
            "Select Machine Learning Model",
            list(models.keys()),
            index=list(models.keys()).index(best_name)
        )

        submitted = st.form_submit_button(
            "🔮 Generate Prediction",
            use_container_width=True
        )

    if submitted:

        row = pd.DataFrame([values], columns=features)

        prediction = float(models[selected_model].predict(row)[0])

        st.success("Prediction generated successfully!")

        col1, col2 = st.columns(2)

        with col1:
            st.metric(
                "Predicted Progression Measure",
                f"{prediction:.2f}"
            )

        with col2:
            st.metric("Selected Model", selected_model)

        result_df = pd.DataFrame({
            "Selected Model": [selected_model],
            "Predicted Progression": [prediction]
        })

        st.download_button(
            "⬇ Download Prediction Result",
            data=result_df.to_csv(index=False).encode("utf-8"),
            file_name="diabetes_prediction.csv",
            mime="text/csv"
        )

        st.caption(
            "Educational ML estimate only. Not a diagnosis, health risk score, "
            "or treatment recommendation."
        )


# TAB 3: FEATURE IMPORTANCE
with tab3:

    st.markdown(
        '<div class="section-title">Feature Importance Analysis</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Understand which input features the selected model depends on most."
    )

    with st.spinner("Calculating feature importance..."):

        importance = permutation_importance(
            best_model,
            X_test,
            y_test,
            n_repeats=10,
            random_state=42,
            scoring="neg_mean_squared_error"
        )

    imp = pd.DataFrame({
        "Feature": features,
        "Importance": importance.importances_mean
    }).sort_values("Importance")

    fig3, ax3 = plt.subplots(figsize=(10, 6))

    ax3.barh(
        imp["Feature"],
        imp["Importance"],
        color="#167D9A"
    )

    ax3.set_xlabel("Permutation Importance")
    ax3.set_title("Feature Importance Ranking")

    ax3.spines["top"].set_visible(False)
    ax3.spines["right"].set_visible(False)

    st.pyplot(fig3)
    plt.close(fig3)

    st.dataframe(
        imp.sort_values("Importance", ascending=False).reset_index(drop=True),
        use_container_width=True,
        hide_index=True
    )

    st.info(
        "Feature importance describes model dependence, not causation."
    )


# FOOTER
st.divider()

st.markdown(
    "<center style='color:#64748B;'>"
    "Diabetes Progression ML Explorer | Built with Python & Streamlit"
    "</center>",
    unsafe_allow_html=True
)

st.caption(
    "For educational and research purposes only. "
    "Predictions are not medical advice."
)