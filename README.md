# 📊 Diabetes Progression ML Explorer

An interactive Machine Learning dashboard developed using Python and Streamlit to analyze diabetes progression data, compare regression algorithms, and generate predictions.

## 🚀 Project Overview

The Diabetes Progression ML Explorer is an educational machine learning project that uses the built-in Diabetes dataset from Scikit-learn.

It trains and evaluates three regression algorithms and provides an interactive dashboard for model comparison, individual predictions, and feature importance analysis.

## ✨ Key Features

- Interactive and professional Streamlit dashboard
- Dataset exploration and preprocessing
- Training and evaluation of three ML models
- Model performance comparison
- Actual vs Predicted visualization
- Individual progression score prediction
- MAE, RMSE and R² evaluation metrics
- Permutation-based feature importance
- Downloadable prediction results in CSV format
- Downloadable model comparison report

## 🤖 Machine Learning Algorithms

1. Ridge Regression
2. Random Forest Regressor
3. Gradient Boosting Regressor

## 📂 Dataset Information

Dataset: Scikit-learn Diabetes Dataset

- Total samples: 442
- Input features: 10
- Training data: 80%
- Testing data: 20%
- Random state: 42

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Streamlit

## 📈 Model Evaluation

The models are evaluated using:

| Metric | Purpose |
|---|---|
| MAE | Mean Absolute Error |
| RMSE | Root Mean Squared Error |
| R² | Coefficient of Determination |

The dashboard compares model performance and identifies the best-performing model based on the lowest RMSE.

## 📁 Project Structure

```text
Diabetes-Progression-ML-explorer/
│
├── app.py
├── requirements.txt
├── README.md
└── .gitignore
```

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/Deepikadadwal11/Diabetes-Progression-ML-explorer.git
```

### 2. Open the project folder

```bash
cd Diabetes-Progression-ML-explorer
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the application

```bash
streamlit run app.py
```

The dashboard will open in your web browser.

## 🎯 Project Objective

The objective is to demonstrate practical implementation of regression algorithms, model evaluation, predictive analytics, and interactive data visualization using Python.

## ⚠️ Disclaimer

This project is developed strictly for educational and machine learning demonstration purposes. The predictions are estimates of the dataset's progression measure and must not be used for medical diagnosis or treatment decisions.

## 👩‍💻 Developer

**Deepika Dadwal**

GitHub: [Deepikadadwal11](https://github.com/Deepikadadwal11)

---

⭐ If you find this project interesting, feel free to explore the repository!