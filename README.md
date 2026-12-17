
# AI-Powered Predictive Maintenance System

An AI/ML-based predictive maintenance application that predicts potential machine failures using machine operating conditions and sensor measurements. The system uses a tuned Random Forest classifier and provides an interactive Streamlit dashboard for predictions and model insights.

## Project Overview

Unexpected machine failures can cause production delays, equipment damage, and increased maintenance costs.

This project uses machine learning to analyse machine operating data and estimate the possibility of machine failure before it occurs.

The application allows users to enter machine parameters and receive a failure prediction along with an estimated failure probability.

**Note:** This project uses the AI4I 2020 Predictive Maintenance Dataset, which is synthetic data designed to represent industrial machine conditions. It has not been validated using real factory equipment.

## Objectives

- Analyse machine operating conditions.
- Perform data cleaning and exploratory data analysis.
- Train and evaluate multiple machine learning models.
- Handle imbalanced classification data.
- Tune the Random Forest model using GridSearchCV.
- Predict potential machine failures.
- Build an interactive Streamlit dashboard.

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Pandas | Data manipulation |
| NumPy | Numerical operations |
| Matplotlib | Data visualization |
| Seaborn | Exploratory data analysis |
| Scikit-learn | Machine learning and preprocessing |
| Joblib | Model serialization |
| Streamlit | Interactive web application |

## Dataset

**Dataset:** AI4I 2020 Predictive Maintenance Dataset

- Total records: 10,000
- Total original columns: 14
- Target variable: `Machine failure`
- Normal machine records: 9,661
- Failure records: 339

### Input Features

The model uses six input features:

1. Machine Type
2. Air Temperature (K)
3. Process Temperature (K)
4. Rotational Speed (rpm)
5. Torque (Nm)
6. Tool Wear (min)

Identifier columns and failure-mode indicators are excluded to avoid data leakage.

## Project Workflow

1. Dataset loading and inspection.
2. Data cleaning and preprocessing.
3. Exploratory Data Analysis (EDA).
4. Feature selection and categorical encoding.
5. Stratified train-test splitting.
6. Machine learning model training.
7. Model evaluation and comparison.
8. Hyperparameter tuning using GridSearchCV.
9. Saving the trained machine learning pipeline.
10. Building the Streamlit dashboard.

## Machine Learning Models

The following classification algorithms were evaluated:

- Logistic Regression
- Decision Tree Classifier
- Random Forest Classifier

Random Forest achieved the best performance after hyperparameter tuning.

### Model Optimization

GridSearchCV was used with 5-fold cross-validation to identify suitable Random Forest hyperparameters.

Best parameters:

- `n_estimators`: 100
- `max_depth`: 15
- `min_samples_leaf`: 1
- `min_samples_split`: 2

## Model Performance

The tuned Random Forest model achieved the following results on the test dataset:

| Metric | Result |
|---|---:|
| Accuracy | 97.70% |
| Failure Precision | 66.67% |
| Failure Recall | 64.71% |
| Failure F1-Score | 65.67% |

### Confusion Matrix

| | Predicted Normal | Predicted Failure |
|---|---:|---:|
| Actual Normal | 1910 | 22 |
| Actual Failure | 24 | 44 |

The model correctly identified 44 out of 68 machine failure cases in the test set.

**Important:** Accuracy alone does not represent the model's ability to detect failures. Failure recall and F1-score are also important because missing a potential failure can be costly.

## Streamlit Dashboard

The application provides an interactive dashboard with:

- Machine parameter input fields.
- Machine failure prediction.
- Estimated failure probability.
- Input validation and error handling.
- Machine sensor overview.
- Model performance metrics.
- Feature importance visualization.
- Confusion matrix visualization.

## Project Structure

```text
ai_predictive_maintenance/
│
├── data/
│   └── ai4i2020.csv
│
├── main.py
├── app.py
├── predict.py
│
├── best_pipeline.pkl
├── confusion_matrix.pkl
│
└── README.md
```

## Installation and Setup

### 1. Navigate to the Project Folder

```bash
cd ai_predictive_maintenance
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

### 3. Activate the Virtual Environment

**Windows:**

```bash
.venv\Scripts\activate
```

### 4. Install Required Libraries

```bash
pip install pandas numpy matplotlib seaborn scikit-learn streamlit joblib
```

### 5. Train the Model

```bash
python main.py
```

This generates the trained model pipeline and confusion matrix files.

### 6. Run the Streamlit Application

```bash
streamlit run app.py
```

The application will open in your web browser.

## Future Enhancements

- Real-time machine sensor integration.
- Integration with IoT devices.
- Advanced anomaly detection.
- Model monitoring and performance tracking.
- Cloud deployment.
- Improved failure detection using additional machine learning techniques.

## Limitations

- The model is trained using a synthetic dataset.
- Predictions may not represent actual industrial machine behaviour.
- The model requires validation using real-world machine data before practical deployment.
- A high accuracy score does not guarantee that every machine failure will be detected.

## Conclusion

The AI-Powered Predictive Maintenance System demonstrates how machine learning can be applied to industrial maintenance problems.

By analysing machine operating conditions and predicting potential failures, this project provides a foundation for exploring intelligent and data-driven maintenance systems.

---

**Developed as an AI/ML Project**
