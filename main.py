
# ==========================================
# 1. IMPORT LIBRARIES
# ==========================================

import joblib
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_val_score,
    GridSearchCV
)

from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    confusion_matrix,
    classification_report
)


# ==========================================
# 2. LOAD DATASET
# ==========================================

df = pd.read_csv("data/ai4i2020.csv")

print("Dataset Shape:")
print(df.shape)


# ==========================================
# 3. REMOVE UNNECESSARY COLUMNS
# ==========================================

df = df.drop(columns=[
    "UDI",
    "Product ID",
    "TWF",
    "HDF",
    "PWF",
    "OSF",
    "RNF"
])


# ==========================================
# 4. SEPARATE FEATURES AND TARGET
# ==========================================

X = df.drop(columns=["Machine failure"])

y = df["Machine failure"]

print("\nInput Features:")
print(X.head())

print("\nTarget Distribution:")
print(y.value_counts())


# ==========================================
# 5. DEFINE NUMERICAL AND CATEGORICAL FEATURES
# ==========================================

numerical_features = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]"
]

categorical_features = [
    "Type"
]


# ==========================================
# 6. CREATE PREPROCESSING PIPELINE
# ==========================================

preprocessor = ColumnTransformer(

    transformers=[

        (
            "num",
            StandardScaler(),
            numerical_features
        ),

        (
            "cat",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_features
        )

    ]

)


# ==========================================
# 7. TRAIN-TEST SPLIT
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(

    X,
    y,
    test_size=0.20,
    random_state=21,
    stratify=y

)

print("\nTraining Features:", X_train.shape)
print("Testing Features:", X_test.shape)

print("\nTraining Target Distribution:")
print(y_train.value_counts())

print("\nTesting Target Distribution:")
print(y_test.value_counts())


# ==========================================
# 8. CREATE LOGISTIC REGRESSION PIPELINE
# ==========================================

lr_pipeline = Pipeline([

    ("preprocessor", preprocessor),

    ("classifier", LogisticRegression(
        class_weight="balanced",
        random_state=42,
        max_iter=1000
    ))

])


# ==========================================
# 9. TRAIN AND EVALUATE LOGISTIC REGRESSION
# ==========================================

lr_pipeline.fit(X_train, y_train)

lr_pred = lr_pipeline.predict(X_test)

print("\nLOGISTIC REGRESSION RESULTS")

print("\nClassification Report:")
print(classification_report(
    y_test,
    lr_pred,
    zero_division=0
))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, lr_pred))


# ==========================================
# 10. CREATE DECISION TREE PIPELINE
# ==========================================

dt_pipeline = Pipeline([

    ("preprocessor", preprocessor),

    ("classifier", DecisionTreeClassifier(
        class_weight="balanced",
        random_state=42,
        max_depth=5
    ))

])


# ==========================================
# 11. TRAIN AND EVALUATE DECISION TREE
# ==========================================

dt_pipeline.fit(X_train, y_train)

dt_pred = dt_pipeline.predict(X_test)

print("\nDECISION TREE RESULTS")

print("\nClassification Report:")
print(classification_report(
    y_test,
    dt_pred,
    zero_division=0
))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, dt_pred))


# ==========================================
# 12. CREATE RANDOM FOREST PIPELINE
# ==========================================

rf_pipeline = Pipeline([

    ("preprocessor", preprocessor),

    ("classifier", RandomForestClassifier(
        n_estimators=100,
        class_weight="balanced",
        random_state=42,
        max_depth=10
    ))

])


# ==========================================
# 13. TRAIN AND EVALUATE RANDOM FOREST
# ==========================================

rf_pipeline.fit(X_train, y_train)

rf_pred = rf_pipeline.predict(X_test)

print("\nRANDOM FOREST RESULTS")

print("\nClassification Report:")
print(classification_report(
    y_test,
    rf_pred,
    zero_division=0
))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, rf_pred))


# ==========================================
# 14. FEATURE IMPORTANCE
# ==========================================

rf_classifier = rf_pipeline.named_steps["classifier"]

feature_names = (
    rf_pipeline
    .named_steps["preprocessor"]
    .get_feature_names_out()
)

feature_importance = pd.Series(

    rf_classifier.feature_importances_,

    index=feature_names

).sort_values(ascending=False)

print("\nRANDOM FOREST FEATURE IMPORTANCE")

print(feature_importance)

plt.figure(figsize=(10, 6))

feature_importance.plot(kind="bar")

plt.title("Random Forest - Feature Importance")

plt.xlabel("Features")

plt.ylabel("Importance Score")

plt.xticks(rotation=45, ha="right")

plt.tight_layout()

plt.show()


# ==========================================
# 15. STRATIFIED CROSS-VALIDATION
# ==========================================

cv = StratifiedKFold(

    n_splits=5,

    shuffle=True,

    random_state=42

)

cv_scores = cross_val_score(

    rf_pipeline,

    X_train,

    y_train,

    cv=cv,

    scoring="f1",

    n_jobs=-1

)

print("\nRANDOM FOREST CROSS-VALIDATION SCORES")

print(cv_scores)

print("\nAverage Cross-Validation F1 Score:")

print(cv_scores.mean())


# ==========================================
# 16. HYPERPARAMETER TUNING
# ==========================================

param_grid = {

    "classifier__n_estimators": [100, 200],

    "classifier__max_depth": [5, 10, 15],

    "classifier__min_samples_split": [2, 5],

    "classifier__min_samples_leaf": [1, 2]

}

grid_search = GridSearchCV(

    estimator=Pipeline([

        ("preprocessor", preprocessor),

        ("classifier", RandomForestClassifier(

            class_weight="balanced",

            random_state=42

        ))

    ]),

    param_grid=param_grid,

    cv=cv,

    scoring="f1",

    n_jobs=-1,

    verbose=1

)

grid_search.fit(X_train, y_train)


print("\nBEST PARAMETERS")

print(grid_search.best_params_)

print("\nBEST CROSS-VALIDATION F1 SCORE")

print(grid_search.best_score_)


# ==========================================
# 17. EVALUATE TUNED RANDOM FOREST
# ==========================================

best_pipeline = grid_search.best_estimator_

tuned_pred = best_pipeline.predict(X_test)

print("\nTUNED RANDOM FOREST RESULTS")

print("\nClassification Report:")

print(classification_report(

    y_test,

    tuned_pred,

    zero_division=0

))

print("\nConfusion Matrix:")

print(confusion_matrix(y_test, tuned_pred))

# Save confusion matrix for Streamlit dashboard

cm = confusion_matrix(
    y_test,
    tuned_pred,
    labels=[0, 1]
)

joblib.dump(
    cm,
    "confusion_matrix.pkl"
)

print("Confusion Matrix Saved Successfully!")


# ==========================================
# 18. TUNED MODEL FEATURE IMPORTANCE
# ==========================================

best_classifier = best_pipeline.named_steps["classifier"]

best_feature_names = (
    best_pipeline
    .named_steps["preprocessor"]
    .get_feature_names_out()
)

best_feature_importance = pd.Series(

    best_classifier.feature_importances_,

    index=best_feature_names

).sort_values(ascending=False)

print("\nTUNED RANDOM FOREST FEATURE IMPORTANCE")

print(best_feature_importance)

plt.figure(figsize=(10, 6))

best_feature_importance.plot(kind="bar")

plt.title("Tuned Random Forest - Feature Importance")

plt.xlabel("Features")

plt.ylabel("Importance Score")

plt.xticks(rotation=45, ha="right")

plt.tight_layout()

plt.show()


# ==========================================
# 19. SAVE COMPLETE PIPELINE
# ==========================================

joblib.dump(
    best_pipeline,
    "best_pipeline.pkl"
)

print("\nComplete ML Pipeline Saved Successfully!")

print("Saved File: best_pipeline.pkl")
