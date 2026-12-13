
import pandas as pd
import joblib
import xgboost as xgb
import mlflow
import mlflow.sklearn

from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import make_column_transformer
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import (
    classification_report,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

# Load Data
Xtrain = pd.read_csv("Xtrain.csv")
Xtest = pd.read_csv("Xtest.csv")

ytrain = pd.read_csv("ytrain.csv").squeeze()
ytest = pd.read_csv("ytest.csv").squeeze()

# Feature Groups
numeric_features = [
    "Age",
    "CityTier",
    "NumberOfPersonVisiting",
    "PreferredPropertyStar",
    "NumberOfTrips",
    "Passport",
    "OwnCar",
    "NumberOfChildrenVisiting",
    "MonthlyIncome"
]

categorical_features = [
    "TypeofContact",
    "Occupation",
    "Gender",
    "MaritalStatus",
    "Designation"
]

# Class Imbalance Handling
class_weight = ytrain.value_counts()[0] / ytrain.value_counts()[1]

# Preprocessing Pipeline
preprocessor = make_column_transformer(
    (StandardScaler(), numeric_features),
    (OneHotEncoder(handle_unknown="ignore"), categorical_features),
)

# Trying our XGBoost Model
model = xgb.XGBClassifier(
    random_state=42,
    scale_pos_weight=class_weight,
    eval_metric="logloss"
)

# Pipeline
pipeline = make_pipeline(preprocessor, model)

# Hyperparameter Grid
param_grid = {
    "xgbclassifier__n_estimators": [50, 100],
    "xgbclassifier__max_depth": [2, 3],
    "xgbclassifier__learning_rate": [0.05, 0.1],
}

# MLflow Experiment
mlflow.set_experiment("Tourism Package Prediction")

with mlflow.start_run():

    grid = GridSearchCV(
        pipeline,
        param_grid,
        cv=5,
        scoring="recall",
        n_jobs=-1
    )

    grid.fit(Xtrain, ytrain)

    best_model = grid.best_estimator_

    preds = best_model.predict(Xtest)

    accuracy = accuracy_score(ytest, preds)
    precision = precision_score(ytest, preds)
    recall = recall_score(ytest, preds)
    f1 = f1_score(ytest, preds)

    # Log Parameters
    mlflow.log_params(grid.best_params_)

    # Log Metrics
    mlflow.log_metric("accuracy", accuracy)
    mlflow.log_metric("precision", precision)
    mlflow.log_metric("recall", recall)
    mlflow.log_metric("f1_score", f1)

    # Log Model
    mlflow.sklearn.log_model(
        best_model,
        artifact_path="model",
        registered_model_name="TourismPackagePredictionModel"
    )

    print("Best Parameters:")
    print(grid.best_params_)

    print("\nClassification Report:")
    print(classification_report(ytest, preds))

    print(f"\nAccuracy : {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall   : {recall:.4f}")
    print(f"F1 Score : {f1:.4f}")

# Save Local Model
joblib.dump(
    best_model,
    "tourism_project/deployment/best_tourism_model_v1.joblib"
)

print("Model saved to tourism_project/deployment/best_tourism_model_v1.joblib")
