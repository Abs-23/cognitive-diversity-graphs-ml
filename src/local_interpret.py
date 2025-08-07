# src/local_interpret.py

import os
import pandas as pd
import shap
import joblib
import matplotlib.pyplot as plt
from xgboost import XGBClassifier
from sklearn.preprocessing import LabelEncoder

# Ensure output folder exists
os.makedirs("data/graphs", exist_ok=True)

# Load test data
X_test = pd.read_csv("data/processed/X_test.csv")
y_test = pd.read_csv("data/processed/y_test.csv").squeeze()

# Load label encoder and decode class indices to persona names
label_encoder: LabelEncoder = joblib.load("models/label_encoder.pkl")
persona_names = label_encoder.classes_

# Load trained model
model: XGBClassifier = joblib.load("models/xgboost.pkl")

# Create SHAP explainer and calculate SHAP values
explainer = shap.TreeExplainer(model)
shap_values = explainer(X_test)

# Get feature names as list of strings
feature_names = [str(col) for col in X_test.columns]

# Generate local SHAP bar plots for each persona
for class_index, persona in enumerate(persona_names):
    # Get test samples of this persona
    indices = [i for i, label in enumerate(y_test) if label == class_index]
    if not indices:
        continue

    # Extract SHAP values for these samples
    class_shap_values = shap_values[indices]
    mean_abs_shap = abs(class_shap_values.values).mean(axis=0)

    # Sort feature importances
    sorted_indices = mean_abs_shap.argsort()[::-1]
    feature_names_list = feature_names
    sorted_features = [feature_names_list[i] for i in sorted_indices]
    sorted_importance = mean_abs_shap[sorted_indices]

    # Plot
    plt.figure(figsize=(10, 6))
    plt.barh(sorted_features, sorted_importance, color="skyblue")
    plt.xlabel("Mean |SHAP Value| (Local Feature Importance)")
    plt.title
