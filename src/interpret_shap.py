# interpret_shap.py

import shap
import pandas as pd
import joblib
import numpy as np
from xgboost import XGBClassifier
import os
import matplotlib.pyplot as plt

# Load test data and model
X_test = pd.read_csv("data/processed/X_test.csv")
xgb_model = joblib.load("models/xgboost.pkl")
label_encoder = joblib.load("models/label_encoder.pkl")

# Feature and class names
feature_names = [
    "avg_clustering",
    "avg_shortest_path_length",
    "mean_degree_centrality",
    "mean_betweenness_centrality",
    "modularity",
    "rich_club_coefficient",
    "density"
]
class_names = label_encoder.classes_


# Output folder
os.makedirs("data/graphs", exist_ok=True)

# Compute SHAP values
explainer = shap.Explainer(xgb_model, feature_names=feature_names)
shap_values = explainer(X_test)

# ✅ SHAP Summary Plot with persona labels
plt.figure()
shap.summary_plot(shap_values, X_test, feature_names=feature_names, class_names=class_names, show=False)
plt.title("SHAP Summary Plot (XGBoost)")
plt.savefig("data/graphs/shap_summary_plot.png", bbox_inches="tight")
plt.close()

# ✅ Manual Bar Plot (mean absolute SHAP values across classes)
# Convert to NumPy array if needed and compute global importance
mean_abs_shap = np.abs(shap_values.values).mean(axis=0).mean(axis=0)

# Plot manually
plt.figure(figsize=(10, 6))
sorted_idx = np.argsort(mean_abs_shap)[::-1]
sorted_features = [feature_names[i] for i in sorted_idx]
sorted_values = mean_abs_shap[sorted_idx]

plt.barh(sorted_features, sorted_values, color="skyblue")
plt.xlabel("Mean |SHAP Value| (Global Feature Importance)")
plt.title("SHAP Feature Importance (Bar Plot)")
plt.gca().invert_yaxis()
plt.tight_layout()
plt.savefig("data/graphs/shap_bar_plot.png")
plt.close()

print("✅ SHAP summary + bar plots saved with correct persona names.")
