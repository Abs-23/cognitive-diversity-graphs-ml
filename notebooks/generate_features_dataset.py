import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from xgboost import XGBClassifier
from sklearn.preprocessing import LabelEncoder

# Load label encoder
label_encoder = joblib.load("models/label_encoder.pkl")
class_names = label_encoder.classes_

# Load test data
X_test = pd.read_csv("data/processed/X_test.csv")
y_test = pd.read_csv("data/processed/y_test.csv").squeeze()  # Series

# Create output folder
os.makedirs("data/graphs", exist_ok=True)

# Load models
models = {
    "logistic_regression": joblib.load("models/logistic_regression.pkl"),
    "random_forest": joblib.load("models/random_forest.pkl"),
    "svm": joblib.load("models/svm.pkl"),
    "xgboost": joblib.load("models/xgboost.pkl"),
}

accuracies = {}

# Evaluate each model
for name, model in models.items():
    print(f"\n📌 Evaluating {name.replace('_', ' ').title()}")
    
    y_pred = model.predict(X_test)
    y_test_labels = label_encoder.inverse_transform(y_test)
    y_pred_labels = label_encoder.inverse_transform(y_pred)
    
    acc = accuracy_score(y_test_labels, y_pred_labels)
    accuracies[name] = acc
    print(f"✅ Accuracy: {acc:.4f}")
    print("📊 Classification Report:")
    print(classification_report(y_test_labels, y_pred_labels))

    # Save confusion matrix
    cm = confusion_matrix(y_test_labels, y_pred_labels, labels=class_names)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=class_names, yticklabels=class_names)
    plt.title(f"{name.replace('_', ' ').title()} - Confusion Matrix")
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")

    filename = f"data/graphs/confusion_matrix_{name}.png"
    plt.savefig(filename)
    plt.close()
    print(f"✅ Saved {filename}")

# Plot model comparison
plt.figure(figsize=(8, 6))
model_names = [name.replace("_", " ").title() for name in accuracies.keys()]
acc_values = list(accuracies.values())

sns.barplot(x=model_names, y=acc_values, palette="viridis")
plt.ylabel("Accuracy")
plt.ylim(0, 1.05)
plt.title("Model Accuracy Comparison")

plot_file = "data/graphs/model_accuracy_comparison.png"
plt.savefig(plot_file)
plt.close()
print(f"✅ Saved {plot_file}")
