import os
import joblib
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import LabelEncoder

# Ensure the folder exists
os.makedirs("data/graphs", exist_ok=True)

# Load test data
X_test = pd.read_csv("data/processed/X_test.csv")
y_test = pd.read_csv("data/processed/y_test.csv").squeeze()

# Load label encoder
label_encoder = joblib.load("models/label_encoder.pkl")
y_test_labels = label_encoder.transform(y_test)
class_names = [str(cls) for cls in label_encoder.classes_]

# Model filenames
model_files = {
    "Logistic Regression": "models/logistic_regression.pkl",
    "Random Forest": "models/random_forest.pkl",
    "SVM": "models/svm.pkl",
    "XGBoost": "models/xgboost.pkl"
}

accuracies = {}

for model_name, model_path in model_files.items():
    print(f"\n📌 Evaluating {model_name}")

    # Load model
    model = joblib.load(model_path)

    # Predict
    y_pred = model.predict(X_test)

    # Accuracy
    acc = accuracy_score(y_test_labels, y_pred)
    accuracies[model_name] = acc
    print(f"✅ Accuracy: {acc:.4f}")

    # Confusion matrix
    cm = confusion_matrix(y_test_labels, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=class_names, yticklabels=class_names)
    plt.title(f"{model_name} - Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    cm_path = f"data/graphs/{model_name.lower().replace(' ', '_')}_confusion_matrix.png"
    plt.savefig(cm_path)
    plt.close()
    print(f"🖼️ Saved confusion matrix to {cm_path}")

    # Classification report
    print("📊 Classification Report:")
    print(classification_report(y_test_labels, y_pred, target_names=class_names))

# Plot accuracy comparison
plt.figure(figsize=(8, 6))
sns.barplot(x=list(accuracies.keys()), y=list(accuracies.values()))
plt.ylabel("Accuracy")
plt.ylim(0, 1.05)
plt.title("Model Accuracy Comparison")
plt.xticks(rotation=45)
plt.tight_layout()
accuracy_plot_path = "data/graphs/model_accuracy_comparison.png"
plt.savefig(accuracy_plot_path)
plt.close()
print(f"\n📊 Saved model accuracy comparison plot to {accuracy_plot_path}")
