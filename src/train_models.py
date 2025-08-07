# train_models.py

import os
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from xgboost import XGBClassifier
from sklearn.preprocessing import LabelEncoder
import joblib

# Create models directory if it doesn't exist
os.makedirs("models", exist_ok=True)

# Load training data
X_train = pd.read_csv("data/processed/X_train.csv")
y_train = pd.read_csv("data/processed/y_train.csv").squeeze()  # To get a Series

# Encode labels
label_encoder = LabelEncoder()
y_train_encoded = label_encoder.fit_transform(y_train)

# Save the label encoder for inverse transform later
joblib.dump(label_encoder, "models/label_encoder.pkl")

# Define models
models = {
    "logistic_regression": LogisticRegression(max_iter=1000),
    "random_forest": RandomForestClassifier(n_estimators=100),
    "svm": SVC(probability=True),
    "xgboost": XGBClassifier(eval_metric="mlogloss"),
}

# Train and save each model
for name, model in models.items():
    print(f"Training {name}...")
    model.fit(X_train, y_train_encoded)
    joblib.dump(model, f"models/{name}.pkl")
    print(f"✅ Saved {name}.pkl")

print("\n🎉 All models trained and saved to /models/")
