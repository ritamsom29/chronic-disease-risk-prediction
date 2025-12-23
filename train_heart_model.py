import pandas as pd
import numpy as np
import pickle

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# Load dataset
df = pd.read_csv("dataset/heart.csv")

# Select features
features = ["age", "trestbps", "chol", "thalach", "cp"]
X = df[features].astype(float)
y = df["target"]

# Handle missing values
X = X.fillna(X.median())

# Scale
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y
)

# Train model
model = RandomForestClassifier(
    n_estimators=200,
    max_depth=8,
    random_state=42
)
model.fit(X_train, y_train)

# Evaluate
acc = accuracy_score(y_test, model.predict(X_test))
print(f"Heart Disease Model Accuracy: {acc * 100:.2f}%")

# Save model & scaler
pickle.dump(model, open("model/heart_model.pkl", "wb"))
pickle.dump(scaler, open("model/heart_scaler.pkl", "wb"))
