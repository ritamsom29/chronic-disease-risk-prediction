# ==========================================================
# Chronic Disease Risk Prediction – Diabetes
# Perfect & Clean Model Training Script
# ==========================================================

import pandas as pd
import numpy as np
import pickle

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier

# ----------------------------------------------------------
# 1. LOAD DATASET
# ----------------------------------------------------------
print("Loading dataset...")

df = pd.read_csv("dataset/diabetes.csv")

print("Dataset shape:", df.shape)

# ----------------------------------------------------------
# 2. FEATURE SELECTION
# ----------------------------------------------------------
features = [
    "Glucose",
    "BloodPressure",
    "BMI",
    "Age",
    "DiabetesPedigreeFunction"
]

target = "Outcome"

X = df[features].astype(float)   # 👈 FORCE FLOAT (FIXES WARNINGS)
y = df[target]

# ----------------------------------------------------------
# 3. HANDLE INVALID ZERO VALUES
# ----------------------------------------------------------
print("Cleaning invalid zero values...")

invalid_zero_columns = ["Glucose", "BloodPressure", "BMI"]

for col in invalid_zero_columns:
    X[col] = X[col].replace(0, np.nan)

X = X.fillna(X.median())

print("Data cleaning completed")

# ----------------------------------------------------------
# 4. FEATURE SCALING
# ----------------------------------------------------------
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ----------------------------------------------------------
# 5. TRAIN–TEST SPLIT (STRATIFIED)
# ----------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# ----------------------------------------------------------
# 6. MODEL DEFINITIONS
# ----------------------------------------------------------
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),

    "Random Forest": RandomForestClassifier(
        n_estimators=300,
        max_depth=8,
        class_weight="balanced",
        random_state=42
    ),

    "Gradient Boosting": GradientBoostingClassifier(
        n_estimators=150,
        learning_rate=0.05,
        max_depth=3,
        random_state=42
    )
}

# ----------------------------------------------------------
# 7. TRAIN & EVALUATE MODELS
# ----------------------------------------------------------
print("\nTraining models...\n")

best_model = None
best_accuracy = 0
best_model_name = ""

for name, model in models.items():
    print(f"Training {name}...")

    model.fit(X_train, y_train)
    preds = model.predict(X_test)

    acc = accuracy_score(y_test, preds)
    print(f"{name} Accuracy: {acc * 100:.2f}%\n")

    if acc > best_accuracy:
        best_accuracy = acc
        best_model = model
        best_model_name = name

# ----------------------------------------------------------
# 8. FINAL RESULT
# ----------------------------------------------------------
print("===================================")
print(f"Best Model Selected: {best_model_name}")
print(f"Final Accuracy: {best_accuracy * 100:.2f}%")
print("===================================")

# ----------------------------------------------------------
# 9. SAVE MODEL & SCALER
# ----------------------------------------------------------
pickle.dump(best_model, open("model/model.pkl", "wb"))
pickle.dump(scaler, open("model/scaler.pkl", "wb"))

print("Model and scaler saved successfully")
print("Training completed 🎉")
