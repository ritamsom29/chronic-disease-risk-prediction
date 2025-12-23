from flask import Flask, render_template, request
import pickle
import numpy as np

app = Flask(__name__)

# --------------------------------------------------
# LOAD MODELS & SCALERS
# --------------------------------------------------
diabetes_model = pickle.load(open("model/model.pkl", "rb"))
diabetes_scaler = pickle.load(open("model/scaler.pkl", "rb"))

heart_model = pickle.load(open("model/heart_model.pkl", "rb"))
heart_scaler = pickle.load(open("model/heart_scaler.pkl", "rb"))

# --------------------------------------------------
# HOME
# --------------------------------------------------
@app.route("/")
def home():
    return render_template("index.html")

# --------------------------------------------------
# PREDICTION (DIABETES + HEART)
# --------------------------------------------------
@app.route("/predict", methods=["POST"])
def predict():
    try:
        disease = request.form.get("disease")

        # -------- DIABETES --------
        if disease == "diabetes":
            glucose = float(request.form.get("glucose", 0))
            bp = float(request.form.get("bp", 0))
            bmi = float(request.form.get("bmi", 0))
            age = float(request.form.get("age", 0))
            dpf = float(request.form.get("dpf", 0))

            data = np.array([[glucose, bp, bmi, age, dpf]])
            data = diabetes_scaler.transform(data)

            probability = diabetes_model.predict_proba(data)[0][1] * 100

        # -------- HEART DISEASE --------
        elif disease == "heart":
            age = float(request.form.get("h_age", 0))
            trestbps = float(request.form.get("trestbps", 0))
            chol = float(request.form.get("chol", 0))
            thalach = float(request.form.get("thalach", 0))
            cp = float(request.form.get("cp", 0))

            data = np.array([[age, trestbps, chol, thalach, cp]])
            data = heart_scaler.transform(data)

            probability = heart_model.predict_proba(data)[0][1] * 100

        else:
            return render_template("index.html", risk="Error", probability="Invalid selection")

        # -------- RISK LEVEL --------
        if probability < 30:
            risk = "Low Risk"
        elif probability < 60:
            risk = "Moderate Risk"
        else:
            risk = "High Risk"

        return render_template(
            "index.html",
            risk=risk,
            probability=f"{probability:.2f}%",
            selected_disease=disease
        )

    except Exception as e:
        return render_template("index.html", risk="Error", probability=str(e))

# --------------------------------------------------
# CHATBOT
# --------------------------------------------------
@app.route("/chat", methods=["POST"])
def chat():
    msg = request.form.get("message", "").lower()

    if "high risk" in msg:
        reply = "High risk means you should consult a doctor, follow a healthy diet, exercise regularly, and monitor health parameters."
    elif "moderate" in msg:
        reply = "Moderate risk suggests lifestyle improvements like regular exercise, balanced diet, and routine check-ups."
    elif "low risk" in msg:
        reply = "Low risk is good, but maintaining a healthy lifestyle is important to prevent future issues."
    elif "diabetes" in msg:
        reply = "Diabetes is a condition where blood sugar levels remain high due to insulin issues."
    elif "heart" in msg:
        reply = "Heart disease includes conditions affecting heart health, often linked to lifestyle and genetics."
    elif "what should i do" in msg or "suggest" in msg:
        reply = "General suggestions include exercise, healthy food, stress management, avoiding smoking, and medical check-ups."
    elif "diagnosis" in msg:
        reply = "This system is not a medical diagnosis tool. It is for educational and early risk assessment only."
    else:
        reply = "I can explain risk levels, provide lifestyle tips, and answer questions about diabetes and heart disease."

    return {"reply": reply}

# --------------------------------------------------
# RUN
# --------------------------------------------------
if __name__ == "__main__":
    app.run(debug=True)
