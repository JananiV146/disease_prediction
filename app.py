"""
app.py - Flask Web Application for Disease Prediction

Loads the trained model and serves an HTML form for symptom-based prediction.
"""

import os
import joblib
import numpy as np
from flask import Flask, render_template, request

app = Flask(__name__)

# ── Load Model & Encoder ────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
model = joblib.load(os.path.join(BASE_DIR, "model.pkl"))
label_encoder = joblib.load(os.path.join(BASE_DIR, "label_encoder.pkl"))

SYMPTOM_LIST = [
    "fever", "cough", "headache", "fatigue", "nausea",
    "vomiting", "diarrhea", "body_pain", "rash", "sore_throat",
]


@app.route("/", methods=["GET"])
def index():
    """Render the symptom input form."""
    return render_template("index.html", symptoms=SYMPTOM_LIST, prediction=None)


@app.route("/predict", methods=["POST"])
def predict():
    """Accept symptoms from the form and return predicted disease."""
    # Build feature vector from checkbox values
    features = [int(request.form.get(symptom, 0)) for symptom in SYMPTOM_LIST]
    features_array = np.array(features).reshape(1, -1)

    # Predict
    prediction_encoded = model.predict(features_array)[0]
    prediction = label_encoder.inverse_transform([prediction_encoded])[0]

    return render_template(
        "index.html",
        symptoms=SYMPTOM_LIST,
        prediction=prediction,
        selected={s: request.form.get(s, "0") for s in SYMPTOM_LIST},
    )


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=True)
