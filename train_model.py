"""
train_model.py - Disease Prediction Model Training with MLflow Tracking

Trains a RandomForestClassifier on symptom data and logs everything to MLflow.
"""

import os
import pandas as pd
import joblib
import mlflow
import mlflow.sklearn
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import LabelEncoder


def main():
    # ── 1. Load Dataset ──────────────────────────────────────────────────
    data_path = os.path.join(os.path.dirname(__file__), "dataset", "disease_dataset.csv")
    df = pd.read_csv(data_path)
    print(f"✅ Dataset loaded: {df.shape[0]} rows, {df.shape[1]} columns")

    # ── 2. Prepare Features & Labels ─────────────────────────────────────
    feature_columns = [
        "fever", "cough", "headache", "fatigue", "nausea",
        "vomiting", "diarrhea", "body_pain", "rash", "sore_throat",
    ]
    X = df[feature_columns]
    y = df["disease"]

    # Encode disease labels
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)

    # Save the label encoder for inference
    encoder_path = os.path.join(os.path.dirname(__file__), "label_encoder.pkl")
    joblib.dump(label_encoder, encoder_path)
    print(f"✅ Label encoder saved to {encoder_path}")

    # ── 3. Train/Test Split ──────────────────────────────────────────────
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
    )
    print(f"   Train size: {len(X_train)}  |  Test size: {len(X_test)}")

    # ── 4. MLflow Experiment Setup ───────────────────────────────────────
    mlflow.set_experiment("Disease Prediction")

    with mlflow.start_run(run_name="RandomForest_v1"):
        # Model hyperparameters
        n_estimators = 100
        max_depth = 10
        random_state = 42

        # Log parameters
        mlflow.log_param("n_estimators", n_estimators)
        mlflow.log_param("max_depth", max_depth)
        mlflow.log_param("random_state", random_state)
        mlflow.log_param("test_size", 0.2)
        mlflow.log_param("features", ", ".join(feature_columns))

        # ── 5. Train the Model ───────────────────────────────────────────
        model = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=random_state,
        )
        model.fit(X_train, y_train)

        # ── 6. Evaluate ─────────────────────────────────────────────────
        y_pred = model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)

        print(f"\n📊 Model Accuracy: {accuracy:.4f}")
        print("\nClassification Report:")
        print(classification_report(
            y_test, y_pred, target_names=label_encoder.classes_
        ))

        # Log metrics
        mlflow.log_metric("accuracy", accuracy)

        # Log the model
        mlflow.sklearn.log_model(model, "random_forest_model")

        print(f"✅ MLflow run logged successfully (accuracy={accuracy:.4f})")

    # ── 7. Save Model Locally ────────────────────────────────────────────
    model_path = os.path.join(os.path.dirname(__file__), "model.pkl")
    joblib.dump(model, model_path)
    print(f"✅ Model saved to {model_path}")


if __name__ == "__main__":
    main()
