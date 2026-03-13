# Disease Prediction MLOps

AI-powered disease prediction based on symptoms, built with **Scikit-learn**, **MLflow**, **Flask**, and **Docker**.

---

## 📁 Project Structure

```
disease-prediction-mlops/
├── app.py                       # Flask web application
├── train_model.py               # Model training + MLflow logging
├── requirements.txt             # Python dependencies
├── Dockerfile                   # Container build
├── model.pkl                    # Trained model (generated)
├── label_encoder.pkl            # Label encoder (generated)
├── dataset/
│   └── disease_dataset.csv      # Symptom-disease dataset
└── templates/
    └── index.html               # Web UI
```

---

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Train the Model

```bash
python train_model.py
```

This will:
- Train a RandomForest model on the symptom dataset
- Log parameters, metrics, and the model to **MLflow**
- Save `model.pkl` and `label_encoder.pkl`

### 3. Run the Flask App

```bash
python app.py
```

Open [http://localhost:5000](http://localhost:5000) in your browser.

---

## 📊 MLflow Tracking

After training, launch the MLflow UI to inspect experiments:

```bash
mlflow ui
```

Open [http://localhost:5000](http://localhost:5000) (default MLflow port). You'll see the **"Disease Prediction"** experiment with logged parameters, accuracy metric, and the serialized model artifact.

---

## 🐳 Docker

### Build the Image

```bash
docker build -t disease-prediction-app .
```

### Run the Container

```bash
docker run -p 5000:5000 disease-prediction-app
```

The app will be available at [http://localhost:5000](http://localhost:5000).

---

## 🚂 Deploy on Railway

1. **Push to GitHub**:

   ```bash
   git init
   git add .
   git commit -m "Initial commit — Disease Prediction MLOps"
   git branch -M main
   git remote add origin https://github.com/<your-username>/disease-prediction-mlops.git
   git push -u origin main
   ```

2. **Deploy on Railway**:
   - Go to [railway.app](https://railway.app) and sign in with GitHub
   - Click **"New Project"** → **"Deploy from GitHub Repo"**
   - Select your repository
   - Railway auto-detects the `Dockerfile` and builds
   - The `PORT` environment variable is automatically provided by Railway

3. **Access your app** via the Railway-provided URL.

---

## 🛠 Tech Stack

| Component        | Technology           |
|------------------|----------------------|
| ML Model         | Scikit-learn (RandomForest) |
| Experiment Tracking | MLflow            |
| Web Framework    | Flask                |
| Serialization    | Joblib               |
| Containerization | Docker               |
| Deployment       | Railway              |

---

## 📝 License

MIT
