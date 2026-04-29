# Fraud Detection Demo Console

This project is a full fraud detection demo with:

- A Flask backend for model training, metrics, and prediction APIs
- A modern frontend dashboard for workflow visualization and one-click real-case prediction
- Notebooks used for experimentation and pipeline development
- Real dataset CSV files tracked with Git LFS

## Project Structure

- `app.py` - Flask API server, training pipeline, and prediction endpoints
- `index.html` - Frontend layout and sections
- `style.css` - Frontend styling
- `script.js` - Frontend logic for API calls, charts, workflow states, and prediction buttons
- `CE1_IEEE_Fraud_Detection_FINAL.ipynb` - Notebook workflow (reference)
- `CE2_Credit_Card_Fraud_Detection.ipynb` - Notebook workflow (reference)
- `ieee_fraud_clean.csv` - Main processed dataset used by API
- `fraudTrain.csv`, `train_transaction.csv` - Large supporting datasets

## Features

- Start training from the UI
- Real-time progress tracking (`/api/status` polling)
- Model comparison cards (Accuracy, Precision, Recall, F1, AUC)
- ROC curve chart for all trained models
- Real-case predictor with three buttons:
  - Random Case
  - Review Case (fraud-focused sample)
  - Standard Case (legitimate-focused sample)
- Ensemble verdict + per-model prediction breakdown

## Models Used

- Logistic Regression
- KNN
- Random Forest
- XGBoost (or HistGradientBoosting fallback if XGBoost unavailable)

## Backend Pipeline Summary

The training flow in `app.py` follows these steps:

1. Load `ieee_fraud_clean.csv`
2. Compute dataset stats
3. Preprocess data:
   - Drop highly-missing columns
   - Encode categorical features
   - Fill missing values
   - Remove highly correlated columns
4. Train/test split (stratified)
5. Feature selection using Random Forest importance (top 40)
6. Scale features using `StandardScaler`
7. Handle imbalance using `SMOTE`
8. Train models and compute:
   - Accuracy
   - Precision
   - Recall
   - F1
   - ROC AUC
   - ROC curves

## API Endpoints

- `POST /api/train` - Start training in a background thread
- `GET /api/status` - Get current training status/progress
- `GET /api/dataset-stats` - Get overview counts and fraud rate
- `GET /api/metrics` - Get model metrics
- `GET /api/roc` - Get ROC curve points
- `GET /api/confusion-matrices` - Get confusion matrices
- `POST /api/predict` - Predict from manual feature payload
- `POST /api/predict-sample` - Predict using sampled transaction (`random`, `fraud`, `legitimate`)

## Frontend Flow

1. User clicks **Start Training**
2. Frontend calls `POST /api/train`
3. Frontend polls `GET /api/status`
4. Once ready, frontend loads:
   - Dataset stats
   - Model metrics
   - ROC curves
5. User clicks one of the 3 sample buttons
6. Frontend calls `POST /api/predict-sample`
7. UI shows:
   - Sample transaction summary
   - Actual label (if present)
   - Ensemble decision + confidence + votes
   - Individual model outputs

## Setup

## 1. Clone Repository

```bash
git clone https://github.com/shauraya15/fraud_detection.git
cd fraud_detection
```

## 2. Install Dependencies

Create and activate a virtual environment (recommended), then install:

```bash
pip install flask flask-cors numpy pandas scikit-learn imbalanced-learn joblib xgboost
```

If XGBoost install fails, the app still works using the fallback model.

## 3. Run the App

```bash
python app.py
```

Open in browser:

- `http://127.0.0.1:5000/`

## Notes on Large Files

This repository uses Git LFS for CSV files. Make sure Git LFS is installed before cloning/pulling large dataset files.

```bash
git lfs install
git lfs pull
```

## How To Explain In Demo / Viva

Use this short explanation:

"This is an end-to-end fraud detection demo. The frontend is a dashboard that communicates with a Flask backend API. When we click Start Training, backend training starts in a background thread, and frontend polls status to show live progress. After training, model metrics and ROC curves are loaded automatically. The three prediction buttons pick real transaction rows from the dataset: Random, fraud-focused Review, and legitimate-focused Standard. The system returns both ensemble prediction and per-model outputs, so we can compare model behavior and confidence in real time."

## Troubleshooting

- If UI shows offline/training required:
  - Ensure `python app.py` is running
  - Ensure browser is using `http://127.0.0.1:5000/`
- If training is slow:
  - This is expected with large datasets and multiple models
- If `POST /api/train` returns conflict:
  - Training is already in progress

## License

For academic/demo use.