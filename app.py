"""
Fraud Detection Flask API
Mirrors the CE2_Credit_Card_Fraud_Detection notebook pipeline exactly.
"""

import os
import threading
import traceback
import time
from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS
import numpy as np
import pandas as pd
from joblib import parallel_backend
from sklearn.model_selection import train_test_split, StratifiedShuffleSplit
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix, roc_curve
)
from imblearn.over_sampling import SMOTE
try:
    import xgboost as xgb
except Exception:
    xgb = None
import warnings
warnings.filterwarnings("ignore")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
app = Flask(__name__)
CORS(app)

@app.route("/")
def serve_index():
    return send_from_directory(BASE_DIR, "index.html")

@app.route("/style.css")
def serve_css():
    return send_from_directory(BASE_DIR, "style.css")

@app.route("/script.js")
def serve_js():
    return send_from_directory(BASE_DIR, "script.js")

# ─── Global State ───────────────────────────────────────────────────────────────
STATE = {
    "status": "idle",          # idle | training | ready | error
    "progress": 0,
    "message": "",
    "metrics": {},
    "dataset_stats": {},
    "roc_data": {},
    "confusion_matrices": {},
    "feature_names": [],
    "error": None,
}

DATA_PATH = os.path.join(os.path.dirname(__file__), "ieee_fraud_clean.csv")

# Trained artefacts (kept in memory)
_scaler = None
_feature_cols = None
_models = {}
_sample_df = None

# ─── Helper ─────────────────────────────────────────────────────────────────────

def _set_state(**kwargs):
    STATE.update(kwargs)


def _safe_float(value, default=0.0):
    try:
        if pd.isna(value):
            return float(default)
        return float(value)
    except Exception:
        return float(default)


def _predict_from_feature_map(data):
    if _scaler is None or not _feature_cols or not _models:
        raise RuntimeError("Models are not ready")

    row = [_safe_float(data.get(f, 0.0)) for f in _feature_cols]
    X = np.array(row).reshape(1, -1)
    X_sc = _scaler.transform(X)

    results = {}
    for name, model in _models.items():
        pred = int(model.predict(X_sc)[0])
        if hasattr(model, "predict_proba"):
            prob = float(model.predict_proba(X_sc)[0][1])
        elif hasattr(model, "decision_function"):
            margin = model.decision_function(X_sc)
            prob = float(1 / (1 + np.exp(-margin[0])))
        else:
            prob = 0.5
        results[name] = {"fraud": bool(pred), "probability": round(prob * 100, 2)}

    votes = sum(1 for r in results.values() if r["fraud"])
    ensemble_fraud = votes >= max(1, len(results) // 2)
    avg_prob = round(sum(r["probability"] for r in results.values()) / len(results), 2)

    return {
        "ensemble": {"fraud": ensemble_fraud, "probability": avg_prob, "votes": votes},
        "models": results,
    }


def _build_transaction_view(sample_row):
    amount = round(_safe_float(sample_row.get("TransactionAmt", 0.0), 0.0), 2)
    hour = int(round(_safe_float(sample_row.get("trans_hour", 0.0), 0.0)))
    day = int(round(_safe_float(sample_row.get("trans_day", 0.0), 0.0)))

    card_raw = sample_row.get("card4", "Unknown")
    if pd.isna(card_raw):
        card_raw = "Unknown"

    card_type = str(card_raw).strip() if str(card_raw).strip() else "Unknown"
    numeric_card_map = {
        0: "American Express",
        1: "Discover",
        2: "Mastercard",
        3: "Visa",
    }
    try:
        if card_type not in {"Unknown", ""}:
            card_num = int(float(card_type))
            card_type = numeric_card_map.get(card_num, f"Type {card_num}")
    except Exception:
        pass

    return {
        "amount": amount,
        "hour": hour,
        "day": day,
        "card_type": card_type.title(),
    }


def _load_dataset_stats():
    """Read only the stats we need for the Overview section — runs at startup."""
    try:
        df = pd.read_csv(DATA_PATH, usecols=["isFraud"] if True else None)
        # Try to get the column count without loading all data
        header = pd.read_csv(DATA_PATH, nrows=0)
        total_cols = len(header.columns)

        total = len(df)
        fraud_count = int(df["isFraud"].sum())
        legit_count = total - fraud_count
        STATE["dataset_stats"] = {
            "total_rows": total,
            "total_features": total_cols,
            "fraud_count": fraud_count,
            "legit_count": legit_count,
            "fraud_pct": round(fraud_count / total * 100, 2),
        }
    except Exception as exc:
        print(f"[startup] Could not pre-load dataset stats: {exc}")


def _training_pipeline():
    """Full pipeline mirroring CE2 notebook."""
    global _scaler, _feature_cols, _models, _sample_df
    try:
        # ── 1. Load data ──────────────────────────────────────────────────────
        _set_state(status="training", progress=5, message="Loading dataset…")
        df = pd.read_csv(DATA_PATH)

        # ── 2. Dataset stats ──────────────────────────────────────────────────
        total = len(df)
        fraud_count = int(df["isFraud"].sum())
        legit_count = total - fraud_count
        _set_state(
            dataset_stats={
                "total_rows": total,
                "total_features": df.shape[1],
                "fraud_count": fraud_count,
                "legit_count": legit_count,
                "fraud_pct": round(fraud_count / total * 100, 2),
            },
            progress=10,
            message="Dataset loaded. Preprocessing…",
        )

        # ── 3. Preprocessing ──────────────────────────────────────────────────
        target = "isFraud"
        drop_cols = [target]

        # Drop columns with >50% missing
        missing_frac = df.isnull().mean()
        high_missing = missing_frac[missing_frac > 0.5].index.tolist()
        drop_cols += high_missing

        df_clean = df.drop(columns=drop_cols, errors="ignore")

        # Encode categoricals
        cat_cols = df_clean.select_dtypes(include=["object", "category"]).columns.tolist()
        le = LabelEncoder()
        for col in cat_cols:
            df_clean[col] = df_clean[col].astype(str)
            df_clean[col] = le.fit_transform(df_clean[col])

        df_clean = df_clean.fillna(df_clean.median(numeric_only=True))

        # Drop highly correlated features (>0.95)
        corr_matrix = df_clean.corr().abs()
        upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
        high_corr = [col for col in upper.columns if any(upper[col] > 0.95)]
        df_clean.drop(columns=high_corr, inplace=True, errors="ignore")

        readable_cols = [col for col in ["TransactionAmt", "trans_hour", "trans_day", "card4"] if col in df.columns]
        readable_df = df[readable_cols].copy()

        _set_state(progress=20, message="Correlation filtering done. Selecting features…")

        X = df_clean.values
        y = df[target].values
        feature_names = df_clean.columns.tolist()

        # ── 4. Train/test split ───────────────────────────────────────────────
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )

        # ── 5. Feature importance → top 40 ───────────────────────────────────
        _set_state(progress=25, message="Computing RF feature importance…")
        rf_selector = RandomForestClassifier(n_estimators=50, random_state=42, n_jobs=1)
        rf_selector.fit(X_train, y_train)
        importances = rf_selector.feature_importances_
        top40_idx = np.argsort(importances)[::-1][:40]
        top40_names = [feature_names[i] for i in top40_idx]
        _feature_cols = top40_names

        # Keep a compact real-transaction pool for sample-based predictions.
        # Features come from preprocessed data; display fields come from raw data.
        sample_pool = df_clean[top40_names].copy()
        for col in readable_df.columns:
            sample_pool[col] = readable_df[col].values
        sample_pool["isFraud"] = df[target].values
        _sample_df = sample_pool

        X_train = X_train[:, top40_idx]
        X_test = X_test[:, top40_idx]

        _set_state(progress=35, message="Top 40 features selected. Scaling…", feature_names=top40_names)

        # ── 6. StandardScaler ─────────────────────────────────────────────────
        scaler = StandardScaler()
        X_train_sc = scaler.fit_transform(X_train)
        X_test_sc = scaler.transform(X_test)
        _scaler = scaler

        # ── 7. SMOTE ─────────────────────────────────────────────────────────
        _set_state(progress=40, message="Applying SMOTE (sampling_strategy=0.3)…")
        smote = SMOTE(sampling_strategy=0.3, random_state=42)
        X_res, y_res = smote.fit_resample(X_train_sc, y_train)

        _set_state(progress=50, message="SMOTE complete. Training models…")

        # Cap training size for heavier models so the API remains responsive.
        # Keep class balance with stratified sampling.
        HEAVY_TRAIN_CAP = 120000
        if len(y_res) > HEAVY_TRAIN_CAP:
            sss_heavy = StratifiedShuffleSplit(n_splits=1, train_size=HEAVY_TRAIN_CAP, random_state=42)
            idx_heavy, _ = next(sss_heavy.split(X_res, y_res))
            X_heavy = X_res[idx_heavy]
            y_heavy = y_res[idx_heavy]
        else:
            X_heavy, y_heavy = X_res, y_res

        metrics = {}
        roc_data = {}
        conf_matrices = {}

        def _eval(name, model, X_tr, y_tr, X_te, y_te):
            _set_state(message=f"Training {name}…")
            try:
                model.fit(X_tr, y_tr)
            except ModuleNotFoundError as fit_exc:
                # Some Windows Store Python setups trigger a multiprocessing
                # bug in joblib that tries to import _posixsubprocess.
                if "_posixsubprocess" not in str(fit_exc):
                    raise
                _set_state(message=f"Retrying {name} with thread backend…")
                with parallel_backend("threading", n_jobs=1):
                    model.fit(X_tr, y_tr)
            _models[name] = model
            y_pred = model.predict(X_te)
            if hasattr(model, "predict_proba"):
                y_prob = model.predict_proba(X_te)[:, 1]
            else:
                y_prob = model.decision_function(X_te)
                y_prob = (y_prob - y_prob.min()) / (y_prob.max() - y_prob.min() + 1e-9)

            acc = round(accuracy_score(y_te, y_pred) * 100, 2)
            prec = round(precision_score(y_te, y_pred, zero_division=0) * 100, 2)
            rec = round(recall_score(y_te, y_pred, zero_division=0) * 100, 2)
            f1 = round(f1_score(y_te, y_pred, zero_division=0) * 100, 2)
            auc = round(roc_auc_score(y_te, y_prob) * 100, 2)
            cm = confusion_matrix(y_te, y_pred).tolist()
            fpr, tpr, _ = roc_curve(y_te, y_prob)

            metrics[name] = {"accuracy": acc, "precision": prec, "recall": rec, "f1": f1, "auc": auc}
            roc_data[name] = {"fpr": fpr.tolist(), "tpr": tpr.tolist()}
            conf_matrices[name] = cm

        # ── 8. Logistic Regression ────────────────────────────────────────────
        _set_state(progress=55, message="Training Logistic Regression…")
        lr = LogisticRegression(max_iter=600, random_state=42, n_jobs=1)
        _eval("Logistic Regression", lr, X_heavy, y_heavy, X_test_sc, y_test)
        _set_state(progress=63, message="Logistic Regression complete.")

        # ── 9. KNN (15k stratified sample) ────────────────────────────────────
        sss = StratifiedShuffleSplit(n_splits=1, train_size=15000, random_state=42)
        idx_knn, _ = next(sss.split(X_res, y_res))
        X_knn = X_res[idx_knn]
        y_knn = y_res[idx_knn]
        _set_state(progress=68, message="Training KNN…")
        knn = KNeighborsClassifier(n_neighbors=5, n_jobs=1)
        _eval("KNN", knn, X_knn, y_knn, X_test_sc, y_test)
        _set_state(progress=75, message="KNN complete.")

        # ── 10. Random Forest ─────────────────────────────────────────────────
        _set_state(progress=80, message="Training Random Forest…")
        rf = RandomForestClassifier(n_estimators=80, random_state=42, n_jobs=1)
        _eval("Random Forest", rf, X_heavy, y_heavy, X_test_sc, y_test)
        _set_state(progress=88, message="Random Forest complete.")

        # ── 11. XGBoost ───────────────────────────────────────────────────────
        _set_state(progress=92, message="Training XGBoost…")
        if xgb is not None:
            try:
                xgb_model = xgb.XGBClassifier(
                    n_estimators=70, random_state=42, eval_metric="logloss",
                    use_label_encoder=False, n_jobs=1, verbosity=0
                )
                _eval("XGBoost", xgb_model, X_heavy, y_heavy, X_test_sc, y_test)
            except Exception as xgb_exc:
                _set_state(message=f"XGBoost unavailable ({xgb_exc}). Using fallback model…")
                fallback_model = HistGradientBoostingClassifier(random_state=42, max_iter=150)
                _eval("XGBoost", fallback_model, X_heavy, y_heavy, X_test_sc, y_test)
        else:
            _set_state(message="XGBoost not installed. Using fallback model…")
            fallback_model = HistGradientBoostingClassifier(random_state=42, max_iter=150)
            _eval("XGBoost", fallback_model, X_heavy, y_heavy, X_test_sc, y_test)
        _set_state(progress=95)

        _set_state(
            status="ready",
            progress=100,
            message="All models trained successfully!",
            metrics=metrics,
            roc_data=roc_data,
            confusion_matrices=conf_matrices,
            error=None,
        )

    except Exception as exc:
        _set_state(status="error", error=traceback.format_exc(), message=str(exc))


# ─── Routes ─────────────────────────────────────────────────────────────────────

@app.route("/api/status")
def api_status():
    return jsonify({
        "status": STATE["status"],
        "progress": STATE["progress"],
        "message": STATE["message"],
        "error": STATE["error"],
    })


@app.route("/api/train", methods=["POST"])
def api_train():
    if STATE["status"] == "training":
        return jsonify({"error": "Training already in progress"}), 409
    thread = threading.Thread(target=_training_pipeline, daemon=True)
    thread.start()
    return jsonify({"message": "Training started"})


@app.route("/api/metrics")
def api_metrics():
    if STATE["status"] != "ready":
        return jsonify({"error": "Models not trained yet"}), 425
    return jsonify(STATE["metrics"])


@app.route("/api/dataset-stats")
def api_dataset_stats():
    if not STATE["dataset_stats"]:
        return jsonify({"error": "Not loaded yet"}), 425
    return jsonify(STATE["dataset_stats"])


@app.route("/api/roc")
def api_roc():
    if STATE["status"] != "ready":
        return jsonify({"error": "Models not trained yet"}), 425
    return jsonify(STATE["roc_data"])


@app.route("/api/confusion-matrices")
def api_confusion_matrices():
    if STATE["status"] != "ready":
        return jsonify({"error": "Models not trained yet"}), 425
    return jsonify(STATE["confusion_matrices"])


@app.route("/api/predict", methods=["POST"])
def api_predict():
    if STATE["status"] != "ready":
        return jsonify({"error": "Models not trained yet"}), 425

    data = request.get_json()
    if not data:
        return jsonify({"error": "No input data"}), 400

    try:
        return jsonify(_predict_from_feature_map(data))
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


@app.route("/api/predict-sample", methods=["POST"])
def api_predict_sample():
    if STATE["status"] != "ready":
        return jsonify({"error": "Models not trained yet"}), 425
    if _sample_df is None or len(_sample_df) == 0:
        return jsonify({"error": "Sample pool not available"}), 500

    body = request.get_json(silent=True) or {}
    sample_type = str(body.get("type", "random")).strip().lower()
    if sample_type not in {"random", "fraud", "legitimate"}:
        return jsonify({"error": "type must be random, fraud, or legitimate"}), 400

    try:
        if sample_type == "fraud" and "isFraud" in _sample_df.columns:
            pool = _sample_df[_sample_df["isFraud"] == 1]
            if pool.empty:
                return jsonify({"error": "No fraud rows available"}), 404
        elif sample_type == "legitimate" and "isFraud" in _sample_df.columns:
            pool = _sample_df[_sample_df["isFraud"] == 0]
            if pool.empty:
                return jsonify({"error": "No legitimate rows available"}), 404
        else:
            pool = _sample_df

        sample_row = pool.sample(n=1).iloc[0]

        feature_payload = {
            name: _safe_float(sample_row.get(name, 0.0), 0.0)
            for name in _feature_cols
        }
        prediction = _predict_from_feature_map(feature_payload)

        actual = None
        if "isFraud" in sample_row.index:
            actual = "Fraud" if int(_safe_float(sample_row.get("isFraud"), 0)) == 1 else "Legitimate"

        return jsonify({
            "sample_type": sample_type,
            "transaction": _build_transaction_view(sample_row),
            "actual_label": actual,
            "prediction": prediction["ensemble"],
            "models": prediction["models"],
        })
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


@app.route("/api/feature-names")
def api_feature_names():
    return jsonify({"features": STATE["feature_names"]})


if __name__ == "__main__":
    # Pre-load dataset stats in background so the Overview shows immediately
    threading.Thread(target=_load_dataset_stats, daemon=True).start()
    app.run(debug=False, port=5000)
