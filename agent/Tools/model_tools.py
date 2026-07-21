import pandas as pd
import numpy as np
from pathlib import Path
import joblib
import pickle
import io

BASE_DIR = Path(__file__).resolve().parent.parent.parent
MODEL_DIR = BASE_DIR / "model" / "saved"


def signed_log1p(X):
    return np.sign(X) * np.log1p(np.abs(X))


class _FixedUnpickler(pickle.Unpickler):
    """
    Custom unpickler that remaps stale ``__main__.signed_log1p`` references
    (created when the training script was run directly) to this module's
    ``signed_log1p``, which is always importable.
    """
    def find_class(self, module, name):
        if name == "signed_log1p":
            # Redirect to the canonical, importable location.
            return signed_log1p
        return super().find_class(module, name)


def load_pkl(path):
    if not path.exists():
        raise FileNotFoundError(f"Fichier introuvable : {path}")
    # Use joblib for normal files; fall back to our custom unpickler only
    # when the stale __main__ reference causes an AttributeError.
    try:
        return joblib.load(path)
    except AttributeError as exc:
        if "signed_log1p" not in str(exc):
            raise
        # Re-load using the patching unpickler via pickle directly.
        # joblib compresses with zlib by default; handle both cases.
        try:
            import zlib
            with open(path, "rb") as fh:
                raw = fh.read()
            try:
                data = zlib.decompress(raw)
            except zlib.error:
                data = raw
            return _FixedUnpickler(io.BytesIO(data)).load()
        except Exception:
            # Last resort: patch __main__ and retry joblib
            import sys
            sys.modules["__main__"].signed_log1p = signed_log1p  # type: ignore[attr-defined]
            return joblib.load(path)

isolation_model = load_pkl(MODEL_DIR / "isolation_forest_anomaly.pkl")
isolation_features = load_pkl(MODEL_DIR / "isolation_feature_columns.pkl")
isolation_threshold = load_pkl(MODEL_DIR / "isolation_threshold.pkl")
binary_model = load_pkl(MODEL_DIR / "random_forest_binary.pkl")
binary_features = load_pkl(MODEL_DIR / "binary_feature_columns.pkl")
binary_threshold = load_pkl(MODEL_DIR / "binary_threshold.pkl")
multiclass_model = load_pkl(MODEL_DIR / "random_forest_attack_multiclass.pkl")
multiclass_features = load_pkl(MODEL_DIR / "attack_multiclass_feature_columns.pkl")
attack_encoder = load_pkl(MODEL_DIR / "attack_label_encoder.pkl")

def check_columns(flow_df, required_columns, model_name):
    missing = [col for col in required_columns if col not in flow_df.columns]

    if missing:
        raise ValueError(f"Colonnes manquantes pour {model_name} : {missing}")


def detect_anomaly(flow_df: pd.DataFrame) -> dict:
    check_columns(flow_df, isolation_features, "Isolation Forest")

    X = flow_df[isolation_features]

    anomaly_score = -isolation_model.decision_function(X)[0]

    prediction = "Pas_Normal" if anomaly_score >= isolation_threshold else "Normal"

    return {
        "model": "Isolation Forest",
        "prediction": prediction,
        "anomaly_score": float(anomaly_score),
        "threshold": float(isolation_threshold)
    }


def detect_binary_attack(flow_df: pd.DataFrame) -> dict:
    check_columns(flow_df, binary_features, "Random Forest Binary")

    X = flow_df[binary_features]

    proba_attack = binary_model.predict_proba(X)[0][1]

    prediction = "Attack" if proba_attack >= binary_threshold else "Benign"

    return {
        "model": "Random Forest Binary",
        "prediction": prediction,
        "proba_attack": float(proba_attack),
        "threshold": float(binary_threshold)
    }


def classify_attack_type(flow_df: pd.DataFrame) -> dict:
    check_columns(flow_df, multiclass_features, "Random Forest Multiclass")

    X = flow_df[multiclass_features]

    probabilities = multiclass_model.predict_proba(X)[0]

    predicted_class_id = int(np.argmax(probabilities))
    predicted_label = attack_encoder.inverse_transform([predicted_class_id])[0]
    confidence = probabilities[predicted_class_id]

    top_indices = np.argsort(probabilities)[::-1][:3]

    top_3 = {}

    for idx in top_indices:
        label = attack_encoder.inverse_transform([idx])[0]
        top_3[label] = float(probabilities[idx])

    return {
        "model": "Random Forest Multiclass",
        "prediction": predicted_label,
        "confidence": float(confidence),
        "top_3": top_3
    }