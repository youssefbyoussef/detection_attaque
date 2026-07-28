import json
import uuid
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_PATH = BASE_DIR / "DATA" / "dataset_final.parquet"
MODEL_DIR = BASE_DIR / "model" / "saved"
OUTPUT_PATH = BASE_DIR / "logs" / "studio_real_attack_state.json"

TARGET_LABEL = "DDoS"


def to_python_value(value):
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.bool_):
        return bool(value)
    if pd.isna(value):
        return None
    return value


def signed_log1p(X):
    return np.sign(X) * np.log1p(np.abs(X))


def main():
    df = pd.read_parquet(DATASET_PATH)

    df["Label"] = df["Label"].replace({
        "Web Attack � Brute Force": "Web Attack - Brute Force",
        "Web Attack � XSS": "Web Attack - XSS",
        "Web Attack � Sql Injection": "Web Attack - SQL Injection"
    })

    attack_df = df[df["Label"] == TARGET_LABEL].copy()

    if attack_df.empty:
        raise ValueError(f"Aucune ligne trouvée pour le label : {TARGET_LABEL}")

    isolation_features = joblib.load(MODEL_DIR / "isolation_feature_columns.pkl")
    binary_features = joblib.load(MODEL_DIR / "binary_feature_columns.pkl")
    multiclass_features = joblib.load(MODEL_DIR / "attack_multiclass_feature_columns.pkl")

    binary_model = joblib.load(MODEL_DIR / "random_forest_binary.pkl")
    binary_threshold = joblib.load(MODEL_DIR / "binary_threshold.pkl")

    multiclass_model = joblib.load(MODEL_DIR / "random_forest_attack_multiclass.pkl")
    attack_encoder = joblib.load(MODEL_DIR / "attack_label_encoder.pkl")

    required_features = list(dict.fromkeys(
        list(isolation_features) +
        list(binary_features) +
        list(multiclass_features)
    ))

    missing = [col for col in required_features if col not in df.columns]
    if missing:
        raise ValueError(f"Colonnes manquantes dans dataset_final.parquet : {missing}")

    selected_row = None
    selected_binary_proba = None
    selected_attack_prediction = None
    selected_attack_confidence = None

    for _, row in attack_df.sample(min(len(attack_df), 5000), random_state=42).iterrows():
        X_binary = pd.DataFrame([{col: row[col] for col in binary_features}])
        proba_attack = binary_model.predict_proba(X_binary)[0][1]
        binary_prediction = "Attack" if proba_attack >= binary_threshold else "Benign"

        if binary_prediction != "Attack":
            continue

        X_multi = pd.DataFrame([{col: row[col] for col in multiclass_features}])
        multi_proba = multiclass_model.predict_proba(X_multi)[0]
        class_id = int(np.argmax(multi_proba))
        attack_prediction = attack_encoder.inverse_transform([class_id])[0]
        attack_confidence = float(multi_proba[class_id])

        selected_row = row
        selected_binary_proba = float(proba_attack)
        selected_attack_prediction = attack_prediction
        selected_attack_confidence = attack_confidence
        break

    if selected_row is None:
        raise ValueError(
            f"Aucune ligne {TARGET_LABEL} prédite Attack trouvée dans l'échantillon testé."
        )

    flow_data = {
        col: to_python_value(selected_row[col])
        for col in required_features
    }

    flow_data["Source IP"] = "10.10.10.10"
    flow_data["Destination IP"] = "10.10.20.20"
    flow_data["Src IP"] = "10.10.10.10"
    flow_data["Dst IP"] = "10.10.20.20"

    state = {
        "flow_id": f"studio-real-attack-{uuid.uuid4().hex[:8]}",
        "timestamp": datetime.now().isoformat(),
        "source": "langgraph_studio_real_dataset_attack",

        "source_ip": "10.10.10.10",
        "destination_ip": "10.10.20.20",

        "ground_truth_label": TARGET_LABEL,

        "expected_binary_prediction": "Attack",
        "expected_binary_proba_attack": selected_binary_proba,
        "expected_multiclass_prediction": selected_attack_prediction,
        "expected_multiclass_confidence": selected_attack_confidence,

        "flow_data": flow_data,

        "audit_log": [],
        "errors": [],
        "tool_calls": [],
        "executed_actions": [],
        "recommended_actions": []
    }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(state, f, ensure_ascii=False, indent=2)

    print(f"State exporté : {OUTPUT_PATH}")
    print(f"Vrai label dataset : {TARGET_LABEL}")
    print(f"Binary attendu : Attack | proba = {selected_binary_proba}")
    print(f"Multiclass attendu : {selected_attack_prediction} | confidence = {selected_attack_confidence}")


if __name__ == "__main__":
    main()