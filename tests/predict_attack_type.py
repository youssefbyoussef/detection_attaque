import pandas as pd
from pathlib import Path
import joblib
import numpy as np


BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "model" / "saved" / "random_forest_attack_multiclass.pkl"
FEATURES_PATH = BASE_DIR / "model" / "saved" / "attack_multiclass_feature_columns.pkl"
ENCODER_PATH = BASE_DIR / "model" / "saved" / "attack_label_encoder.pkl"

INPUT_PATH = BASE_DIR / "DATA" / "new_attack_flow.csv"


model = joblib.load(MODEL_PATH)
feature_columns = joblib.load(FEATURES_PATH)
label_encoder = joblib.load(ENCODER_PATH)

new_flow = pd.read_csv(INPUT_PATH)

missing_columns = [col for col in feature_columns if col not in new_flow.columns]

if missing_columns:
    raise ValueError(f"Colonnes manquantes : {missing_columns}")

new_flow = new_flow[feature_columns]

proba = model.predict_proba(new_flow)[0]
predicted_class_id = np.argmax(proba)

predicted_label = label_encoder.inverse_transform([predicted_class_id])[0]
confidence = proba[predicted_class_id]

top_indices = np.argsort(proba)[::-1][:3]

print("Type d'attaque prédit :", predicted_label)
print("Confiance :", round(confidence, 4))

print("\nTop 3 prédictions :")
for idx in top_indices:
    label = label_encoder.inverse_transform([idx])[0]
    print(label, ":", round(proba[idx], 4))