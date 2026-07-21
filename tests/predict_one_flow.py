import pandas as pd
import numpy as np
from pathlib import Path
import joblib


BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "model" / "saved" / "isolation_forest_anomaly.pkl"
FEATURES_PATH = BASE_DIR / "model" / "saved" / "isolation_feature_columns.pkl"
THRESHOLD_PATH = BASE_DIR / "model" / "saved" / "isolation_threshold.pkl"

INPUT_PATH = BASE_DIR / "DATA" / "new_flow.csv"


def signed_log1p(X):
    return np.sign(X) * np.log1p(np.abs(X))


model = joblib.load(MODEL_PATH)
feature_columns = joblib.load(FEATURES_PATH)
threshold = joblib.load(THRESHOLD_PATH)

new_flow = pd.read_csv(INPUT_PATH)

missing_columns = [col for col in feature_columns if col not in new_flow.columns]

if missing_columns:
    raise ValueError(f"Colonnes manquantes : {missing_columns}")

new_flow = new_flow[feature_columns]

score = -model.decision_function(new_flow)[0] #houni el jaw lkol : l'appel du model ia 

prediction = "Pas_Normal" if score >= threshold else "Normal"

print("Score anomalie :", score)
print("Threshold :", threshold)
print("Résultat :", prediction)