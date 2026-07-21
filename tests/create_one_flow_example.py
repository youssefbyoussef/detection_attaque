import pandas as pd
from pathlib import Path
import joblib


BASE_DIR = Path(__file__).resolve().parent.parent

DATASET_PATH = BASE_DIR / "DATA" / "dataset_with_source.parquet"
FEATURES_PATH = BASE_DIR / "model" / "saved" / "isolation_feature_columns.pkl"
OUTPUT_PATH = BASE_DIR / "DATA" / "new_flow.csv"

feature_columns = joblib.load(FEATURES_PATH)

df = pd.read_parquet(DATASET_PATH)

row = df.sample(n=1, random_state=None)

true_label = row["Label"].iloc[0]

new_flow = row[feature_columns]
new_flow.to_csv(OUTPUT_PATH, index=False)

print("Nouvelle ligne créée :", OUTPUT_PATH)
print("Vrai label caché :", true_label)