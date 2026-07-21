import pandas as pd
from pathlib import Path
import joblib

from sklearn.model_selection import train_test_split


RANDOM_STATE = 42
TEST_SIZE = 0.2

BASE_DIR = Path(__file__).resolve().parent.parent

DATASET_PATH = BASE_DIR / "DATA" / "dataset_final.parquet"
FEATURES_PATH = BASE_DIR / "model" / "saved" / "attack_multiclass_feature_columns.pkl"
ENCODER_PATH = BASE_DIR / "model" / "saved" / "attack_label_encoder.pkl"

OUTPUT_PATH = BASE_DIR / "DATA" / "new_attack_flow.csv"


df = pd.read_parquet(DATASET_PATH)

df["Label"] = df["Label"].astype(str).str.replace("�", "-", regex=False)
df = df.drop_duplicates().reset_index(drop=True)

attack_df = df[df["Label"] != "Benign"].copy()

feature_columns = joblib.load(FEATURES_PATH)
label_encoder = joblib.load(ENCODER_PATH)

X = attack_df[feature_columns]
y = label_encoder.transform(attack_df["Label"])

_, X_test, _, y_test = train_test_split(
    X,
    y,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    stratify=y
)

row = X_test.sample(n=1, random_state=None).copy()
row_index = row.index[0]

true_label = label_encoder.inverse_transform([y_test[list(X_test.index).index(row_index)]])[0]

row.to_csv(OUTPUT_PATH, index=False)

print("Ligne sauvegardée :", OUTPUT_PATH)
print("Vrai type d'attaque caché :", true_label)