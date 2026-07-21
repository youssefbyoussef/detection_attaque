import pandas as pd
import numpy as np
from pathlib import Path
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import IsolationForest
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, RobustScaler
from sklearn.metrics import classification_report, confusion_matrix

# Import from the canonical module so re-saved pickles reference
# agent.Tools.model_tools.signed_log1p (always importable), not __main__.
from agent.Tools.model_tools import signed_log1p


RANDOM_STATE = 42

N_ESTIMATORS = 200
MAX_SAMPLES = 100000
MAX_FEATURES = 0.7
FPR_TARGET = 0.15

MAX_BENIGN_TRAIN = 200000
MAX_BENIGN_VAL = 50000
MAX_BENIGN_TEST = 50000
MAX_ATTACK_TEST = 75000


BASE_DIR = Path(__file__).resolve().parent.parent

DATASET_WITH_SOURCE = BASE_DIR / "DATA" / "dataset_with_source.parquet"
DATASET_FINAL = BASE_DIR / "DATA" / "dataset_final.parquet"
DATASET_PATH = DATASET_WITH_SOURCE if DATASET_WITH_SOURCE.exists() else DATASET_FINAL

MODEL_DIR = BASE_DIR / "model" / "saved"
REPORT_DIR = BASE_DIR / "model" / "reports"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

def sample_max(df, n):
    return df.sample(n=min(len(df), n), random_state=RANDOM_STATE)


df = pd.read_parquet(DATASET_PATH)

drop_cols = ["Label"]

if "SourceFile" in df.columns:
    drop_cols.append("SourceFile")

feature_columns = [col for col in df.columns if col not in drop_cols]

non_numeric = df[feature_columns].select_dtypes(exclude=["number"]).columns.tolist()

if non_numeric:
    raise ValueError(f"Colonnes non numériques détectées : {non_numeric}")

benign_df = df[df["Label"] == "Benign"].copy()
attack_df = df[df["Label"] != "Benign"].copy()

benign_train, benign_temp = train_test_split(
    benign_df,
    test_size=0.4,
    random_state=RANDOM_STATE
)

benign_val, benign_test = train_test_split(
    benign_temp,
    test_size=0.5,
    random_state=RANDOM_STATE
)

benign_train = sample_max(benign_train, MAX_BENIGN_TRAIN)
benign_val = sample_max(benign_val, MAX_BENIGN_VAL)
benign_test = sample_max(benign_test, MAX_BENIGN_TEST)
attack_test = sample_max(attack_df, MAX_ATTACK_TEST)

test_df = pd.concat([benign_test, attack_test], ignore_index=True)

X_train = benign_train[feature_columns]
X_val_benign = benign_val[feature_columns]
X_test = test_df[feature_columns]

y_test = test_df["Label"].apply(lambda label: 0 if label == "Benign" else 1)

model = Pipeline(steps=[
    ("log_transform", FunctionTransformer(signed_log1p, validate=False)),
    ("scaler", RobustScaler()),
    ("isolation_forest", IsolationForest(
        n_estimators=N_ESTIMATORS,
        max_samples=MAX_SAMPLES,
        max_features=MAX_FEATURES,
        contamination="auto",
        random_state=RANDOM_STATE,
        n_jobs=2
    ))
])

model.fit(X_train)

val_scores = -model.decision_function(X_val_benign)
threshold = np.quantile(val_scores, 1 - FPR_TARGET)

test_scores = -model.decision_function(X_test)
y_pred = (test_scores >= threshold).astype(int)

report = classification_report(
    y_test,
    y_pred,
    target_names=["Benign", "Anomaly"],
    zero_division=0,
    digits=4
)

conf_matrix = confusion_matrix(y_test, y_pred, labels=[0, 1])

model_path = MODEL_DIR / "isolation_forest_anomaly.pkl"
features_path = MODEL_DIR / "isolation_feature_columns.pkl"
threshold_path = MODEL_DIR / "isolation_threshold.pkl"
report_path = REPORT_DIR / "isolation_forest_report.txt"

joblib.dump(model, model_path)
joblib.dump(feature_columns, features_path)
joblib.dump(threshold, threshold_path)

with open(report_path, "w", encoding="utf-8") as f:
    f.write("ISOLATION FOREST - ANOMALY DETECTION\n\n")
    f.write(f"Dataset: {DATASET_PATH}\n")
    f.write(f"N_ESTIMATORS: {N_ESTIMATORS}\n")
    f.write(f"MAX_SAMPLES: {MAX_SAMPLES}\n")
    f.write(f"MAX_FEATURES: {MAX_FEATURES}\n")
    f.write(f"FPR_TARGET: {FPR_TARGET}\n")
    f.write(f"THRESHOLD: {threshold}\n\n")
    f.write("Classification report:\n")
    f.write(report)
    f.write("\nConfusion matrix [Benign, Anomaly]:\n")
    f.write(str(conf_matrix))

print(report)
print(conf_matrix)
print("Threshold:", threshold)
print("Model saved:", model_path)