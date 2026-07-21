import pandas as pd
import numpy as np
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.ensemble import IsolationForest
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, RobustScaler
from sklearn.metrics import classification_report, confusion_matrix


RANDOM_STATE = 42

N_ESTIMATORS = 200
MAX_SAMPLES = 100000
MAX_FEATURES = 0.7
FPR_TARGET = 0.15

MAX_NORMAL_TRAIN = 200000
MAX_NORMAL_VAL = 50000
MAX_NORMAL_TEST = 50000
MAX_NOT_NORMAL_TEST = 75000

BASE_DIR = Path(__file__).resolve().parent.parent

DATASET_WITH_SOURCE = BASE_DIR / "DATA" / "dataset_with_source.parquet"
DATASET_FINAL = BASE_DIR / "DATA" / "dataset_final.parquet"
DATASET_PATH = DATASET_WITH_SOURCE if DATASET_WITH_SOURCE.exists() else DATASET_FINAL


def signed_log1p(X):
    return np.sign(X) * np.log1p(np.abs(X))


def sample_max(df, n, seed):
    return df.sample(n=min(len(df), n), random_state=seed)


df = pd.read_parquet(DATASET_PATH)

drop_cols = ["Label"]

if "SourceFile" in df.columns:
    drop_cols.append("SourceFile")

feature_columns = [col for col in df.columns if col not in drop_cols]

normal_df = df[df["Label"] == "Benign"].copy()
not_normal_df = df[df["Label"] != "Benign"].copy()

normal_train, normal_temp = train_test_split(
    normal_df,
    test_size=0.4,
    random_state=RANDOM_STATE
)

normal_val, normal_test = train_test_split(
    normal_temp,
    test_size=0.5,
    random_state=RANDOM_STATE
)

normal_train = sample_max(normal_train, MAX_NORMAL_TRAIN, RANDOM_STATE)
normal_val = sample_max(normal_val, MAX_NORMAL_VAL, RANDOM_STATE)
normal_test = sample_max(normal_test, MAX_NORMAL_TEST, RANDOM_STATE)
not_normal_test = sample_max(not_normal_df, MAX_NOT_NORMAL_TEST, RANDOM_STATE)

test_df = pd.concat([normal_test, not_normal_test], ignore_index=True)

X_train = normal_train[feature_columns]
X_val = normal_val[feature_columns]
X_test = test_df[feature_columns]

y_true = np.where(test_df["Label"] == "Benign", 0, 1)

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

val_scores = -model.decision_function(X_val)
threshold = np.quantile(val_scores, 1 - FPR_TARGET)

test_scores = -model.decision_function(X_test)
y_pred = np.where(test_scores >= threshold, 1, 0)

report = classification_report(
    y_true,
    y_pred,
    target_names=["Normal", "Pas_Normal"],
    zero_division=0,
    digits=4
)

matrix = confusion_matrix(y_true, y_pred, labels=[0, 1])

tn, fp, fn, tp = matrix.ravel()

fpr = fp / (fp + tn)
fnr = fn / (fn + tp)

print(report)
print(matrix)
print("False Positive Rate:", round(fpr, 4))
print("False Negative Rate:", round(fnr, 4))
print("Threshold:", threshold)