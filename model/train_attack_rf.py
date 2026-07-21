import pandas as pd
import numpy as np
from pathlib import Path
import joblib

from sklearn.model_selection import train_test_split, RandomizedSearchCV, StratifiedKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score


RANDOM_STATE = 42

TEST_SIZE = 0.2
VAL_SIZE = 0.2

MAX_TRAIN_PER_CLASS = 30000
MAX_SEARCH_PER_CLASS = 5000

BASE_DIR = Path(__file__).resolve().parent.parent

DATASET_PATH = BASE_DIR / "DATA" / "dataset_final.parquet"
MODEL_DIR = BASE_DIR / "model" / "saved"
REPORT_DIR = BASE_DIR / "model" / "reports"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)


def sample_per_class(df, class_col, max_per_class):
    parts = []

    for _, group in df.groupby(class_col):
        parts.append(
            group.sample(
                n=min(len(group), max_per_class),
                random_state=RANDOM_STATE
            )
        )

    return pd.concat(parts, ignore_index=True).sample(
        frac=1,
        random_state=RANDOM_STATE
    ).reset_index(drop=True)


df = pd.read_parquet(DATASET_PATH)

if "Label" not in df.columns:
    raise ValueError("La colonne Label est absente.")

df["Label"] = df["Label"].astype(str).str.replace("�", "-", regex=False)
df = df.drop_duplicates().reset_index(drop=True)

attack_df = df[df["Label"] != "Benign"].copy()

if attack_df.empty:
    raise ValueError("Aucune attaque trouvée.")

X = attack_df.drop(columns=["Label"])
y = attack_df["Label"]

non_numeric = X.select_dtypes(exclude=["number"]).columns.tolist()

if non_numeric:
    raise ValueError(f"Colonnes non numériques détectées : {non_numeric}")

feature_columns = X.columns.tolist()

label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)

X_train_val, X_test, y_train_val, y_test = train_test_split(
    X,
    y_encoded,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    stratify=y_encoded
)

X_train, X_val, y_train, y_val = train_test_split(
    X_train_val,
    y_train_val,
    test_size=VAL_SIZE,
    random_state=RANDOM_STATE,
    stratify=y_train_val
)

train_df = X_train.copy()
train_df["ClassId"] = y_train

balanced_train = sample_per_class(
    train_df,
    "ClassId",
    MAX_TRAIN_PER_CLASS
)

search_df = sample_per_class(
    balanced_train,
    "ClassId",
    MAX_SEARCH_PER_CLASS
)

X_search = search_df.drop(columns=["ClassId"])
y_search = search_df["ClassId"].to_numpy()

base_model = RandomForestClassifier(
    random_state=RANDOM_STATE,
    n_jobs=2
)

param_distributions = {
    "n_estimators": [100, 150, 200],
    "max_depth": [20, 30, None],
    "min_samples_leaf": [1, 2],
    "max_features": ["sqrt", 0.5],
    "class_weight": ["balanced", "balanced_subsample"]
}

cv = StratifiedKFold(
    n_splits=2,
    shuffle=True,
    random_state=RANDOM_STATE
)

search = RandomizedSearchCV(
    estimator=base_model,
    param_distributions=param_distributions,
    n_iter=8,
    scoring="f1_macro",
    cv=cv,
    random_state=RANDOM_STATE,
    n_jobs=1,
    verbose=2
)

search.fit(X_search, y_search)

best_model = search.best_estimator_

X_train_final = balanced_train.drop(columns=["ClassId"])
y_train_final = balanced_train["ClassId"].to_numpy()

best_model.fit(X_train_final, y_train_final)

y_pred = best_model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
f1_macro = f1_score(y_test, y_pred, average="macro", zero_division=0)
f1_weighted = f1_score(y_test, y_pred, average="weighted", zero_division=0)

report = classification_report(
    y_test,
    y_pred,
    target_names=label_encoder.classes_,
    zero_division=0,
    digits=4
)

matrix = confusion_matrix(y_test, y_pred)

joblib.dump(best_model, MODEL_DIR / "random_forest_attack_multiclass.pkl")
joblib.dump(feature_columns, MODEL_DIR / "attack_multiclass_feature_columns.pkl")
joblib.dump(label_encoder, MODEL_DIR / "attack_label_encoder.pkl")

with open(REPORT_DIR / "attack_multiclass_report.txt", "w", encoding="utf-8") as f:
    f.write("RANDOM FOREST MULTICLASS - ATTACK TYPE\n\n")
    f.write(f"Best params: {search.best_params_}\n")
    f.write(f"Accuracy: {accuracy:.4f}\n")
    f.write(f"F1 macro: {f1_macro:.4f}\n")
    f.write(f"F1 weighted: {f1_weighted:.4f}\n\n")
    f.write("Classification report:\n")
    f.write(report)
    f.write("\nConfusion matrix:\n")
    f.write(str(matrix))

print("Best params:", search.best_params_)
print("Accuracy:", round(accuracy, 4))
print("F1 macro:", round(f1_macro, 4))
print("F1 weighted:", round(f1_weighted, 4))
print(report)
print(matrix)
print("Model saved:", MODEL_DIR / "random_forest_attack_multiclass.pkl")