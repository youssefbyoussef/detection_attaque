import pandas as pd
import numpy as np
from pathlib import Path
import joblib

from sklearn.model_selection import train_test_split, RandomizedSearchCV, StratifiedKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)


RANDOM_STATE = 42

TEST_SIZE = 0.20
VAL_SIZE = 0.20

BENIGN_RATIO = 1
MAX_SEARCH_PER_CLASS = 20000
TARGET_RECALL = 0.95

THRESHOLDS = np.round(np.arange(0.05, 1.00, 0.05), 2)

BASE_DIR = Path(__file__).resolve().parent.parent

DATASET_PATH = BASE_DIR / "DATA" / "dataset_final.parquet"

MODEL_DIR = BASE_DIR / "model" / "saved"
REPORT_DIR = BASE_DIR / "model" / "reports"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)


def evaluate_threshold(y_true, proba_attack, threshold):
    y_pred = np.where(proba_attack >= threshold, 1, 0)

    matrix = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = matrix.ravel()

    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0
    fnr = fn / (fn + tp) if (fn + tp) > 0 else 0

    return {
        "threshold": threshold,
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_attack": precision_score(y_true, y_pred, zero_division=0),
        "recall_attack": recall_score(y_true, y_pred, zero_division=0),
        "f1_attack": f1_score(y_true, y_pred, zero_division=0),
        "false_positive_rate": fpr,
        "false_negative_rate": fnr,
        "matrix": matrix,
        "y_pred": y_pred
    }


def make_balanced_train(df, ratio):
    attack_df = df[df["BinaryLabel"] == 1]
    benign_df = df[df["BinaryLabel"] == 0]

    benign_sample = benign_df.sample(
        n=min(len(benign_df), len(attack_df) * ratio),
        random_state=RANDOM_STATE
    )

    balanced = pd.concat(
        [benign_sample, attack_df],
        ignore_index=True
    ).sample(frac=1, random_state=RANDOM_STATE)

    return balanced


def make_search_sample(df, max_per_class):
    parts = []

    for label_value in [0, 1]:
        group = df[df["BinaryLabel"] == label_value]
        parts.append(
            group.sample(
                n=min(len(group), max_per_class),
                random_state=RANDOM_STATE
            )
        )

    return pd.concat(parts, ignore_index=True).sample(
        frac=1,
        random_state=RANDOM_STATE
    )


df = pd.read_parquet(DATASET_PATH)

if "Label" not in df.columns:
    raise ValueError("La colonne Label est absente.")

df["Label"] = df["Label"].astype(str).str.replace("�", "-", regex=False)
df = df.drop_duplicates().reset_index(drop=True)

df["BinaryLabel"] = np.where(df["Label"] == "Benign", 0, 1)

label_counts = df["Label"].value_counts()
df["StratifyLabel"] = df["Label"]

rare_mask = df["Label"].map(label_counts) < 50
df.loc[rare_mask & (df["BinaryLabel"] == 1), "StratifyLabel"] = "Rare_Attack"

drop_cols = ["Label", "BinaryLabel", "StratifyLabel"]
feature_columns = [col for col in df.columns if col not in drop_cols]

non_numeric = df[feature_columns].select_dtypes(exclude=["number"]).columns.tolist()

if non_numeric:
    raise ValueError(f"Colonnes non numériques détectées : {non_numeric}")

train_val_df, test_df = train_test_split(
    df,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    stratify=df["StratifyLabel"]
)

train_df, val_df = train_test_split(
    train_val_df,
    test_size=VAL_SIZE,
    random_state=RANDOM_STATE,
    stratify=train_val_df["StratifyLabel"]
)

balanced_train_df = make_balanced_train(train_df, BENIGN_RATIO)
search_df = make_search_sample(balanced_train_df, MAX_SEARCH_PER_CLASS)

X_search = search_df[feature_columns]
y_search = search_df["BinaryLabel"].to_numpy()

base_model = RandomForestClassifier(
    bootstrap=True,
    oob_score=True,
    random_state=RANDOM_STATE,
    n_jobs=-1
)

param_distributions = {
    "n_estimators": [100, 150, 200],
    "max_features": ["sqrt", 0.5],
    "max_depth": [20, 30, None],
    "min_samples_split": [2, 5],
    "min_samples_leaf": [1, 2],
    "class_weight": ["balanced", {0: 1, 1: 2}]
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
    scoring="f1",
    cv=cv,
    random_state=RANDOM_STATE,
    n_jobs=-1,
    verbose=2
)

search.fit(X_search, y_search)

best_params = search.best_params_

final_model = RandomForestClassifier(
    **best_params,
    bootstrap=True,
    oob_score=True,
    random_state=RANDOM_STATE,
    n_jobs=-1
)

X_train = balanced_train_df[feature_columns]
y_train = balanced_train_df["BinaryLabel"].to_numpy()

X_val = val_df[feature_columns]
y_val = val_df["BinaryLabel"].to_numpy()

X_test = test_df[feature_columns]
y_test = test_df["BinaryLabel"].to_numpy()

final_model.fit(X_train, y_train)

val_proba_attack = final_model.predict_proba(X_val)[:, 1]

validation_results = [
    evaluate_threshold(y_val, val_proba_attack, threshold)
    for threshold in THRESHOLDS
]

validation_df = pd.DataFrame([
    {
        "threshold": result["threshold"],
        "accuracy": result["accuracy"],
        "precision_attack": result["precision_attack"],
        "recall_attack": result["recall_attack"],
        "f1_attack": result["f1_attack"],
        "false_positive_rate": result["false_positive_rate"],
        "false_negative_rate": result["false_negative_rate"]
    }
    for result in validation_results
])

eligible = validation_df[validation_df["recall_attack"] >= TARGET_RECALL]

if len(eligible) > 0:
    best_threshold = eligible.sort_values(
        by=["f1_attack", "precision_attack"],
        ascending=False
    ).iloc[0]["threshold"]
else:
    best_threshold = validation_df.sort_values(
        by="f1_attack",
        ascending=False
    ).iloc[0]["threshold"]

test_proba_attack = final_model.predict_proba(X_test)[:, 1]
test_result = evaluate_threshold(y_test, test_proba_attack, best_threshold)

test_report = classification_report(
    y_test,
    test_result["y_pred"],
    target_names=["Benign", "Attack"],
    zero_division=0,
    digits=4
)

model_path = MODEL_DIR / "random_forest_binary.pkl"
features_path = MODEL_DIR / "binary_feature_columns.pkl"
threshold_path = MODEL_DIR / "binary_threshold.pkl"
report_path = REPORT_DIR / "binary_model_report.txt"
test_set_path = REPORT_DIR / "binary_test_set.parquet"

joblib.dump(final_model, model_path)
joblib.dump(feature_columns, features_path)
joblib.dump(best_threshold, threshold_path)

test_set = X_test.copy()
test_set["BinaryLabel"] = y_test
test_set.to_parquet(test_set_path, index=False)

with open(report_path, "w", encoding="utf-8") as f:
    f.write("RANDOM FOREST BINARY - BENIGN VS ATTACK\n\n")
    f.write(f"Dataset: {DATASET_PATH}\n")
    f.write(f"Dataset size after duplicate removal: {len(df)}\n")
    f.write(f"Train balanced size: {len(X_train)}\n")
    f.write(f"Validation size: {len(X_val)}\n")
    f.write(f"Test size: {len(X_test)}\n\n")

    f.write("Best RandomizedSearchCV parameters:\n")
    f.write(str(best_params))
    f.write("\n\n")

    f.write(f"Best CV F1 score: {search.best_score_:.4f}\n")
    f.write(f"OOB score: {final_model.oob_score_:.4f}\n")
    f.write(f"Selected threshold: {best_threshold}\n\n")

    f.write("Validation thresholds:\n")
    f.write(validation_df.round(4).to_string(index=False))

    f.write("\n\nFinal test report:\n")
    f.write(test_report)

    f.write("\nConfusion matrix [Benign, Attack]:\n")
    f.write(str(test_result["matrix"]))

    f.write(f"\n\nAccuracy: {test_result['accuracy']:.4f}")
    f.write(f"\nFalse Positive Rate: {test_result['false_positive_rate']:.4f}")
    f.write(f"\nFalse Negative Rate: {test_result['false_negative_rate']:.4f}")

print("Best parameters:")
print(best_params)

print("\nBest CV F1 score:", round(search.best_score_, 4))
print("OOB score:", round(final_model.oob_score_, 4))
print("Selected threshold:", best_threshold)

print("\nValidation thresholds:")
print(validation_df.round(4).to_string(index=False))

print("\nFinal test report:")
print(test_report)
print(test_result["matrix"])
print("Accuracy:", round(test_result["accuracy"], 4))
print("False Positive Rate:", round(test_result["false_positive_rate"], 4))
print("False Negative Rate:", round(test_result["false_negative_rate"], 4))
print("Model saved:", model_path)