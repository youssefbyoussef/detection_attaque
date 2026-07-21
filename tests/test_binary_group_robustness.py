import pandas as pd
import numpy as np
from pathlib import Path

from sklearn.model_selection import GroupShuffleSplit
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
TEST_SIZE = 0.25
REPEATS = 5

MAX_ATTACK_TRAIN = 200000
BENIGN_RATIO = 1

BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_PATH = BASE_DIR / "DATA" / "dataset_with_source.parquet"


def sample_max(df, n):
    return df.sample(n=min(len(df), n), random_state=RANDOM_STATE)


def build_model():
    return RandomForestClassifier(
        n_estimators=200,
        max_depth=30,
        min_samples_leaf=2,
        max_features="sqrt",
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=2
    )


def evaluate_split(df, feature_columns, train_idx, test_idx):
    train_df = df.iloc[train_idx].copy()
    test_df = df.iloc[test_idx].copy()

    attack_train = train_df[train_df["BinaryLabel"] == 1]
    benign_train = train_df[train_df["BinaryLabel"] == 0]

    attack_train_sample = sample_max(attack_train, MAX_ATTACK_TRAIN)

    benign_train_sample = benign_train.sample(
        n=min(len(benign_train), len(attack_train_sample) * BENIGN_RATIO),
        random_state=RANDOM_STATE
    )

    balanced_train = pd.concat(
        [benign_train_sample, attack_train_sample],
        ignore_index=True
    ).sample(frac=1, random_state=RANDOM_STATE)

    X_train = balanced_train[feature_columns]
    y_train = balanced_train["BinaryLabel"].to_numpy()

    X_test = test_df[feature_columns]
    y_test = test_df["BinaryLabel"].to_numpy()

    model = build_model()
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    matrix = confusion_matrix(y_test, y_pred, labels=[0, 1])
    tn, fp, fn, tp = matrix.ravel()

    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0
    fnr = fn / (fn + tp) if (fn + tp) > 0 else 0

    return {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision_attack": precision_score(y_test, y_pred, zero_division=0),
        "recall_attack": recall_score(y_test, y_pred, zero_division=0),
        "f1_attack": f1_score(y_test, y_pred, zero_division=0),
        "false_positive_rate": fpr,
        "false_negative_rate": fnr,
        "matrix": matrix,
        "report": classification_report(
            y_test,
            y_pred,
            target_names=["Benign", "Attack"],
            zero_division=0,
            digits=4
        )
    }


df = pd.read_parquet(DATASET_PATH)

if "Label" not in df.columns:
    raise ValueError("La colonne Label est absente.")

if "SourceFile" not in df.columns:
    raise ValueError("La colonne SourceFile est nécessaire pour ce test.")

dedup_cols = [col for col in df.columns if col != "SourceFile"]
df = df.drop_duplicates(subset=dedup_cols).reset_index(drop=True)

drop_cols = ["Label", "SourceFile"]
feature_columns = [col for col in df.columns if col not in drop_cols]

non_numeric = df[feature_columns].select_dtypes(exclude=["number"]).columns.tolist()

if non_numeric:
    raise ValueError(f"Colonnes non numériques détectées : {non_numeric}")

df["BinaryLabel"] = np.where(df["Label"] == "Benign", 0, 1)

X = df[feature_columns]
y = df["BinaryLabel"].to_numpy()
groups = df["SourceFile"].astype(str)

splitter = GroupShuffleSplit(
    n_splits=100,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE
)

valid_splits = []
used_test_groups = set()

for train_idx, test_idx in splitter.split(X, y, groups):
    y_train = y[train_idx]
    y_test = y[test_idx]

    test_group_key = tuple(sorted(df.iloc[test_idx]["SourceFile"].unique()))

    if test_group_key in used_test_groups:
        continue

    if len(np.unique(y_train)) == 2 and len(np.unique(y_test)) == 2:
        valid_splits.append((train_idx, test_idx))
        used_test_groups.add(test_group_key)

    if len(valid_splits) == REPEATS:
        break

if len(valid_splits) == 0:
    raise ValueError("Aucun split valide trouvé.")


print("\nTEST 2 - GROUP SPLIT UNIQUE\n")

first_result = evaluate_split(
    df,
    feature_columns,
    valid_splits[0][0],
    valid_splits[0][1]
)

print(first_result["report"])
print(first_result["matrix"])
print("Accuracy:", round(first_result["accuracy"], 4))
print("False Positive Rate:", round(first_result["false_positive_rate"], 4))
print("False Negative Rate:", round(first_result["false_negative_rate"], 4))


print("\nTEST 3 - REPEATED GROUP SPLIT\n")

results = []

for i, (train_idx, test_idx) in enumerate(valid_splits, start=1):
    result = evaluate_split(df, feature_columns, train_idx, test_idx)

    results.append({
        "split": i,
        "accuracy": result["accuracy"],
        "precision_attack": result["precision_attack"],
        "recall_attack": result["recall_attack"],
        "f1_attack": result["f1_attack"],
        "false_positive_rate": result["false_positive_rate"],
        "false_negative_rate": result["false_negative_rate"]
    })

results_df = pd.DataFrame(results)

print(results_df.round(4).to_string(index=False))

print("\nMOYENNE")
print(results_df.drop(columns=["split"]).mean().round(4))

print("\nÉCART-TYPE")
print(results_df.drop(columns=["split"]).std().round(4))