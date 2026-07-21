import pandas as pd
from pathlib import Path
import time

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)


# ======================================================
# 1. Chemins
# ======================================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATASET_PATH = BASE_DIR / "DATA" / "dataset_with_source.parquet"

REPORT_DIR = BASE_DIR / "validation" / "reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_PATH = REPORT_DIR / "leave_one_attack_out_binary_results.csv"


# ======================================================
# 2. Paramètres
# ======================================================

RANDOM_STATE = 42

# Nombre maximum de lignes par label dans le train.
# Ça évite que le test soit trop lourd.
# Tu peux augmenter après.
MAX_TRAIN_PER_LABEL = 30000

# Nombre maximum de lignes Benign dans le test.
MAX_BENIGN_TEST = 50000


# ======================================================
# 3. Fonction d'échantillonnage robuste
# ======================================================

def sample_per_label(df, label_col="Label", max_per_label=30000):
    """
    Échantillonne un nombre maximum de lignes par classe.
    Cette version conserve correctement la colonne Label.
    """

    if max_per_label is None:
        return df.copy()

    if label_col not in df.columns:
        raise ValueError(f"La colonne {label_col} est absente avant échantillonnage.")

    sampled_parts = []

    for label_value, group in df.groupby(label_col, sort=False):
        n = min(len(group), max_per_label)

        sampled_group = group.sample(
            n=n,
            random_state=RANDOM_STATE
        )

        sampled_parts.append(sampled_group)

    sampled_df = pd.concat(sampled_parts, ignore_index=True)

    if label_col not in sampled_df.columns:
        raise ValueError(f"La colonne {label_col} a disparu après échantillonnage.")

    return sampled_df


# ======================================================
# 4. Chargement du dataset
# ======================================================

print("=" * 80)
print("TEST LEAVE-ONE-ATTACK-OUT - MODÈLE BINAIRE")
print("=" * 80)

print("BASE_DIR :", BASE_DIR)
print("DATASET_PATH :", DATASET_PATH)

if not DATASET_PATH.exists():
    raise FileNotFoundError(
        f"Dataset introuvable : {DATASET_PATH}\n"
        "Tu dois d'abord exécuter : python validation/build_dataset_with_source.py"
    )

start_script = time.perf_counter()

print("\n[1] Chargement du dataset...")
df = pd.read_parquet(DATASET_PATH)

print("Dataset chargé :", df.shape)
print("Colonnes disponibles :")
print(df.columns.tolist())

if "Label" not in df.columns:
    raise ValueError("Colonne Label absente.")

if "SourceFile" not in df.columns:
    raise ValueError(
        "Colonne SourceFile absente. "
        "Lance d'abord build_dataset_with_source.py."
    )


# ======================================================
# 5. Nettoyage léger des labels
# ======================================================

df["Label"] = df["Label"].replace({
    "Web Attack � Brute Force": "Web Attack - Brute Force",
    "Web Attack � XSS": "Web Attack - XSS",
    "Web Attack � Sql Injection": "Web Attack - SQL Injection"
})


# ======================================================
# 6. Vérification des colonnes features
# ======================================================

feature_columns = [
    col for col in df.columns
    if col not in ["Label", "SourceFile"]
]

non_numeric_columns = df[feature_columns].select_dtypes(
    exclude=["number"]
).columns.tolist()

if non_numeric_columns:
    raise ValueError(
        f"Colonnes non numériques détectées dans les features : {non_numeric_columns}"
    )

print("\nNombre de features utilisées :", len(feature_columns))


# ======================================================
# 7. Liste des attaques disponibles
# ======================================================

attack_labels = sorted([
    label for label in df["Label"].unique()
    if label != "Benign"
])

print("\nAttaques disponibles :")
for label in attack_labels:
    print("-", label, ":", len(df[df["Label"] == label]))


# ======================================================
# 8. Préparer le trafic Benign
# ======================================================

benign_df = df[df["Label"] == "Benign"].copy()

if benign_df.empty:
    raise ValueError("Aucune ligne Benign trouvée dans le dataset.")

print("\nNombre total de lignes Benign :", len(benign_df))


# ======================================================
# 9. Test Leave-One-Attack-Out
# ======================================================

results = []

for heldout_attack in attack_labels:
    print("\n" + "=" * 80)
    print("ATTAQUE MISE DE CÔTÉ :", heldout_attack)
    print("=" * 80)

    start_total = time.perf_counter()

    # --------------------------------------------------
    # A. Train = tout sauf l'attaque mise de côté
    # --------------------------------------------------

    train_df = df[df["Label"] != heldout_attack].copy()

    print("\nTrain avant échantillonnage :", train_df.shape)

    train_df = sample_per_label(
        train_df,
        label_col="Label",
        max_per_label=MAX_TRAIN_PER_LABEL
    )

    print("Train après échantillonnage :", train_df.shape)

    print("\nColonnes après échantillonnage :")
    print(train_df.columns.tolist())

    if "Label" not in train_df.columns:
        raise ValueError("Erreur : la colonne Label a disparu après échantillonnage.")

    print("\nLabels présents dans le train :")
    print(train_df["Label"].value_counts())

    if heldout_attack in train_df["Label"].unique():
        raise ValueError(
            f"Erreur : l'attaque {heldout_attack} est encore présente dans le train."
        )

    # Label binaire :
    # Benign = 0
    # Attack = 1
    y_train = train_df["Label"].apply(
        lambda label: 0 if label == "Benign" else 1
    )

    X_train = train_df[feature_columns]

    print("\nX_train :", X_train.shape)
    print("y_train :", y_train.shape)

    print("\nRépartition binaire du train :")
    print(y_train.value_counts())


    # --------------------------------------------------
    # B. Test = attaque mise de côté + Benign
    # --------------------------------------------------

    heldout_df = df[df["Label"] == heldout_attack].copy()

    if heldout_df.empty:
        print(f"Aucune ligne pour l'attaque {heldout_attack}, on passe.")
        continue

    benign_test = benign_df.sample(
        n=min(len(benign_df), MAX_BENIGN_TEST),
        random_state=RANDOM_STATE
    )

    test_df = pd.concat(
        [heldout_df, benign_test],
        ignore_index=True
    )

    print("\nTest set :")
    print(test_df["Label"].value_counts())

    y_test = test_df["Label"].apply(
        lambda label: 0 if label == "Benign" else 1
    )

    X_test = test_df[feature_columns]

    print("\nX_test :", X_test.shape)
    print("y_test :", y_test.shape)

    print("\nRépartition binaire du test :")
    print(y_test.value_counts())


    # --------------------------------------------------
    # C. Modèle Random Forest binaire
    # --------------------------------------------------

    model = RandomForestClassifier(
        n_estimators=80,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=2,
        max_depth=25,
        min_samples_leaf=2
    )

    print("\nEntraînement du modèle...")
    start_fit = time.perf_counter()

    model.fit(X_train, y_train)

    end_fit = time.perf_counter()

    print("Entraînement terminé.")
    print("Temps fit :", round(end_fit - start_fit, 2), "secondes")


    # --------------------------------------------------
    # D. Prédiction
    # --------------------------------------------------

    print("\nPrédiction sur le test set...")

    y_pred = model.predict(X_test)

    print("Prédiction terminée.")
    print("Nombre de prédictions :", len(y_pred))


    # --------------------------------------------------
    # E. Évaluation
    # --------------------------------------------------

    # Labels :
    # 0 = Benign
    # 1 = Attack
    cm = confusion_matrix(
        y_test,
        y_pred,
        labels=[0, 1]
    )

    tn, fp, fn, tp = cm.ravel()

    accuracy = accuracy_score(y_test, y_pred)

    precision_attack = precision_score(
        y_test,
        y_pred,
        pos_label=1,
        zero_division=0
    )

    recall_attack = recall_score(
        y_test,
        y_pred,
        pos_label=1,
        zero_division=0
    )

    f1_attack = f1_score(
        y_test,
        y_pred,
        pos_label=1,
        zero_division=0
    )

    false_positive_rate = fp / (fp + tn) if (fp + tn) > 0 else 0
    false_negative_rate = fn / (fn + tp) if (fn + tp) > 0 else 0

    end_total = time.perf_counter()

    print("\nRésultats pour :", heldout_attack)
    print("Accuracy :", accuracy)
    print("Precision Attack :", precision_attack)
    print("Recall Attack :", recall_attack)
    print("F1 Attack :", f1_attack)
    print("False Positive Rate :", false_positive_rate)
    print("False Negative Rate :", false_negative_rate)

    print("\nMatrice de confusion :")
    print("Lignes = vraies classes")
    print("Colonnes = classes prédites")
    print("Ordre : [Benign, Attack]")
    print(cm)

    print("\nDétail :")
    print("TN - Benign correctement classé Benign :", tn)
    print("FP - Benign classé Attack :", fp)
    print("FN - Attack classée Benign :", fn)
    print("TP - Attack correctement classée Attack :", tp)


    # --------------------------------------------------
    # F. Sauvegarder les résultats
    # --------------------------------------------------

    results.append({
        "heldout_attack": heldout_attack,

        "train_rows": len(train_df),
        "test_rows": len(test_df),

        "heldout_attack_rows": len(heldout_df),
        "benign_test_rows": len(benign_test),

        "accuracy": accuracy,
        "precision_attack": precision_attack,
        "recall_attack": recall_attack,
        "f1_attack": f1_attack,

        "false_positive_rate": false_positive_rate,
        "false_negative_rate": false_negative_rate,

        "TN_benign_correct": tn,
        "FP_benign_as_attack": fp,
        "FN_attack_as_benign": fn,
        "TP_attack_correct": tp,

        "fit_time_seconds": round(end_fit - start_fit, 2),
        "total_time_seconds": round(end_total - start_total, 2)
    })


# ======================================================
# 10. Sauvegarde finale
# ======================================================

results_df = pd.DataFrame(results)

results_df.to_csv(
    OUTPUT_PATH,
    index=False,
    encoding="utf-8"
)

print("\n" + "=" * 80)
print("TEST TERMINÉ")
print("=" * 80)

print("\nRésultats sauvegardés dans :")
print(OUTPUT_PATH)

print("\nRésumé des résultats :")
print(results_df)

end_script = time.perf_counter()

print("\nTemps total du script :", round(end_script - start_script, 2), "secondes")