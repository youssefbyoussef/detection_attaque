import pandas as pd
import numpy as np
from pathlib import Path


# ======================================================
# 1. Chemins du projet
# ======================================================

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "DATA"

OUTPUT_PATH = DATA_DIR / "dataset_with_source.parquet"

REPORT_DIR = BASE_DIR / "validation" / "reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)


print("=" * 80)
print("CRÉATION DU DATASET AVEC SOURCEFILE")
print("=" * 80)

print("BASE_DIR :", BASE_DIR)
print("DATA_DIR :", DATA_DIR)

if not DATA_DIR.exists():
    raise FileNotFoundError(f"Le dossier DATA est introuvable : {DATA_DIR}")


# ======================================================
# 2. Chercher les fichiers parquet originaux
# ======================================================

raw_files = [
    file for file in DATA_DIR.rglob("*.parquet")
    if not file.name.startswith("dataset_")
]

print("\nFichiers parquet bruts trouvés :")

for file in raw_files:
    print("-", file.name)

if not raw_files:
    raise FileNotFoundError(
        "Aucun fichier brut .parquet trouvé. "
        "Vérifie que tes fichiers CIC-IDS2017 sont bien dans DATA."
    )


# ======================================================
# 3. Lire chaque fichier et ajouter SourceFile
# ======================================================

dataframes = []

for file in raw_files:
    print("\nLecture du fichier :", file.name)

    df = pd.read_parquet(file)

    print("Dimensions avant ajout SourceFile :", df.shape)

    if "Label" not in df.columns:
        raise ValueError(f"La colonne Label est absente dans le fichier : {file.name}")

    # Ajouter la colonne qui garde l'origine de chaque ligne
    df["SourceFile"] = file.name

    print("Labels présents dans ce fichier :")
    print(df["Label"].value_counts())

    dataframes.append(df)


# ======================================================
# 4. Fusionner tous les fichiers
# ======================================================

print("\nFusion des fichiers...")

df = pd.concat(dataframes, ignore_index=True)

print("Dataset fusionné :", df.shape)


# ======================================================
# 5. Nettoyage léger des labels
# ======================================================

df["Label"] = df["Label"].replace({
    "Web Attack � Brute Force": "Web Attack - Brute Force",
    "Web Attack � XSS": "Web Attack - XSS",
    "Web Attack � Sql Injection": "Web Attack - SQL Injection"
})


# ======================================================
# 6. Remplacer les valeurs infinies
# ======================================================

print("\nNettoyage valeurs infinies et manquantes...")

df = df.replace([np.inf, -np.inf], np.nan)

missing_values = df.isna().sum().sum()

print("Nombre total de valeurs manquantes :", missing_values)

if missing_values > 0:
    df = df.dropna()
    print("Dimensions après suppression des valeurs manquantes :", df.shape)


# ======================================================
# 7. Supprimer les valeurs négatives impossibles
# ======================================================

print("\nVérification des valeurs négatives impossibles...")

columns_to_check = [
    "Flow Duration",
    "Flow Bytes/s",
    "Flow Packets/s"
]

for col in columns_to_check:
    if col in df.columns:
        negative_count = (df[col] < 0).sum()
        print(f"{col} négatif :", negative_count)

for col in columns_to_check:
    if col in df.columns:
        df = df[df[col] >= 0]

print("Dimensions après suppression des valeurs négatives impossibles :", df.shape)


# ======================================================
# 8. Supprimer les colonnes constantes
# ======================================================

print("\nRecherche des colonnes constantes...")

protected_columns = ["Label", "SourceFile"]

constant_columns = [
    col for col in df.columns
    if col not in protected_columns and df[col].nunique() <= 1
]

print("Colonnes constantes trouvées :")
print(constant_columns)

if constant_columns:
    df = df.drop(columns=constant_columns)

print("Dimensions après suppression des colonnes constantes :", df.shape)


# ======================================================
# 9. Vérifier les colonnes non numériques
# ======================================================

print("\nVérification des types de colonnes...")

non_numeric_columns = df.drop(columns=["Label", "SourceFile"]).select_dtypes(
    exclude=["number"]
).columns.tolist()

print("Colonnes non numériques hors Label et SourceFile :")
print(non_numeric_columns)

if non_numeric_columns:
    print(
        "\nAttention : ces colonnes ne seront pas utilisables directement "
        "dans un modèle ML sans encodage."
    )


# ======================================================
# 10. Vérifier les doublons
# ======================================================

duplicates_count = df.duplicated().sum()

print("\nNombre de doublons :", duplicates_count)
print("Note : on ne supprime pas les doublons dans ce dataset de validation.")


# ======================================================
# 11. Répartition globale des labels
# ======================================================

print("\nRépartition globale des labels :")
print(df["Label"].value_counts())


# ======================================================
# 12. Créer le rapport SourceFile x Label
# ======================================================

print("\nCréation du rapport SourceFile x Label...")

source_label_distribution = pd.crosstab(
    df["SourceFile"],
    df["Label"]
)

source_label_path = REPORT_DIR / "source_label_distribution.csv"

source_label_distribution.to_csv(source_label_path, encoding="utf-8")

print("Rapport sauvegardé :")
print(source_label_path)


# ======================================================
# 13. Sauvegarder le nouveau dataset
# ======================================================

print("\nSauvegarde du dataset_with_source.parquet...")

df.to_parquet(OUTPUT_PATH, index=False)

print("\nDataset créé avec succès :")
print(OUTPUT_PATH)

print("\nDimensions finales :", df.shape)

print("\nColonnes finales :")
print(df.columns.tolist())

print("\n" + "=" * 80)
print("FIN : dataset_with_source.parquet créé")
print("=" * 80)