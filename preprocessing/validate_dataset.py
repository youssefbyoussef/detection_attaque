import numpy as np
from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
dataset_path = BASE_DIR / "DATA" / "dataset_clean.parquet"
df = pd.read_parquet(dataset_path)

print("VALIDATION DU DATASET")
print("Dimensions :", df.shape)
print("Valeurs manquantes :", df.isnull().sum().sum())

numeric_df = df.select_dtypes(include=["number"])
print("Valeurs infinies :", np.isinf(numeric_df).sum().sum())

print("Valeurs négatives :")
print("Flow Duration :", (df["Flow Duration"] < 0).sum())
print("Flow Bytes/s :", (df["Flow Bytes/s"] < 0).sum())
print("Flow Packets/s :", (df["Flow Packets/s"] < 0).sum())

print("Doublons :", df.duplicated().sum())

constant_columns = df.columns[df.nunique() <= 1].tolist()
print("Colonnes constantes :")
print(constant_columns)

print("Types des colonnes :")
print(df.dtypes.value_counts())

print("Répartition des labels :")
print(df["Label"].value_counts())

print("Répartition en pourcentage :")
print(df["Label"].value_counts(normalize=True) * 100)

df_final = df.copy()
df_final = df_final.replace([np.inf, -np.inf], np.nan)
df_final = df_final.dropna()
df_final = df_final.drop_duplicates()
df_final = df_final.drop(columns=constant_columns)

output_path = BASE_DIR / "DATA" / "dataset_final.parquet"
df_final.to_parquet(output_path, index=False)

print("Dataset final créé :")
print(output_path)
print("Dimensions finales :", df_final.shape)
