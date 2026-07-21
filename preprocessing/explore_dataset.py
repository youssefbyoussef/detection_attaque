import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

dataset_path = Path("DATA/dataset_complete.parquet")
df = pd.read_parquet(dataset_path)


print(f"Nombre de lignes : {df.shape[0]}")
print(f"Nombre de colonnes : {df.shape[1]}")


print(df.describe())

plt.figure(figsize=(10,5))
df.boxplot(column="Flow Packets/s")
plt.title("Boxplot - Flow Packets/s")
plt.show()

Q1 = df["Flow Packets/s"].quantile(0.25)
Q3 = df["Flow Packets/s"].quantile(0.75)
IQR = Q3 - Q1
lower = Q1 - 1.5 * IQR
upper = Q3 + 1.5 * IQR

outliers = df[(df["Flow Packets/s"] < lower) | (df["Flow Packets/s"] > upper)]

print("Nombre d'outliers (Flow Packets/s) :", len(outliers))
print(outliers[["Flow Packets/s", "Label"]].head(20))

print("VALEURS NEGATIVES")
print("Flow Duration :", (df["Flow Duration"] < 0).sum())
print("Flow Bytes/s  :", (df["Flow Bytes/s"] < 0).sum())
print("Flow Packets/s:", (df["Flow Packets/s"] < 0).sum())

negative_rows = df[
    (df["Flow Duration"] < 0) |
    (df["Flow Bytes/s"] < 0) |
    (df["Flow Packets/s"] < 0)
]

print("Lignes concernées :")
print(negative_rows[["Flow Duration", "Flow Bytes/s", "Flow Packets/s", "Label"]])

print("SUPPRESSION DES VALEURS INVALIDES...")
initial_rows = len(df)

df_clean = df[
    (df["Flow Duration"] >= 0) &
    (df["Flow Bytes/s"] >= 0) &
    (df["Flow Packets/s"] >= 0)
]

removed_rows = initial_rows - len(df_clean)
print(f"Lignes supprimées : {removed_rows}")
print(f"Lignes restantes : {len(df_clean)}")

print("VERIFICATION")
print("Flow Duration négatif :", (df_clean["Flow Duration"] < 0).sum())
print("Flow Bytes/s négatif :", (df_clean["Flow Bytes/s"] < 0).sum())
print("Flow Packets/s négatif :", (df_clean["Flow Packets/s"] < 0).sum())

output_path = Path("DATA/dataset_clean.parquet")
df_clean.to_parquet(output_path, index=False)

print("Dataset nettoyé enregistré dans :")
print(output_path)
print("Prétraitement terminé avec succès.")
print(df_clean.head(10))
