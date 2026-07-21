from pathlib import Path
import pandas as pd

data_path = Path("DATA")

parquet_files = list(data_path.glob("*.parquet"))

print(f"{len(parquet_files)} fichiers trouvés")
    
dataframes = []

for file in parquet_files:
    print(f"Lecture de : {file.name}")
    df = pd.read_parquet(file)
    dataframes.append(df)

dataset = pd.concat(dataframes, ignore_index=True)

print("Dataset fusionné :", dataset.shape)

dataset.to_parquet("DATA/dataset_complete.parquet", index=False)

print("Fichier créé : DATA/dataset_complete.parquet")