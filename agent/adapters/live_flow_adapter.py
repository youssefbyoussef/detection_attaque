"""
live_flow_adapter.py
====================
Adapter pour convertir les flux réseau bruts générés par CICFlowMeter
en structures `flow_data` compatibles avec les modèles ML et le système agentique LangGraph.

Ce composant :
1. Génère le mapping une seule fois entre les colonnes CICFlowMeter et les colonnes attendues du projet via le LLM.
2. Sauvegarde le mapping dans logs/column_mapping.json.
3. Applique automatiquement ce mapping à chaque nouveau flow sans rappeler le LLM.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Tuple

import pandas as pd
from agent.LLM.llm_client import model
from agent.Tools.model_tools import (
    binary_features,
    isolation_features,
    multiclass_features,
)

BASE_DIR = Path(__file__).resolve().parent.parent.parent
MAPPING_FILE = BASE_DIR / "logs" / "column_mapping.json"
LIVE_FLOW_FILE = BASE_DIR / "live_flows" / "live_flows.csv"

# Ensemble complet des colonnes attendues par le système (features ML + métadonnées clés)
EXPECTED_COLUMNS = sorted(
    list(
        set(
            isolation_features
            + binary_features
            + multiclass_features
            + [
                "Flow ID",
                "Source IP",
                "Src IP",
                "Source Port",
                "Src Port",
                "Destination IP",
                "Dst IP",
                "Destination Port",
                "Dst Port",
                "Protocol",
                "Timestamp",
                "Label",
            ]
        )
    )
)


def save_mapping(mapping: dict[str, str], mapping_file: Path = MAPPING_FILE) -> None:
    """
    Sauvegarde le dictionnaire de mapping dans logs/column_mapping.json.
    """
    mapping_file.parent.mkdir(parents=True, exist_ok=True)
    with open(mapping_file, "w", encoding="utf-8") as f:
        json.dump(mapping, f, indent=2, ensure_ascii=False)


def load_saved_mapping(mapping_file: Path = MAPPING_FILE) -> dict[str, str]:
    """
    Charge logs/column_mapping.json s'il existe.
    Si le fichier n'existe pas, lève une FileNotFoundError avec un message explicite.
    """
    if not mapping_file.exists():
        raise FileNotFoundError(
            f"Fichier de mapping introuvable : {mapping_file}.\n"
            "Veuillez exécuter generate_column_mapping() au préalable pour générer le fichier logs/column_mapping.json."
        )
    try:
        with open(mapping_file, "r", encoding="utf-8") as f:
            mapping = json.load(f)
            if not isinstance(mapping, dict):
                raise ValueError("Le contenu de column_mapping.json doit être un dictionnaire.")
            return mapping
    except Exception as exc:
        if isinstance(exc, FileNotFoundError):
            raise exc
        raise RuntimeError(f"Erreur lors du chargement de {mapping_file}: {exc}") from exc


def generate_column_mapping(
    csv_path: Path | str = LIVE_FLOW_FILE,
    output_mapping_path: Path | str = MAPPING_FILE,
) -> dict[str, str]:
    """
    1. Lit les colonnes de live_flows/live_flows.csv (ou du fichier spécifié).
    2. Récupère les colonnes attendues du projet.
    3. Utilise le LLM pour proposer et générer le mapping.
    4. Sauvegarde uniquement le mapping final dans logs/column_mapping.json.
    """
    csv_path = Path(csv_path)
    output_mapping_path = Path(output_mapping_path)

    if not csv_path.exists():
        raise FileNotFoundError(f"Fichier de flux introuvable pour la génération du mapping : {csv_path}")

    # Read column header line from CSV
    df_sample = pd.read_csv(csv_path, nrows=1)
    raw_columns = [col.strip() for col in df_sample.columns]

    prompt_text = f"""Tu es un expert en cybersécurité et analyse de flux réseau.

Voici la liste des colonnes brutes générées par l'outil CICFlowMeter :
{json.dumps(raw_columns, ensure_ascii=False)}

Voici la liste des colonnes attendues par le système agentique et les modèles ML :
{json.dumps(EXPECTED_COLUMNS, ensure_ascii=False)}

TÂCHE :
Construis un dictionnaire de mapping JSON strict où :
- Chaque CLÉ est le nom exact d'une colonne brute CICFlowMeter issue de la liste reçue.
- Chaque VALEUR est la colonne correspondante exacte de la liste attendue.

RÈGLES STRICTES :
1. Fais correspondre les colonnes CICFlowMeter à leur correspondance exacte ou sémantique dans la liste attendue. Exemple :
   - "Tot Fwd Pkts" -> "Total Fwd Packets"
   - "Flow Byts/s" -> "Flow Bytes/s"
   - "SYN Flag Cnt" -> "SYN Flag Count"
   - "Src IP" ou "Source IP" -> "Source IP"
   - "Dst IP" ou "Destination IP" -> "Destination IP"
   - "Src Port" ou "Source Port" -> "Source Port"
   - "Dst Port" ou "Destination Port" -> "Destination Port"
2. N'invente pas de nouvelles colonnes qui ne figurent pas dans la liste attendue.
3. Si une colonne brute n'a pas d'équivalent pertinent, elle peut être omise.
4. Le résultat doit être UNIQUEMENT un objet JSON valide, sans balise markdown et sans explication.

Format JSON attendu :
{{
  "Tot Fwd Pkts": "Total Fwd Packets",
  "Flow Byts/s": "Flow Bytes/s",
  "SYN Flag Cnt": "SYN Flag Count"
}}
"""

    response = model.invoke(prompt_text)
    content = response.content if hasattr(response, "content") else str(response)

    if isinstance(content, str):
        content_str = content.strip()
        if content_str.startswith("```"):
            lines = content_str.splitlines()
            if lines[0].startswith("```"):
                lines = lines[1:]
            if lines and lines[-1].startswith("```"):
                lines = lines[:-1]
            content_str = "\n".join(lines).strip()
    else:
        content_str = str(content)

    try:
        raw_mapping = json.loads(content_str)
    except json.JSONDecodeError as exc:
        raise ValueError(f"La réponse du LLM n'est pas un dictionnaire JSON valide : {content_str}") from exc

    if not isinstance(raw_mapping, dict):
        raise ValueError("Le mapping généré par le LLM doit être un dictionnaire JSON.")

    mapping: dict[str, str] = {}
    for raw_k, exp_v in raw_mapping.items():
        if isinstance(raw_k, str) and isinstance(exp_v, str):
            mapping[raw_k.strip()] = exp_v.strip()

    save_mapping(mapping, output_mapping_path)
    return mapping


def normalize_value(value: Any) -> Any:
    """
    Convertit les types numpy/pandas en types Python natifs et gère les valeurs spéciales (NaN, Inf, Null).
    """
    if pd.isna(value):
        return None

    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            return None
        return float(value)

    if hasattr(value, "item"):
        val = value.item()
        if isinstance(val, float) and (math.isnan(val) or math.isinf(val)):
            return None
        return val

    return value


def adapt_live_flow(raw_flow: dict[str, Any]) -> Tuple[dict[str, Any], dict[str, Any]]:
    """
    Reçoit une ligne CICFlowMeter sous forme de dict (raw_flow).
    Ne doit JAMAIS appeler le LLM.
    Charge logs/column_mapping.json et renomme les colonnes selon le mapping.
    
    Retourne :
    - flow_data : dictionnaire propre prêt à être mis dans le State
    - mapping_report : dictionnaire récapitulatif avec les colonnes reconnues et inconnues
    """
    mapping = load_saved_mapping()

    flow_data: dict[str, Any] = {}
    recognized_columns: list[str] = []
    unmapped_columns: list[str] = []

    for raw_key, raw_val in raw_flow.items():
        clean_key = str(raw_key).strip()
        norm_val = normalize_value(raw_val)

        if clean_key in mapping:
            target_key = mapping[clean_key]
            flow_data[target_key] = norm_val
            recognized_columns.append(clean_key)
        else:
            flow_data[clean_key] = norm_val
            unmapped_columns.append(clean_key)

    mapping_report = {
        "mapped_columns_count": len(recognized_columns),
        "unmapped_columns_count": len(unmapped_columns),
        "recognized_columns": recognized_columns,
        "unmapped_columns": unmapped_columns,
        "total_raw_columns": len(raw_flow),
    }

    return flow_data, mapping_report
