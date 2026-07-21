import json
from typing import Dict, Any
import pandas as pd
from langchain_core.tools import tool
from agent.Tools.model_tools import (
    detect_anomaly,
    detect_binary_attack,
    classify_attack_type
)

@tool
def isolation_forest_tool(flow_data: Dict[str, Any]) -> str:
    """
    Analyse un flow réseau avec Isolation Forest.
    Retourne une prédiction Normal ou Pas_Normal.
    """
    flow_df = pd.DataFrame([flow_data])
    result = detect_anomaly(flow_df)

    return json.dumps(result, ensure_ascii=False, default=str)

@tool
def binary_random_forest_tool(flow_data: Dict[str, Any]) -> str:
    """
    Analyse un flow réseau avec le modèle Random Forest binaire.
    Retourne Benign ou Attack.
    """
    flow_df = pd.DataFrame([flow_data])
    result = detect_binary_attack(flow_df)

    return json.dumps(result, ensure_ascii=False, default=str)

@tool
def multiclass_random_forest_tool(flow_data: Dict[str, Any]) -> str:
    """
    Analyse un flow réseau avec le modèle Random Forest multiclasses.
    Retourne le type d'attaque prédit.
    """
    flow_df = pd.DataFrame([flow_data])
    result = classify_attack_type(flow_df)

    return json.dumps(result, ensure_ascii=False, default=str)