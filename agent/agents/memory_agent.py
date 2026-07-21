import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from agent.state import State


BASE_DIR = Path(__file__).resolve().parent.parent.parent
AUDIT_FILE = BASE_DIR / "logs" / "soc_audit.jsonl"

MAX_MEMORY_INCIDENTS = 500
MAX_SIMILAR_INCIDENTS = 5


FIELD_ALIASES = {
    "source_ip": {
        "srcip",
        "sourceip",
        "source_ip",
        "src_ip",
        "id_orig_h"
    },
    "destination_ip": {
        "dstip",
        "destinationip",
        "destination_ip",
        "dst_ip",
        "id_resp_h"
    },
    "source_port": {
        "srcport",
        "sourceport",
        "source_port",
        "src_port",
        "id_orig_p"
    },
    "destination_port": {
        "dstport",
        "destinationport",
        "destination_port",
        "dst_port",
        "id_resp_p"
    },
    "protocol": {
        "protocol",
        "proto"
    }
}


def normalize_key(key: str) -> str:
    """
    Normalise un nom de colonne.

    Exemples :
    - "Source IP"  -> "sourceip"
    - "source_ip"  -> "sourceip"
    - "Source-IP"  -> "sourceip"
    - "SrcIP"      -> "srcip"
    """
    return re.sub(r"[^a-z0-9]", "", key.lower())


def build_normalized_lookup(data: Dict[str, Any]) -> Dict[str, Any]:
    return {
        normalize_key(key): value
        for key, value in data.items()
    }


def get_value_from_aliases(
    lookup: Dict[str, Any],
    aliases: set
) -> Optional[Any]:
    for alias in aliases:
        value = lookup.get(normalize_key(alias))

        if value not in [None, ""]:
            return value

    return None


def extract_flow_identity(flow_data: Dict[str, Any]) -> Dict[str, Any]:
    """
    Extrait les informations réseau principales si elles existent.

    Avec CIC-IDS2017, les IP peuvent être absentes.
    Ce n'est pas une erreur.
    """
    if not flow_data:
        return {
            "source_ip": None,
            "destination_ip": None,
            "source_port": None,
            "destination_port": None,
            "protocol": None
        }

    lookup = build_normalized_lookup(flow_data)

    return {
        field_name: get_value_from_aliases(lookup, aliases)
        for field_name, aliases in FIELD_ALIASES.items()
    }


def load_recent_incidents(limit: int = MAX_MEMORY_INCIDENTS) -> List[Dict[str, Any]]:
    if not AUDIT_FILE.exists():
        return []

    with open(AUDIT_FILE, "r", encoding="utf-8") as file:
        lines = file.readlines()

    incidents = []

    for line in lines[-limit:]:
        line = line.strip()

        if not line:
            continue

        try:
            incidents.append(json.loads(line))
        except json.JSONDecodeError:
            continue

    return incidents


def extract_flow_data_from_incident(incident: Dict[str, Any]) -> Dict[str, Any]:
    """
    Compatible avec plusieurs formats d'audit.

    Format plat :
    {
        "flow_data": {...}
    }

    Format structuré :
    {
        "flow": {
            "flow_data": {...}
        }
    }
    """
    flow_nested = incident.get("flow") or {}
    flow_data_flat = incident.get("flow_data") or {}

    return (
        flow_nested.get("flow_data")
        or flow_data_flat
        or {}
    )


def extract_flow_id_from_incident(incident: Dict[str, Any]) -> Optional[str]:
    flow_nested = incident.get("flow") or {}

    return (
        incident.get("flow_id")
        or flow_nested.get("flow_id")
    )


def extract_attack_type(incident: Dict[str, Any]) -> Optional[str]:
    """
    Compatible avec plusieurs formats d'audit.

    Format structuré :
    {
        "correlation": {"correlation_result": {...}},
        "model_results": {"multiclass_result": {...}},
        "decision": {...}
    }

    Format plat :
    {
        "correlation_result": {...},
        "multiclass_result": {...},
        "final_decision": {...}
    }
    """

    # Format structuré
    correlation_result_nested = (
        incident.get("correlation") or {}
    ).get("correlation_result") or {}

    multiclass_result_nested = (
        incident.get("model_results") or {}
    ).get("multiclass_result") or {}

    decision_nested = incident.get("decision") or {}

    # Format plat
    correlation_result_flat = incident.get("correlation_result") or {}
    multiclass_result_flat = incident.get("multiclass_result") or {}
    final_decision_flat = incident.get("final_decision") or {}

    return (
        correlation_result_nested.get("attack_type")
        or multiclass_result_nested.get("prediction")
        or decision_nested.get("attack_type")
        or correlation_result_flat.get("attack_type")
        or multiclass_result_flat.get("prediction")
        or final_decision_flat.get("attack_type")
    )


def extract_status(incident: Dict[str, Any]) -> Optional[str]:
    # Format structuré
    correlation_result_nested = (
        incident.get("correlation") or {}
    ).get("correlation_result") or {}

    decision_nested = incident.get("decision") or {}

    # Format plat
    correlation_result_flat = incident.get("correlation_result") or {}
    final_decision_flat = incident.get("final_decision") or {}

    return (
        correlation_result_nested.get("status")
        or decision_nested.get("status")
        or correlation_result_flat.get("status")
        or final_decision_flat.get("status")
    )


def extract_risk_level(incident: Dict[str, Any]) -> Optional[str]:
    decision_nested = incident.get("decision") or {}
    final_decision_flat = incident.get("final_decision") or {}

    return (
        incident.get("risk_level")
        or decision_nested.get("risk_level")
        or final_decision_flat.get("risk_level")
    )


def same_value(value_1: Any, value_2: Any) -> bool:
    if value_1 in [None, ""] or value_2 in [None, ""]:
        return False

    return str(value_1).lower() == str(value_2).lower()


def summarize_incident(incident: Dict[str, Any]) -> Dict[str, Any]:
    flow_data = extract_flow_data_from_incident(incident)
    identity = extract_flow_identity(flow_data)

    return {
        "flow_id": extract_flow_id_from_incident(incident),
        "timestamp": incident.get("timestamp") or incident.get("saved_at"),
        "source_ip": identity.get("source_ip"),
        "destination_ip": identity.get("destination_ip"),
        "source_port": identity.get("source_port"),
        "destination_port": identity.get("destination_port"),
        "protocol": identity.get("protocol"),
        "status": extract_status(incident),
        "attack_type": extract_attack_type(incident),
        "risk_level": extract_risk_level(incident)
    }


def deduplicate_incidents(incidents: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    seen = set()
    unique_incidents = []

    for incident in incidents:
        incident_id = (
            extract_flow_id_from_incident(incident)
            or incident.get("timestamp")
            or incident.get("saved_at")
        )

        if incident_id in seen:
            continue

        seen.add(incident_id)
        unique_incidents.append(incident)

    return unique_incidents


def build_memory_summary(
    same_source_ip_count: int,
    same_attack_type_count: int,
    same_status_count: int,
    recent_high_risk_count: int,
    source_ip: Optional[Any],
    attack_type: Optional[str],
    status: Optional[str]
) -> Tuple[str, str, str]:

    if same_source_ip_count >= 3:
        return (
            "high",
            "strong",
            f"La source IP {source_ip} apparaît dans plusieurs incidents précédents."
        )

    if attack_type is not None and same_attack_type_count >= 3:
        return (
            "high",
            "strong",
            f"Le type d'attaque {attack_type} a été observé plusieurs fois récemment."
        )

    if same_source_ip_count > 0:
        return (
            "elevated",
            "strong",
            f"La source IP {source_ip} a déjà été observée dans l'historique."
        )

    if attack_type is not None and same_attack_type_count > 0:
        return (
            "elevated",
            "medium",
            f"Le type d'attaque {attack_type} existe déjà dans l'historique."
        )

    if recent_high_risk_count >= 3:
        return (
            "context_only",
            "weak",
            "Plusieurs incidents à risque élevé existent récemment, mais sans correspondance directe avec ce flow."
        )

    if status is not None and same_status_count > 0:
        return (
            "context_only",
            "weak",
            f"Des incidents avec le même statut {status} existent, mais sans similarité forte."
        )

    return (
        "none",
        "none",
        "Aucun contexte historique significatif trouvé."
    )


def memory_agent(state: State) -> State:
    audit_log = state.get("audit_log", [])
    errors = state.get("errors", [])

    flow_data = state.get("flow_data") or {}
    correlation_result = state.get("correlation_result") or {}
    multiclass_result = state.get("multiclass_result") or {}

    current_identity = extract_flow_identity(flow_data)

    current_status = correlation_result.get("status")

    current_attack_type = (
        correlation_result.get("attack_type")
        or multiclass_result.get("prediction")
    )

    current_source_ip = current_identity.get("source_ip")

    incidents = load_recent_incidents()

    same_source_ip_incidents = []
    same_attack_type_incidents = []
    same_status_incidents = []
    recent_high_risk_incidents = []

    for incident in incidents:
        incident_flow_data = extract_flow_data_from_incident(incident)
        incident_identity = extract_flow_identity(incident_flow_data)

        incident_source_ip = incident_identity.get("source_ip")
        incident_attack_type = extract_attack_type(incident)
        incident_status = extract_status(incident)
        incident_risk_level = extract_risk_level(incident)

        if same_value(current_source_ip, incident_source_ip):
            same_source_ip_incidents.append(incident)

        if current_attack_type and incident_attack_type == current_attack_type:
            same_attack_type_incidents.append(incident)

        if current_status and incident_status == current_status:
            same_status_incidents.append(incident)

        if incident_risk_level in ["high", "critical"]:
            recent_high_risk_incidents.append(incident)

    memory_risk_hint, memory_strength, memory_summary = build_memory_summary(
    same_source_ip_count=len(same_source_ip_incidents),
    same_attack_type_count=len(same_attack_type_incidents),
    same_status_count=len(same_status_incidents),
    recent_high_risk_count=len(recent_high_risk_incidents),
    source_ip=current_source_ip,
    attack_type=current_attack_type,
    status=current_status
)
    similar_incidents = deduplicate_incidents(
        same_source_ip_incidents
        + same_attack_type_incidents
        
    )

    memory_context = {
        "enabled": True,
        "audit_file": str(AUDIT_FILE),
        "incidents_loaded": len(incidents),
        "memory_strength": memory_strength,
        "current_flow_identity": current_identity,
        "current_status": current_status,
        "current_attack_type": current_attack_type,

        "same_source_ip_count": len(same_source_ip_incidents),
        "same_attack_type_count": len(same_attack_type_incidents),
        "same_status_count": len(same_status_incidents),
        "recent_high_risk_count": len(recent_high_risk_incidents),

        "memory_risk_hint": memory_risk_hint,
        "memory_summary": memory_summary,

        "similar_incidents": [
            summarize_incident(incident)
            for incident in similar_incidents[-MAX_SIMILAR_INCIDENTS:]
        ]
    }

    audit_log.append({
        "timestamp": datetime.now().isoformat(),
        "agent": "memory_agent",
        "event": "memory_context_created",
        "incidents_loaded": len(incidents),
        "current_status": current_status,
        "current_attack_type": current_attack_type,
        "same_source_ip_count": len(same_source_ip_incidents),
        "same_attack_type_count": len(same_attack_type_incidents),
        "same_status_count": len(same_status_incidents),
        "recent_high_risk_count": len(recent_high_risk_incidents),
        "memory_risk_hint": memory_risk_hint
    })

    return {
        "memory_context": memory_context,
        "audit_log": audit_log,
        "errors": errors
    }