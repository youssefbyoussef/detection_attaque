import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional
from langchain_core.tools import tool
BASE_DIR = Path(__file__).resolve().parent.parent.parent

AUDIT_FILE = BASE_DIR / "logs" / "soc_audit.jsonl"
MEMORY_AUDIT_FILE = BASE_DIR / "logs" / "memory_updates.jsonl"

MAX_MEMORY_INCIDENTS = 500


def ensure_parent_dir(file_path: Path) -> None:
    file_path.parent.mkdir(parents=True, exist_ok=True)


def append_jsonl(file_path: Path, record: Dict[str, Any]) -> None:
    ensure_parent_dir(file_path)

    with open(file_path, "a", encoding="utf-8") as file:
        file.write(json.dumps(record, ensure_ascii=False) + "\n")


def extract_flow_id_from_incident(incident: Dict[str, Any]) -> Optional[str]:
    return (
        incident.get("flow_id")
        or (incident.get("flow") or {}).get("flow_id")
        or incident.get("id")
    )


def extract_resolved_identity_from_incident(
    incident: Dict[str, Any],
) -> Optional[Dict[str, Any]]:
    candidates = [
        incident.get("resolved_identity"),
        (incident.get("flow") or {}).get("resolved_identity"),
        (incident.get("memory_context") or {}).get("current_flow_identity"),
    ]

    for candidate in candidates:
        if candidate:
            return candidate

    return None


def extract_attack_type(incident: Dict[str, Any]) -> Optional[str]:
    candidates = [
        ((incident.get("correlation") or {}).get("correlation_result") or {}).get("attack_type"),
        ((incident.get("model_results") or {}).get("multiclass_result") or {}).get("prediction"),
        (incident.get("decision") or {}).get("attack_type"),
        (incident.get("correlation_result") or {}).get("attack_type"),
        (incident.get("multiclass_result") or {}).get("prediction"),
        (incident.get("final_decision") or {}).get("attack_type"),
    ]

    for candidate in candidates:
        if candidate:
            return candidate

    return None


def extract_status(incident: Dict[str, Any]) -> Optional[str]:
    candidates = [
        ((incident.get("correlation") or {}).get("correlation_result") or {}).get("status"),
        (incident.get("decision") or {}).get("status"),
        (incident.get("correlation_result") or {}).get("status"),
        (incident.get("final_decision") or {}).get("status"),
    ]

    for candidate in candidates:
        if candidate:
            return candidate

    return None


def extract_risk_level(incident: Dict[str, Any]) -> Optional[str]:
    candidates = [
        incident.get("risk_level"),
        (incident.get("decision") or {}).get("risk_level"),
        (incident.get("final_decision") or {}).get("risk_level"),
    ]

    for candidate in candidates:
        if candidate:
            return candidate

    return None


def summarize_incident_for_memory(incident: Dict[str, Any]) -> Dict[str, Any]:
    identity = extract_resolved_identity_from_incident(incident) or {}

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
        "risk_level": extract_risk_level(incident),
    }
@tool(description="Load recent historical cybersecurity incidents from long-term memory.")
def load_memory_incidents(limit: int = MAX_MEMORY_INCIDENTS) -> str:
    if not AUDIT_FILE.exists():
        return json.dumps([], ensure_ascii=False)

    with open(AUDIT_FILE, "r", encoding="utf-8") as file:
        lines = file.readlines()

    incidents = []

    for line in lines[-limit:]:
        line = line.strip()

        if not line:
            continue

        try:
            incident = json.loads(line)
            incidents.append(summarize_incident_for_memory(incident))
        except json.JSONDecodeError:
            continue

    incidents = [
        incident
        for incident in incidents
        if any(value not in [None, ""] for value in incident.values())
    ]

    return json.dumps(incidents, ensure_ascii=False)


@tool(description="Write a memory management audit event to the memory audit log.")
def write_memory_audit(event: str, payload: Dict[str, Any]) -> str:
    record = {
        "timestamp": datetime.now().isoformat(),
        "agent": "memory_agent",
        "event": event,
        "payload": payload,
    }

    append_jsonl(MEMORY_AUDIT_FILE, record)

    return json.dumps({"saved": True}, ensure_ascii=False)