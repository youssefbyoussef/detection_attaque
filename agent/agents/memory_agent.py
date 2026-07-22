import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional
from langchain.agents import create_agent
from agent.Tools.memory_tool import load_memory_incidents, write_memory_audit
from pydantic import BaseModel, Field
from agent.state import State
from agent.LLM.llm_client import model
BASE_DIR = Path(__file__).resolve().parent.parent.parent

AUDIT_FILE = BASE_DIR / "logs" / "soc_audit.jsonl"
MEMORY_AUDIT_FILE = BASE_DIR / "logs" / "memory_updates.jsonl"
PROMPT_FILE = BASE_DIR / "agent" / "prompts" / "memory_agent_prompt.txt"

MAX_MEMORY_INCIDENTS = 500

CANONICAL_FIELDS = [
    "source_ip",
    "destination_ip",
    "source_port",
    "destination_port",
    "protocol",
]

class SchemaResolution(BaseModel):
    field_mapping: Dict[str, Optional[str]] = Field(default_factory=dict)
    resolved_identity: Dict[str, Any] = Field(default_factory=dict)
    confidence: Dict[str, float] = Field(default_factory=dict)
    ambiguous_fields: List[str] = Field(default_factory=list)
    schema_reasoning: str = ""


class ExperienceMemory(BaseModel):
    memory_risk_hint: str = "none"
    memory_strength: str = "none"
    known_entities: List[Dict[str, Any]] = Field(default_factory=list)
    similar_incident_ids: List[str] = Field(default_factory=list)
    memory_summary: str = ""
    experience_reasoning: str = ""


class MemoryManagementTrace(BaseModel):
    short_term_memory_used: bool = False
    working_memory_built: bool = False
    long_term_memory_used: bool = False
    retrieval_performed: bool = False
    memory_updated: bool = False
    audit_required: bool = True


class MemoryAgentOutput(BaseModel):
    schema_resolution: SchemaResolution = Field(default_factory=SchemaResolution)
    experience_memory: ExperienceMemory = Field(default_factory=ExperienceMemory)
    memory_management_trace: MemoryManagementTrace = Field(default_factory=MemoryManagementTrace)


def normalize_key(key: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(key).lower())


def ensure_parent_dir(file_path: Path) -> None:
    file_path.parent.mkdir(parents=True, exist_ok=True)


def append_jsonl(file_path: Path, record: Dict[str, Any]) -> None:
    ensure_parent_dir(file_path)

    with open(file_path, "a", encoding="utf-8") as file:
        file.write(json.dumps(record, ensure_ascii=False) + "\n")


def load_prompt() -> str:
    if not PROMPT_FILE.exists():
        raise FileNotFoundError(f"Prompt file not found: {PROMPT_FILE}")

    return PROMPT_FILE.read_text(encoding="utf-8")


def extract_flow_id_from_incident(incident: Dict[str, Any]) -> Optional[str]:
    return (
        incident.get("flow_id")
        or (incident.get("flow") or {}).get("flow_id")
        or incident.get("id")
    )


def extract_resolved_identity_from_incident(incident: Dict[str, Any]) -> Optional[Dict[str, Any]]:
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


def build_flow_columns(flow_data: Dict[str, Any]) -> List[Dict[str, Any]]:
    return [
        {
            "column_name": key,
            "normalized_name": normalize_key(key),
            "example_value": value,
            "python_type": type(value).__name__,
        }
        for key, value in flow_data.items()
    ]





system_prompt = load_prompt()

memory_management_agent = create_agent(
    model=model,
    tools=[
        load_memory_incidents,
        write_memory_audit,
    ],
    system_prompt=system_prompt,
    response_format=MemoryAgentOutput,
)


def build_memory_agent_user_payload(state: State) -> Dict[str, Any]:
    flow_data = state.get("flow_data") or {}
    correlation_result = state.get("correlation_result") or {}
    multiclass_result = state.get("multiclass_result") or {}
    anomaly_result = state.get("anomaly_result") or {}
    binary_result = state.get("binary_result") or {}

    return {
        "short_term_memory": {
            "flow_data": flow_data,
            "available_columns": build_flow_columns(flow_data),
            "model_results": {
                "anomaly_result": anomaly_result,
                "binary_result": binary_result,
                "multiclass_result": multiclass_result,
                "correlation_result": correlation_result,
            },
        },
        "long_term_memory_instruction": {
            "tool_to_use": "load_memory_incidents",
            "purpose": "retrieve relevant historical incidents for memory reasoning",
            "max_incidents": MAX_MEMORY_INCIDENTS,
        },
        "agent_contract": {
            "canonical_fields": CANONICAL_FIELDS,
            "must_apply_memory_management_pattern": True,
            "must_resolve_schema_dynamically": True,
            "must_not_use_static_alias_table": True,
            "must_not_decide_final_security_action": True,
        },
    }


def build_fallback_memory_output(error: Exception) -> MemoryAgentOutput:
    return MemoryAgentOutput(
        schema_resolution=SchemaResolution(
            field_mapping={field: None for field in CANONICAL_FIELDS},
            resolved_identity={field: None for field in CANONICAL_FIELDS},
            confidence={field: 0.0 for field in CANONICAL_FIELDS},
            ambiguous_fields=[],
            schema_reasoning=str(error),
        ),
        experience_memory=ExperienceMemory(
            memory_risk_hint="none",
            memory_strength="none",
            known_entities=[],
            similar_incident_ids=[],
            memory_summary="Memory Management indisponible.",
            experience_reasoning=str(error),
        ),
        memory_management_trace=MemoryManagementTrace(
            short_term_memory_used=False,
            working_memory_built=False,
            long_term_memory_used=False,
            retrieval_performed=False,
            memory_updated=False,
            audit_required=True,
        ),
    )


def invoke_memory_management_agent(state: State) -> MemoryAgentOutput:
    payload = build_memory_agent_user_payload(state)

    result = memory_management_agent.invoke({
        "messages": [
            {
                "role": "user",
                "content": json.dumps(payload, indent=2, ensure_ascii=False),
            }
        ]
    })

    structured_response = result.get("structured_response")

    if isinstance(structured_response, MemoryAgentOutput):
        return structured_response

    return MemoryAgentOutput.model_validate(structured_response)


def memory_agent(state: State) -> State:
    audit_log = state.get("audit_log", [])
    errors = state.get("errors", [])

    try:
        memory_output = invoke_memory_management_agent(state)

    except Exception as error:
        append_jsonl(MEMORY_AUDIT_FILE, {
            "timestamp": datetime.now().isoformat(),
            "agent": "memory_agent",
            "event": "memory_management_agent_failed",
            "error": str(error),
        })

        memory_output = build_fallback_memory_output(error)

        errors.append({
            "agent": "memory_agent",
            "error": str(error),
        })

    schema_resolution = memory_output.schema_resolution
    experience_memory = memory_output.experience_memory
    memory_trace = memory_output.memory_management_trace

    memory_context = {
        "enabled": True,
        "schema_resolution": schema_resolution.model_dump(),
        "current_flow_identity": schema_resolution.resolved_identity,
        "memory_risk_hint": experience_memory.memory_risk_hint,
        "memory_strength": experience_memory.memory_strength,
        "memory_summary": experience_memory.memory_summary,
        "known_entities": experience_memory.known_entities,
        "similar_incident_ids": experience_memory.similar_incident_ids,
        "experience_reasoning": experience_memory.experience_reasoning,
        "memory_management_trace": memory_trace.model_dump(),
        "important_note": (
            "La mémoire fournit un contexte historique. "
            "Elle ne constitue pas une preuve d'attaque et ne remplace pas les modèles de détection."
        ),
    }

    audit_log.append({
        "timestamp": datetime.now().isoformat(),
        "agent": "memory_agent",
        "event": "memory_context_created",
        "current_flow_identity": memory_context["current_flow_identity"],
        "memory_risk_hint": memory_context["memory_risk_hint"],
        "memory_strength": memory_context["memory_strength"],
        "memory_management_trace": memory_context["memory_management_trace"],
    })

    return {
        "memory_context": memory_context,
        "audit_log": audit_log,
        "errors": errors,
    }