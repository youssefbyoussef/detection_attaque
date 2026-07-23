from __future__ import annotations
import hashlib
import json
import os
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4
from pydantic import BaseModel
from agent.state import State


AUDIT_FILE_PATH = Path(
    os.getenv(
        "AUDIT_FILE_PATH",
        "logs/soc_audit.jsonl",
    )
)


def current_timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def make_json_safe(value: Any) -> Any:
    if value is None:
        return None

    if isinstance(value, BaseModel):
        return make_json_safe(value.model_dump())

    if isinstance(value, dict):
        return {
            str(key): make_json_safe(item)
            for key, item in value.items()
        }

    if isinstance(value, (list, tuple, set)):
        return [
            make_json_safe(item)
            for item in value
        ]

    if isinstance(value, (datetime, date)):
        return value.isoformat()

    if isinstance(value, (str, int, float, bool)):
        return value

    if hasattr(value, "item"):
        try:
            return value.item()
        except Exception:
            pass

    if hasattr(value, "tolist"):
        try:
            return value.tolist()
        except Exception:
            pass

    return str(value)


def canonical_json(data: dict[str, Any]) -> str:
    return json.dumps(
        make_json_safe(data),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )


def calculate_hash(data: dict[str, Any]) -> str:
    serialized_data = canonical_json(data)

    return hashlib.sha256(
        serialized_data.encode("utf-8")
    ).hexdigest()


def read_last_audit_hash() -> str | None:
    if not AUDIT_FILE_PATH.exists():
        return None

    try:
        with AUDIT_FILE_PATH.open(
            "r",
            encoding="utf-8",
        ) as audit_file:
            last_line = None

            for line in audit_file:
                if line.strip():
                    last_line = line

        if not last_line:
            return None

        last_record = json.loads(last_line)

        return last_record.get("record_hash")

    except Exception:
        return None


def write_audit_record(
    audit_record: dict[str, Any],
) -> None:
    AUDIT_FILE_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    serialized_record = json.dumps(
        make_json_safe(audit_record),
        ensure_ascii=False,
        sort_keys=True,
    )

    with AUDIT_FILE_PATH.open(
        "a",
        encoding="utf-8",
    ) as audit_file:
        audit_file.write(serialized_record + "\n")
        audit_file.flush()
        os.fsync(audit_file.fileno())


def determine_audit_status(state: State) -> str:
    errors = state.get("errors") or []
    final_decision = state.get("final_decision")
    action_plan = state.get("action_plan")

    if errors:
        return "completed_with_errors"

    if not isinstance(final_decision, dict):
        return "incomplete"

    if not isinstance(action_plan, dict):
        return "incomplete"

    return "completed"


def build_audit_record(
    state: State,
    audit_log: list[dict[str, Any]],
    errors: list[str],
) -> dict[str, Any]:
    final_decision = state.get("final_decision") or {}
    action_plan = state.get("action_plan") or {}
    memory_context = state.get("memory_context") or {}

    resolved_identity = (
        state.get("resolved_identity")
        or memory_context.get("current_flow_identity")
        or {}
    )

    previous_hash = (
        state.get("last_audit_hash")
        or read_last_audit_hash()
    )

    record_without_hash = {
        "audit_id": str(uuid4()),
        "audit_timestamp": current_timestamp(),
        "audit_status": determine_audit_status(state),
        "flow": {
            "flow_id": state.get("flow_id"),
            "timestamp": state.get("timestamp"),
            "source": state.get("source"),
            "flow_data": state.get("flow_data"),
        },
        "resolved_identity": {
            "source_ip": resolved_identity.get("source_ip"),
            "destination_ip": resolved_identity.get("destination_ip"),
            "source_port": resolved_identity.get("source_port"),
            "destination_port": resolved_identity.get("destination_port"),
            "protocol": resolved_identity.get("protocol"),
        },
        "model_results": {
            "isolation_result": state.get("isolation_result"),
            "binary_result": state.get("binary_result"),
            "multiclass_result": state.get("multiclass_result"),
        },
        "correlation": {
            "correlation_result": state.get("correlation_result"),
        },
        "memory": {
            "memory_context": memory_context,
            "memory_used": final_decision.get("memory_used", False),
        },
        "decision": {
            "status": final_decision.get("status"),
            "risk_level": final_decision.get("risk_level"),
            "confidence": final_decision.get("confidence"),
            "attack_type": final_decision.get("attack_type"),
            "reason": final_decision.get("reason"),
            "human_validation_required": final_decision.get(
                "human_validation_required"
            ),
            "key_evidence": final_decision.get("key_evidence", []),
        },
        "action": {
            "action_status": action_plan.get("action_status"),
            "priority": action_plan.get("priority"),
            "summary": action_plan.get("summary"),
            "recommended_actions": state.get(
                "recommended_actions",
                action_plan.get("actions", []),
            ),
            "executed_actions": state.get(
                "executed_actions",
                action_plan.get("executed_actions", []),
            ),
            "execution_authorized": action_plan.get(
                "execution_authorized",
                False,
            ),
            "human_validation_required": action_plan.get(
                "human_validation_required"
            ),
        },
        "tool_calls": state.get("tool_calls", []),
        "human_validation": state.get("human_validation"),
        "pipeline_events": audit_log,
        "errors": errors,
        "previous_hash": previous_hash,
    }

    record_hash = calculate_hash(record_without_hash)

    return {
        **record_without_hash,
        "record_hash": record_hash,
    }

def audit_agent(state: State) -> State:
    audit_log = list(state.get("audit_log") or [])
    errors = list(state.get("errors") or [])

    try:
        audit_record = build_audit_record(
            state=state,
            audit_log=audit_log,
            errors=errors,
        )

        write_audit_record(audit_record)

        audit_log.append(
            {
                "timestamp": current_timestamp(),
                "agent": "audit_agent",
                "event": "audit_record_persisted",
                "audit_id": audit_record["audit_id"],
                "audit_status": audit_record[
                    "audit_status"
                ],
                "record_hash": audit_record[
                    "record_hash"
                ],
                "previous_hash": audit_record[
                    "previous_hash"
                ],
                "file_path": str(
                    AUDIT_FILE_PATH
                ),
            }
        )

        return {
            "audit_record": audit_record,
            "audit_id": audit_record["audit_id"],
            "audit_status": audit_record[
                "audit_status"
            ],
            "audit_persisted": True,
            "audit_file_path": str(
                AUDIT_FILE_PATH
            ),
            "last_audit_hash": audit_record[
                "record_hash"
            ],
            "audit_log": audit_log,
            "errors": errors,
        }

    except Exception as exc:
        error_message = (
            f"{type(exc).__name__}: {str(exc)}"
        )

        errors.append(
            f"audit_agent: {error_message}"
        )

        audit_log.append(
            {
                "timestamp": current_timestamp(),
                "agent": "audit_agent",
                "event": "audit_record_failed",
                "flow_id": state.get("flow_id"),
                "error_type": type(exc).__name__,
                "error": str(exc),
            }
        )

        return {
            "audit_record": None,
            "audit_id": None,
            "audit_status": "failed",
            "audit_persisted": False,
            "audit_file_path": str(
                AUDIT_FILE_PATH
            ),
            "audit_log": audit_log,
            "errors": errors,
        }