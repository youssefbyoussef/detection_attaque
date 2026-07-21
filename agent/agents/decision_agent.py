from __future__ import annotations
import json
from datetime import datetime, timezone
from typing import Any, Literal
from langchain_core.messages import SystemMessage, HumanMessage
from pydantic import BaseModel, ConfigDict, Field
from agent.LLM.llm_client import model
from agent.state import State
from agent.prompts.decision_prompt import SYSTEM_PROMPT


class DecisionOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: Literal[
        "normal_traffic",
        "suspicious_unknown_anomaly",
        "confirmed_known_attack",
        "suspected_known_attack",
        "attack_unclassified",
        "needs_review",
    ]

    risk_level: Literal[
        "low",
        "medium",
        "high",
        "critical",
        "unknown",
    ]

    confidence: Literal[
        "low",
        "medium",
        "high",
    ]

    attack_type: str | None = None
    reason: str = Field(min_length=1)
    human_validation_required: bool
    key_evidence: list[str] = Field(default_factory=list)
    memory_used: bool





decision_llm = model.with_structured_output(DecisionOutput)


def current_timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def build_fallback_decision(reason: str) -> dict[str, Any]:
    return DecisionOutput(
        status="needs_review",
        risk_level="unknown",
        confidence="low",
        attack_type=None,
        reason=reason,
        human_validation_required=True,
        key_evidence=[],
        memory_used=False,
    ).model_dump()


def has_memory_context(memory_context: Any) -> bool:
    if memory_context is None:
        return False

    if isinstance(memory_context, str):
        return bool(memory_context.strip())

    if isinstance(memory_context, (dict, list, tuple, set)):
        return len(memory_context) > 0

    return True


def has_model_disagreement(state: State) -> bool:
    correlation_result = state.get("correlation_result")

    if not isinstance(correlation_result, dict):
        return False

    return correlation_result.get("model_disagreement") is True


def apply_safety_rules(
    decision: dict[str, Any],
    state: State,
) -> dict[str, Any]:
    protected_decision = dict(decision)

    risk_level = protected_decision.get("risk_level", "unknown")
    status = protected_decision.get("status", "needs_review")

    if has_model_disagreement(state):
        protected_decision["human_validation_required"] = True

    if risk_level in {"high", "critical"}:
        protected_decision["human_validation_required"] = True

    if status == "needs_review":
        protected_decision["human_validation_required"] = True

    if not has_memory_context(state.get("memory_context")):
        protected_decision["memory_used"] = False

    if status == "normal_traffic":
        protected_decision["attack_type"] = None

    return DecisionOutput.model_validate(
        protected_decision
    ).model_dump()


def extract_structured_response(
    response: Any,
) -> dict[str, Any]:
    if isinstance(response, DecisionOutput):
        return response.model_dump()

    if isinstance(response, dict):
        return DecisionOutput.model_validate(response).model_dump()

    raise ValueError(
        f"Réponse inattendue du LLM : {type(response)}"
    )


def decision_agent(state: State) -> State:
    audit_log = list(state.get("audit_log") or [])
    errors = list(state.get("errors") or [])

    if errors:
        audit_log.append(
            {
                "timestamp": current_timestamp(),
                "agent": "decision_agent",
                "event": "skipped_due_to_previous_errors",
                "errors": errors.copy(),
            }
        )

        return {
            "audit_log": audit_log,
            "errors": errors,
        }

    decision_context = {
        "flow_id": state.get("flow_id"),
        "timestamp": state.get("timestamp"),
        "source": state.get("source"),
        "isolation_result": state.get("isolation_result"),
        "binary_result": state.get("binary_result"),
        "multiclass_result": state.get("multiclass_result"),
        "correlation_result": state.get("correlation_result"),
        "memory_context": state.get("memory_context"),
    }

    try:
        response = decision_llm.invoke(
            [
                SystemMessage(content=SYSTEM_PROMPT),
                HumanMessage(
                    content=json.dumps(
                        decision_context,
                        ensure_ascii=False,
                        indent=2,
                        default=str,
                    )
                ),
            ]
        )

        final_decision = extract_structured_response(response)
        final_decision = apply_safety_rules(
            final_decision,
            state,
        )

        risk_level = final_decision["risk_level"]
        human_validation_required = final_decision[
            "human_validation_required"
        ]

        audit_log.append(
            {
                "timestamp": current_timestamp(),
                "agent": "decision_agent",
                "event": "llm_decision_completed",
                "flow_id": state.get("flow_id"),
                "final_status": final_decision["status"],
                "risk_level": risk_level,
                "confidence": final_decision["confidence"],
                "attack_type": final_decision["attack_type"],
                "human_validation_required": (
                    human_validation_required
                ),
                "memory_used": final_decision["memory_used"],
            }
        )

        return {
            "final_decision": final_decision,
            "risk_level": risk_level,
            "human_validation_required": (
                human_validation_required
            ),
            "audit_log": audit_log,
            "errors": errors,
        }

    except Exception as exc:
        error_message = f"{type(exc).__name__}: {str(exc)}"

        final_decision = build_fallback_decision(
            "Erreur pendant l'exécution du decision_agent."
        )

        errors.append(
            f"decision_agent: {error_message}"
        )

        audit_log.append(
            {
                "timestamp": current_timestamp(),
                "agent": "decision_agent",
                "event": "llm_decision_failed",
                "flow_id": state.get("flow_id"),
                "error_type": type(exc).__name__,
                "error": str(exc),
                "fallback_status": final_decision["status"],
                "human_validation_required": True,
            }
        )

        return {
            "final_decision": final_decision,
            "risk_level": final_decision["risk_level"],
            "human_validation_required": (
                final_decision["human_validation_required"]
            ),
            "audit_log": audit_log,
            "errors": errors,
        }