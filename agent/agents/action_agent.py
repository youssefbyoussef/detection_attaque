from __future__ import annotations
import json
from datetime import datetime, timezone
from typing import Any, Literal
from langchain.agents import create_agent
from pydantic import BaseModel, ConfigDict, Field
from agent.LLM.llm_client import model
from agent.state import State
from agent.prompts.decision_prompt import (
    DECISION_PROMPT_NAME,
    DECISION_PROMPT_VERSION,
    SYSTEM_PROMPT,
)


class ActionItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    action: Literal[
        "no_action",
        "continue_monitoring",
        "increase_monitoring",
        "create_alert",
        "collect_additional_context",
        "capture_traffic",
        "notify_soc_analyst",
        "escalate_incident",
        "rate_limit_source",
        "block_source",
        "isolate_source",
    ]

    target: str | None = None
    reason: str = Field(min_length=1)
    requires_human_approval: bool


class ActionOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    action_status: Literal[
        "no_action",
        "recommendation_only",
        "awaiting_human_validation",
        "ready_for_execution",
        "blocked",
    ]

    priority: Literal[
        "low",
        "medium",
        "high",
        "critical",
        "unknown",
    ]

    summary: str = Field(min_length=1)
    actions: list[ActionItem] = Field(default_factory=list)
    human_validation_required: bool
    execution_authorized: bool
    executed_actions: list[str] = Field(default_factory=list)

action_llm_agent = create_agent(
    model=model,
    tools=[],
    system_prompt=SYSTEM_PROMPT,
    response_format=ActionOutput,
)


def current_timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def build_fallback_action(reason: str) -> dict[str, Any]:
    return ActionOutput(
        action_status="blocked",
        priority="unknown",
        summary=reason,
        actions=[
            ActionItem(
                action="notify_soc_analyst",
                target=None,
                reason=reason,
                requires_human_approval=False,
            )
        ],
        human_validation_required=True,
        execution_authorized=False,
        executed_actions=[],
    ).model_dump()


def extract_structured_response(
    response: dict[str, Any],
) -> dict[str, Any]:
    structured_response = response.get("structured_response")

    if structured_response is None:
        raise ValueError(
            "La réponse ne contient pas structured_response."
        )

    if isinstance(structured_response, ActionOutput):
        return structured_response.model_dump()

    return ActionOutput.model_validate(
        structured_response
    ).model_dump()


def apply_safety_rules(
    action_plan: dict[str, Any],
    state: State,
) -> dict[str, Any]:
    protected_plan = dict(action_plan)

    final_decision = state.get("final_decision") or {}

    status = final_decision.get(
        "status",
        "needs_review",
    )

    risk_level = final_decision.get(
        "risk_level",
        "unknown",
    )

    decision_requires_human = final_decision.get(
        "human_validation_required",
        True,
    )

    protected_plan["execution_authorized"] = False
    protected_plan["executed_actions"] = []

    actions = protected_plan.get("actions") or []
    protected_actions = []

    disruptive_actions = {
        "block_source",
        "isolate_source",
        "rate_limit_source",
    }

    for action_data in actions:
        action_item = ActionItem.model_validate(
            action_data
        ).model_dump()

        if action_item["action"] in disruptive_actions:
            action_item["requires_human_approval"] = True

        protected_actions.append(action_item)

    protected_plan["actions"] = protected_actions

    if status == "normal_traffic":
        protected_plan["action_status"] = "no_action"
        protected_plan["priority"] = "low"
        protected_plan["human_validation_required"] = False

        safe_actions = [
            action
            for action in protected_actions
            if action["action"] in {
                "no_action",
                "continue_monitoring",
            }
        ]

        if not safe_actions:
            safe_actions = [
                ActionItem(
                    action="continue_monitoring",
                    target=None,
                    reason="Le trafic a été classé comme normal.",
                    requires_human_approval=False,
                ).model_dump()
            ]

        protected_plan["actions"] = safe_actions

    if status in {
        "suspicious_unknown_anomaly",
        "suspected_known_attack",
        "attack_unclassified",
        "needs_review",
    }:
        protected_plan["human_validation_required"] = True
        protected_plan["action_status"] = (
            "awaiting_human_validation"
        )

    if decision_requires_human:
        protected_plan["human_validation_required"] = True
        protected_plan["action_status"] = (
            "awaiting_human_validation"
        )

    if risk_level in {"high", "critical"}:
        protected_plan["human_validation_required"] = True
        protected_plan["action_status"] = (
            "awaiting_human_validation"
        )

    return ActionOutput.model_validate(
        protected_plan
    ).model_dump()


def action_agent(state: State) -> State:
    audit_log = list(state.get("audit_log") or [])
    errors = list(state.get("errors") or [])

    final_decision = state.get("final_decision")

    if not isinstance(final_decision, dict):
        action_plan = build_fallback_action(
            "Aucune décision finale exploitable n'est disponible."
        )

        audit_log.append(
            {
                "timestamp": current_timestamp(),
                "agent": "action_agent",
                "event": "action_blocked_missing_decision",
                "flow_id": state.get("flow_id"),
                "prompt_name": DECISION_PROMPT_NAME,
                "prompt_version": DECISION_PROMPT_VERSION,
            }
        )

        return {
            "action_plan": action_plan,
            "action_status": action_plan["action_status"],
            "recommended_actions": action_plan["actions"],
            "executed_actions": [],
            "audit_log": audit_log,
            "errors": errors,
        }

    action_context = {
        "flow_id": state.get("flow_id"),
        "timestamp": state.get("timestamp"),
        "source": state.get("source"),
        "final_decision": final_decision,
        "risk_level": state.get(
            "risk_level",
            final_decision.get("risk_level"),
        ),
        "human_validation_required": state.get(
            "human_validation_required",
            final_decision.get(
                "human_validation_required",
                True,
            ),
        ),
        "correlation_result": state.get(
            "correlation_result"
        ),
    }

    try:
        response = action_llm_agent.invoke(
            {
                "messages": [
                    {
                        "role": "user",
                        "content": json.dumps(
                            action_context,
                            ensure_ascii=False,
                            indent=2,
                            default=str,
                        ),
                    }
                ]
            }
        )

        action_plan = extract_structured_response(
            response
        )

        action_plan = apply_safety_rules(
            action_plan,
            state,
        )

        audit_log.append(
            {
                "timestamp": current_timestamp(),
                "agent": "action_agent",
                "event": "action_plan_completed",
                "flow_id": state.get("flow_id"),
                "action_status": action_plan[
                    "action_status"
                ],
                "priority": action_plan["priority"],
                "recommended_action_count": len(
                    action_plan["actions"]
                ),
                "human_validation_required": (
                    action_plan[
                        "human_validation_required"
                    ]
                ),
                "execution_authorized": False,
                "executed_action_count": 0,
            }
        )

        return {
            "action_plan": action_plan,
            "action_status": action_plan[
                "action_status"
            ],
            "recommended_actions": action_plan[
                "actions"
            ],
            "executed_actions": [],
            "audit_log": audit_log,
            "errors": errors,
        }

    except Exception as exc:
        error_message = (
            f"{type(exc).__name__}: {str(exc)}"
        )

        action_plan = build_fallback_action(
            "Erreur pendant l'exécution de l'action_agent."
        )

        errors.append(
            f"action_agent: {error_message}"
        )

        audit_log.append(
            {
                "timestamp": current_timestamp(),
                "agent": "action_agent",
                "event": "action_plan_failed",
                "flow_id": state.get("flow_id"),
                "error_type": type(exc).__name__,
                "error": str(exc),
                "fallback_status": action_plan[
                    "action_status"
                ],
                "execution_authorized": False,
            }
        )

        return {
            "action_plan": action_plan,
            "action_status": action_plan[
                "action_status"
            ],
            "recommended_actions": action_plan[
                "actions"
            ],
            "executed_actions": [],
            "audit_log": audit_log,
            "errors": errors,
        }