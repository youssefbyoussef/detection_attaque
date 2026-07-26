from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any, Literal

from langchain.agents import create_agent
from pydantic import BaseModel, ConfigDict, Field

from agent.LLM.llm_client import model
from agent.state import State
from agent.Tools.defensive_tools import DEFENSIVE_TOOLS
from agent.prompts.action_agent_prompt import (
    ACTION_PROMPT_NAME,
    ACTION_PROMPT_VERSION,
    ACTION_SYSTEM_PROMPT,
)


class ActionItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    action: Literal[
        "no_action",
        "continue_monitoring",
        "create_alert",
        "get_firewall_status",
        "rate_limit_ip",
        "block_ip_temp",
        "unblock_ip",
        "request_human_review",
    ]

    target: str | None = None
    reason: str = Field(min_length=1)
    requires_human_approval: bool = False


class ActionOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    action_status: Literal[
        "no_action",
        "executed",
        "partial_execution",
        "awaiting_human_validation",
        "rejected",
        "failed",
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
    executed_actions: list[dict[str, Any]] = Field(default_factory=list)


action_llm_agent = create_agent(
    model=model,
    tools=DEFENSIVE_TOOLS,
    system_prompt=ACTION_SYSTEM_PROMPT,
    response_format=ActionOutput,
)


def current_timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def get_message_value(message: Any, key: str, default: Any = None) -> Any:
    if isinstance(message, dict):
        return message.get(key, default)
    return getattr(message, key, default)


def parse_tool_content(content: Any) -> Any:
    if isinstance(content, (dict, list)):
        return content

    if not isinstance(content, str):
        return {"raw": str(content)}

    try:
        return json.loads(content)
    except json.JSONDecodeError:
        return {"raw": content}


def extract_structured_response(response: dict[str, Any]) -> dict[str, Any]:
    structured_response = response.get("structured_response")

    if structured_response is None:
        raise ValueError("La réponse ne contient pas structured_response.")

    if isinstance(structured_response, ActionOutput):
        return structured_response.model_dump()

    return ActionOutput.model_validate(structured_response).model_dump()


def extract_tool_activity(
    response: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    messages = response.get("messages") or []

    tool_calls: list[dict[str, Any]] = []
    executed_actions: list[dict[str, Any]] = []

    for message in messages:
        message_type = get_message_value(message, "type")
        message_name = get_message_value(message, "name")
        message_content = get_message_value(message, "content")

        requested_tool_calls = get_message_value(message, "tool_calls", None)

        if requested_tool_calls:
            for call in requested_tool_calls:
                if isinstance(call, dict):
                    tool_calls.append(
                        {
                            "tool": call.get("name"),
                            "args": call.get("args"),
                            "id": call.get("id"),
                            "status": "requested",
                            "timestamp": current_timestamp(),
                        }
                    )

        if message_type == "tool" or message.__class__.__name__ == "ToolMessage":
            result = parse_tool_content(message_content)

            action_name = None
            if isinstance(result, dict):
                action_name = (
                    result.get("action")
                    or result.get("tool")
                    or result.get("result", {}).get("action")
                )

            executed_action = {
                "tool": message_name or action_name,
                "action": action_name or message_name,
                "tool_call_id": get_message_value(message, "tool_call_id"),
                "result": result,
                "timestamp": current_timestamp(),
            }

            executed_actions.append(executed_action)

            tool_calls.append(
                {
                    "tool": message_name or action_name,
                    "result": result,
                    "status": "completed",
                    "timestamp": current_timestamp(),
                }
            )

    return tool_calls, executed_actions


def build_no_action(reason: str) -> dict[str, Any]:
    return ActionOutput(
        action_status="no_action",
        priority="low",
        summary=reason,
        actions=[
            ActionItem(
                action="continue_monitoring",
                target=None,
                reason=reason,
                requires_human_approval=False,
            )
        ],
        human_validation_required=False,
        execution_authorized=False,
        executed_actions=[],
    ).model_dump()


def build_fallback_action(reason: str) -> dict[str, Any]:
    return ActionOutput(
        action_status="failed",
        priority="unknown",
        summary=reason,
        actions=[
            ActionItem(
                action="request_human_review",
                target=None,
                reason=reason,
                requires_human_approval=True,
            )
        ],
        human_validation_required=True,
        execution_authorized=False,
        executed_actions=[],
    ).model_dump()


def get_first_available(data: dict[str, Any], keys: list[str]) -> Any:
    for key in keys:
        value = data.get(key)
        if value not in (None, ""):
            return value
    return None


def extract_source_ip(state: State) -> str | None:
    if state.get("source_ip"):
        return str(state.get("source_ip"))

    flow_data = state.get("flow_data") or {}

    if not isinstance(flow_data, dict):
        return None

    value = get_first_available(
        flow_data,
        [
            "Source IP",
            "Src IP",
            "source_ip",
            "src_ip",
            "srcip",
            "SourceIP",
            "src_addr",
        ],
    )

    return str(value) if value is not None else None


def extract_destination_ip(state: State) -> str | None:
    if state.get("destination_ip"):
        return str(state.get("destination_ip"))

    flow_data = state.get("flow_data") or {}

    if not isinstance(flow_data, dict):
        return None

    value = get_first_available(
        flow_data,
        [
            "Destination IP",
            "Dst IP",
            "destination_ip",
            "dst_ip",
            "dstip",
            "DestinationIP",
            "dst_addr",
        ],
    )

    return str(value) if value is not None else None


def is_normal_traffic(state: State) -> bool:
    final_decision = state.get("final_decision") or {}
    binary_result = state.get("binary_result") or {}
    correlation_result = state.get("correlation_result") or {}

    if final_decision.get("status") == "normal_traffic":
        return True

    if (
        binary_result.get("prediction") == "Benign"
        and correlation_result.get("status") == "normal"
    ):
        return True

    return False


def normalize_action_plan(
    raw_action_plan: dict[str, Any],
    executed_actions: list[dict[str, Any]],
    state: State,
) -> dict[str, Any]:
    final_decision = state.get("final_decision") or {}

    decision_status = final_decision.get("status", "needs_review")
    risk_level = final_decision.get("risk_level", "unknown")
    decision_requires_human = final_decision.get(
        "human_validation_required",
        False,
    )

    action_plan = dict(raw_action_plan)
    action_plan["executed_actions"] = executed_actions

    disruptive_tools = {
        "block_ip_temp",
        "rate_limit_ip",
        "unblock_ip",
    }

    disruptive_executed = [
        action
        for action in executed_actions
        if action.get("tool") in disruptive_tools
        or action.get("action") in disruptive_tools
    ]

    alert_executed = [
        action
        for action in executed_actions
        if action.get("tool") == "create_alert"
        or action.get("action") == "create_alert"
    ]

    if decision_status == "normal_traffic":
        return build_no_action(
            "Le trafic est normal. Aucune action défensive requise."
        )

    if decision_status in {
        "suspicious_unknown_anomaly",
        "attack_unclassified",
        "needs_review",
    }:
        action_plan["human_validation_required"] = True
        action_plan["execution_authorized"] = False
        action_plan["action_status"] = "awaiting_human_validation"
        return ActionOutput.model_validate(action_plan).model_dump()

    if decision_requires_human:
        action_plan["human_validation_required"] = True
        action_plan["execution_authorized"] = False

        if alert_executed:
            action_plan["action_status"] = "awaiting_human_validation"
        else:
            action_plan["action_status"] = "awaiting_human_validation"

        return ActionOutput.model_validate(action_plan).model_dump()

    if disruptive_executed:
        action_plan["action_status"] = "executed"
        action_plan["execution_authorized"] = True
        action_plan["human_validation_required"] = False

        if risk_level in {"low", "medium", "high", "critical"}:
            action_plan["priority"] = risk_level

        return ActionOutput.model_validate(action_plan).model_dump()

    if alert_executed:
        action_plan["action_status"] = "executed"
        action_plan["execution_authorized"] = True
        action_plan["human_validation_required"] = False
        return ActionOutput.model_validate(action_plan).model_dump()

    action_plan["action_status"] = "rejected"
    action_plan["execution_authorized"] = False

    return ActionOutput.model_validate(action_plan).model_dump()


def build_action_context(state: State) -> dict[str, Any]:
    final_decision = state.get("final_decision") or {}

    return {
        "flow_id": state.get("flow_id"),
        "timestamp": state.get("timestamp"),
        "source": state.get("source"),
        "source_ip": extract_source_ip(state),
        "destination_ip": extract_destination_ip(state),
        "final_decision": final_decision,
        "risk_level": state.get(
            "risk_level",
            final_decision.get("risk_level"),
        ),
        "human_validation_required": state.get(
            "human_validation_required",
            final_decision.get("human_validation_required", False),
        ),
        "isolation_result": state.get("isolation_result"),
        "binary_result": state.get("binary_result"),
        "multiclass_result": state.get("multiclass_result"),
        "correlation_result": state.get("correlation_result"),
        "memory_context": state.get("memory_context"),
    }


def action_agent(state: State) -> State:
    audit_log = list(state.get("audit_log") or [])
    errors = list(state.get("errors") or [])
    previous_tool_calls = list(state.get("tool_calls") or [])
    previous_executed_actions = list(state.get("executed_actions") or [])

    final_decision = state.get("final_decision")

    if not isinstance(final_decision, dict):
        action_plan = build_fallback_action(
            "Aucune décision finale exploitable n'est disponible."
        )

        audit_log.append(
            {
                "timestamp": current_timestamp(),
                "agent": "action_agent",
                "event": "action_failed_missing_decision",
                "flow_id": state.get("flow_id"),
                "prompt_name": ACTION_PROMPT_NAME,
                "prompt_version": ACTION_PROMPT_VERSION,
            }
        )

        return {
            "action_plan": action_plan,
            "action_status": action_plan["action_status"],
            "recommended_actions": action_plan["actions"],
            "executed_actions": previous_executed_actions,
            "tool_calls": previous_tool_calls,
            "audit_log": audit_log,
            "errors": errors,
        }

    if is_normal_traffic(state):
        action_plan = build_no_action(
            "Le trafic est classé comme normal. Aucune action défensive nécessaire."
        )

        audit_log.append(
            {
                "timestamp": current_timestamp(),
                "agent": "action_agent",
                "event": "no_action_normal_traffic",
                "flow_id": state.get("flow_id"),
                "action_status": "no_action",
            }
        )

        return {
            "action_plan": action_plan,
            "action_status": "no_action",
            "recommended_actions": action_plan["actions"],
            "executed_actions": previous_executed_actions,
            "tool_calls": previous_tool_calls,
            "audit_log": audit_log,
            "errors": errors,
        }

    action_context = build_action_context(state)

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

        raw_action_plan = extract_structured_response(response)
        new_tool_calls, new_executed_actions = extract_tool_activity(response)

        all_tool_calls = previous_tool_calls + new_tool_calls
        all_executed_actions = previous_executed_actions + new_executed_actions

        action_plan = normalize_action_plan(
            raw_action_plan,
            new_executed_actions,
            state,
        )

        audit_log.append(
            {
                "timestamp": current_timestamp(),
                "agent": "action_agent",
                "event": "action_completed",
                "flow_id": state.get("flow_id"),
                "prompt_name": ACTION_PROMPT_NAME,
                "prompt_version": ACTION_PROMPT_VERSION,
                "action_status": action_plan["action_status"],
                "priority": action_plan["priority"],
                "recommended_action_count": len(action_plan["actions"]),
                "executed_action_count": len(new_executed_actions),
                "tool_call_count": len(new_tool_calls),
                "human_validation_required": action_plan[
                    "human_validation_required"
                ],
                "execution_authorized": action_plan[
                    "execution_authorized"
                ],
            }
        )

        return {
            "action_plan": action_plan,
            "action_status": action_plan["action_status"],
            "recommended_actions": action_plan["actions"],
            "executed_actions": all_executed_actions,
            "tool_calls": all_tool_calls,
            "audit_log": audit_log,
            "errors": errors,
        }

    except Exception as exc:
        error_message = f"{type(exc).__name__}: {str(exc)}"

        action_plan = build_fallback_action(
            "Erreur pendant l'exécution de l'action_agent."
        )

        errors.append(f"action_agent: {error_message}")

        audit_log.append(
            {
                "timestamp": current_timestamp(),
                "agent": "action_agent",
                "event": "action_failed",
                "flow_id": state.get("flow_id"),
                "error_type": type(exc).__name__,
                "error": str(exc),
                "fallback_status": action_plan["action_status"],
                "execution_authorized": False,
            }
        )

        return {
            "action_plan": action_plan,
            "action_status": action_plan["action_status"],
            "recommended_actions": action_plan["actions"],
            "executed_actions": previous_executed_actions,
            "tool_calls": previous_tool_calls,
            "audit_log": audit_log,
            "errors": errors,
        }