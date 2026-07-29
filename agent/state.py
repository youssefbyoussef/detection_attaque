from typing import Any, TypedDict


class State(TypedDict, total=False):
  
    flow_data: dict[str, Any] | None  
    flow_id: str
    timestamp: str
    source: str
    ground_truth_label: str | None
    mapping_report: dict[str, Any] | None
    isolation_result: dict[str, Any] | None
    state_schema_version: str
    prompt_versions: dict[str, str]
    binary_result: dict[str, Any] | None
    multiclass_result: dict[str, Any] | None
    correlation_result: dict[str, Any] | None
    memory_context: dict[str, Any] | list[Any] | None
    final_decision: dict[str, Any]
    risk_level: str
    human_validation_required: bool
    action_plan: dict[str, Any]
    action_status: str
    recommended_actions: list[dict[str, Any]]
    executed_actions: list[str]
    tool_calls: list[dict[str, Any]]
    blocked_ips: list[dict[str, Any]]
    human_validation: dict[str, Any] | None
    audit_record: dict[str, Any] | None
    audit_id: str | None
    audit_status: str
    audit_persisted: bool
    audit_file_path: str
    last_audit_hash: str | None
    audit_log: list[dict[str, Any]]
    errors: list[str]