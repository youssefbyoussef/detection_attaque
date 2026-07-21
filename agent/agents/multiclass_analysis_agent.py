from datetime import datetime
from agent.state import State
from agent.Tools.ml_tools import multiclass_random_forest_tool
from agent.Tools.tool_utils import parse_tool_output

def multiclass_analysis_agent(state: State) -> State:
    audit_log = state.get("audit_log", [])
    errors = state.get("errors", [])
    flow_data = state.get("flow_data")

    if flow_data is None:
        errors.append("flow_data absent pour multiclass_analysis_agent.")

        return {
            "audit_log": audit_log,
            "errors": errors
        }

    try:
        tool_output = multiclass_random_forest_tool.invoke({
            "flow_data": flow_data
        })

        multiclass_result = parse_tool_output(tool_output)

        audit_log.append({
            "timestamp": datetime.now().isoformat(),
            "agent": "multiclass_analysis_agent",
            "event": "tool_call_completed",
            "tool": "multiclass_random_forest_tool",
            "result": multiclass_result
        })

        return {
            "multiclass_result": multiclass_result,
            "audit_log": audit_log,
            "errors": errors
        }

    except Exception as e:
        errors.append(f"Erreur dans multiclass_analysis_agent : {str(e)}")

        audit_log.append({
            "timestamp": datetime.now().isoformat(),
            "agent": "multiclass_analysis_agent",
            "event": "tool_call_failed",
            "tool": "multiclass_random_forest_tool",
            "error": str(e)
        })

        return {
            "audit_log": audit_log,
            "errors": errors
        }