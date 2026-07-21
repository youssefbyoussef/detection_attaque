from agent.state import State


def human_validation_gate(state: State) -> str:
    errors = state.get("errors", [])

    if errors:
        return "error"

    final_decision = state.get("final_decision", {})
    recommended_action = state.get("recommended_action", {})

    decision_requires_human = final_decision.get(
        "human_validation_required",
        state.get("human_validation_required", False)
    )

    action_requires_human = recommended_action.get(
        "requires_human_validation",
        False
    )

    if decision_requires_human or action_requires_human:
        return "human_required"

    return "continue"