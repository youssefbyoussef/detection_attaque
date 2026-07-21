from agent.state import State
def binary_gate(state: State) -> str:
    errors = state.get("errors", [])

    if errors:
        return "error"

    binary_result = state.get("binary_result")

    if not binary_result:
        return "error"

    prediction = binary_result.get("prediction")

    if prediction == "Attack":
        return "attack"

    if prediction == "Benign":
        return "benign"

    return "error"