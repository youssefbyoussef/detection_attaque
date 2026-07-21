from datetime import datetime
from agent.state import State

def correlation_agent(state: State) -> State:
    audit_log = state.get("audit_log", [])
    errors = state.get("errors", [])

    if errors:
        audit_log.append({
            "timestamp": datetime.now().isoformat(),
            "agent": "correlation_agent",
            "event": "skipped_due_to_previous_errors",
            "errors": errors
        })

        return {
            "audit_log": audit_log,
            "errors": errors
        }

    isolation_result = state.get("isolation_result", {})
    binary_result = state.get("binary_result", {})
    multiclass_result = state.get("multiclass_result")

    isolation_prediction = isolation_result.get("prediction")
    binary_prediction = binary_result.get("prediction")
    binary_probability = binary_result.get("proba_attack", 0)

    model_disagreement = False
    attack_type = None
    attack_confidence = None

    if multiclass_result:
        attack_type = multiclass_result.get("prediction")
        attack_confidence = multiclass_result.get("confidence")

    if isolation_prediction == "Normal" and binary_prediction == "Benign":
        status = "normal"

        explanation = (
            "Isolation Forest considère le flow comme normal, "
            "et le modèle binaire le classe comme Benign."
        )

    elif isolation_prediction == "Pas_Normal" and binary_prediction == "Benign":
        status = "unknown_anomaly"
        model_disagreement = True

        explanation = (
            "Isolation Forest détecte une anomalie, "
            "mais le modèle binaire ne reconnaît pas d'attaque connue."
        )

    elif binary_prediction == "Attack" and multiclass_result:
        status = "known_attack"

        if isolation_prediction == "Normal":
            model_disagreement = True

            explanation = (
                "Le modèle binaire détecte une attaque connue, "
                "mais Isolation Forest ne détecte pas d'anomalie forte."
            )
        else:
            explanation = (
                "Le modèle binaire détecte une attaque, "
                "et le modèle multiclasses identifie un type d'attaque."
            )

    elif binary_prediction == "Attack" and not multiclass_result:
        status = "attack_unclassified"
        model_disagreement = True

        explanation = (
            "Le modèle binaire détecte une attaque, "
            "mais aucun résultat multiclasses n'est disponible."
        )

    else:
        status = "incomplete_analysis"
        model_disagreement = True

        explanation = (
            "Les résultats des modèles sont incomplets ou incohérents."
        )

    correlation_result = {
        "status": status,
        "explanation": explanation,
        "model_disagreement": model_disagreement,
        "isolation_prediction": isolation_prediction,
        "binary_prediction": binary_prediction,
        "binary_probability": float(binary_probability),
        "attack_type": attack_type,
        "attack_confidence": attack_confidence
    }

    audit_log.append({
        "timestamp": datetime.now().isoformat(),
        "agent": "correlation_agent",
        "event": "correlation_completed",
        "status": status,
        "model_disagreement": model_disagreement,
        "attack_type": attack_type
    })

    return {
        "correlation_result": correlation_result,
        "audit_log": audit_log,
        "errors": errors
    }