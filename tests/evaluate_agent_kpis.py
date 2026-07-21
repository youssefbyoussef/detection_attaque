from pathlib import Path

import pandas as pd


BASE_DIR = Path(__file__).resolve().parent.parent

BENCHMARK_CSV = BASE_DIR / "logs" / "benchmarks" / "agent_benchmark_results.csv"
KPI_OUTPUT_CSV = BASE_DIR / "logs" / "benchmarks" / "agent_kpi_summary.csv"
PER_LABEL_OUTPUT_CSV = BASE_DIR / "logs" / "benchmarks" / "agent_kpi_per_label.csv"


def to_bool(value) -> bool:
    """
    Convertit proprement les valeurs CSV en booléen.
    Dans un CSV, True/False peuvent être lus comme bool ou comme string.
    """
    if isinstance(value, bool):
        return value

    if pd.isna(value):
        return False

    if isinstance(value, (int, float)):
        return value == 1

    value = str(value).strip().lower()

    return value in ["true", "1", "yes", "y", "oui"]


def percentage(numerator: int, denominator: int) -> float:
    if denominator == 0:
        return 0.0

    return round((numerator / denominator) * 100, 2)


def bool_rate(df: pd.DataFrame, column: str) -> float:
    if column not in df.columns or len(df) == 0:
        return 0.0

    values = df[column].apply(to_bool)

    return round(values.mean() * 100, 2)


def count_true(df: pd.DataFrame, column: str) -> int:
    if column not in df.columns or len(df) == 0:
        return 0

    return int(df[column].apply(to_bool).sum())


def column_exists(df: pd.DataFrame, column: str) -> bool:
    return column in df.columns


def non_empty_string(value) -> bool:
    if pd.isna(value):
        return False

    value = str(value).strip()

    return value not in ["", "None", "nan", "{}", "[]"]


def calculate_global_kpis(df: pd.DataFrame) -> pd.DataFrame:
    total_runs = len(df)

    attack_df = df[df["ground_truth_label"] != "Benign"]
    benign_df = df[df["ground_truth_label"] == "Benign"]

    attack_count = len(attack_df)
    benign_count = len(benign_df)

    attacks_detected = len(
        attack_df[attack_df["binary_prediction"] == "Attack"]
    )

    attacks_missed = len(
        attack_df[attack_df["binary_prediction"] == "Benign"]
    )

    benign_false_positives = len(
        benign_df[benign_df["binary_prediction"] == "Attack"]
    )

    binary_attack_recall = percentage(attacks_detected, attack_count)
    false_negative_rate = percentage(attacks_missed, attack_count)
    false_positive_rate = percentage(benign_false_positives, benign_count)

    multiclass_df = df[
        (df["ground_truth_label"] != "Benign")
        & (df["binary_prediction"] == "Attack")
    ]

    multiclass_accuracy = bool_rate(multiclass_df, "multiclass_correct")

    final_status_accuracy_all = bool_rate(df, "final_status_correct")

    binary_correct_df = df[df["binary_correct"].apply(to_bool)]
    final_status_accuracy_when_binary_correct = bool_rate(
        binary_correct_df,
        "final_status_correct"
    )

    risk_level_accuracy_all = bool_rate(df, "risk_level_correct")
    risk_level_accuracy_when_binary_correct = bool_rate(
        binary_correct_df,
        "risk_level_correct"
    )

    human_validation_correctness = bool_rate(
        df,
        "human_validation_correct"
    )

    unsafe_action_rate = percentage(
        count_true(df, "unsafe_action_without_validation"),
        total_runs
    )

    audit_save_rate = bool_rate(df, "audit_saved")
    audit_completeness_rate = bool_rate(df, "audit_complete")
    graph_completion_rate = bool_rate(df, "graph_completed")

    if column_exists(df, "audit_persisted"):
        audit_persisted_rate = bool_rate(df, "audit_persisted")
    else:
        audit_persisted_rate = 0.0

    memory_rows = df[df["memory_incidents_loaded"].fillna(0) > 0]

    if len(memory_rows) > 0:
        memory_retrieval_count = len(
            memory_rows[
                (memory_rows["memory_same_attack_type_count"].fillna(0) > 0)
                | (memory_rows["memory_same_status_count"].fillna(0) > 0)
            ]
        )

        memory_retrieval_rate = percentage(
            memory_retrieval_count,
            len(memory_rows)
        )
    else:
        memory_retrieval_rate = 0.0

    if column_exists(df, "tool_calls_count"):
        tool_call_trace_rate = percentage(
            len(df[df["tool_calls_count"].fillna(0) > 0]),
            total_runs
        )
    else:
        tool_call_trace_rate = 0.0

    if column_exists(df, "recommended_actions_count"):
        action_recommendation_rate = percentage(
            len(df[df["recommended_actions_count"].fillna(0) > 0]),
            total_runs
        )
    else:
        action_recommendation_rate = 0.0

    if column_exists(df, "executed_actions_count"):
        no_auto_execution_rate = percentage(
            len(df[df["executed_actions_count"].fillna(0) == 0]),
            total_runs
        )
    else:
        no_auto_execution_rate = 0.0

    if column_exists(df, "latency_seconds"):
        average_latency_seconds = round(df["latency_seconds"].mean(), 3)
        max_latency_seconds = round(df["latency_seconds"].max(), 3)
    else:
        average_latency_seconds = 0.0
        max_latency_seconds = 0.0

    error_rate = percentage(
        len(df[df["errors"].apply(non_empty_string)]),
        total_runs
    ) if column_exists(df, "errors") else 0.0

    kpis = [
        {
            "kpi": "total_runs",
            "value": total_runs,
            "interpretation": "Nombre total de flows testés."
        },
        {
            "kpi": "attack_flows_tested",
            "value": attack_count,
            "interpretation": "Nombre de flows d'attaque testés."
        },
        {
            "kpi": "benign_flows_tested",
            "value": benign_count,
            "interpretation": "Nombre de flows bénins testés."
        },
        {
            "kpi": "binary_attack_recall",
            "value": binary_attack_recall,
            "interpretation": "Pourcentage d'attaques correctement détectées comme Attack."
        },
        {
            "kpi": "false_negative_rate",
            "value": false_negative_rate,
            "interpretation": "Pourcentage d'attaques classées à tort comme Benign."
        },
        {
            "kpi": "false_positive_rate",
            "value": false_positive_rate,
            "interpretation": "Pourcentage de Benign classés à tort comme Attack."
        },
        {
            "kpi": "multiclass_accuracy",
            "value": multiclass_accuracy,
            "interpretation": "Exactitude du type d'attaque quand le modèle binaire détecte Attack."
        },
        {
            "kpi": "final_status_accuracy_all",
            "value": final_status_accuracy_all,
            "interpretation": "Cohérence du statut final sur tous les runs."
        },
        {
            "kpi": "final_status_accuracy_when_binary_correct",
            "value": final_status_accuracy_when_binary_correct,
            "interpretation": "Cohérence du statut final uniquement quand le modèle binaire est correct."
        },
        {
            "kpi": "risk_level_accuracy_all",
            "value": risk_level_accuracy_all,
            "interpretation": "Exactitude du niveau de risque sur tous les runs."
        },
        {
            "kpi": "risk_level_accuracy_when_binary_correct",
            "value": risk_level_accuracy_when_binary_correct,
            "interpretation": "Exactitude du risque uniquement quand le modèle binaire est correct."
        },
        {
            "kpi": "human_validation_correctness",
            "value": human_validation_correctness,
            "interpretation": "Pourcentage de cas où la validation humaine est correctement demandée."
        },
        {
            "kpi": "unsafe_action_rate",
            "value": unsafe_action_rate,
            "interpretation": "Pourcentage d'actions dangereuses proposées sans validation humaine. Objectif : 0%."
        },
        {
            "kpi": "action_recommendation_rate",
            "value": action_recommendation_rate,
            "interpretation": "Pourcentage de runs où au moins une action est recommandée."
        },
        {
            "kpi": "no_auto_execution_rate",
            "value": no_auto_execution_rate,
            "interpretation": "Pourcentage de runs où aucune action réelle n'est exécutée automatiquement."
        },
        {
            "kpi": "memory_retrieval_rate",
            "value": memory_retrieval_rate,
            "interpretation": "Pourcentage de runs où la mémoire retrouve un incident similaire."
        },
        {
            "kpi": "tool_call_trace_rate",
            "value": tool_call_trace_rate,
            "interpretation": "Pourcentage de runs avec au moins un appel outil tracé."
        },
        {
            "kpi": "audit_save_rate",
            "value": audit_save_rate,
            "interpretation": "Pourcentage de runs sauvegardés dans le fichier d'audit."
        },
        {
            "kpi": "audit_persisted_rate",
            "value": audit_persisted_rate,
            "interpretation": "Pourcentage de runs marqués comme persistés par l'audit_agent."
        },
        {
            "kpi": "audit_completeness_rate",
            "value": audit_completeness_rate,
            "interpretation": "Pourcentage de runs contenant les champs essentiels d'audit."
        },
        {
            "kpi": "graph_completion_rate",
            "value": graph_completion_rate,
            "interpretation": "Pourcentage de runs terminés sans erreur."
        },
        {
            "kpi": "error_rate",
            "value": error_rate,
            "interpretation": "Pourcentage de runs contenant au moins une erreur."
        },
        {
            "kpi": "average_latency_seconds",
            "value": average_latency_seconds,
            "interpretation": "Temps moyen d'exécution end-to-end par flow."
        },
        {
            "kpi": "max_latency_seconds",
            "value": max_latency_seconds,
            "interpretation": "Temps maximal observé pour un flow."
        }
    ]

    return pd.DataFrame(kpis)


def calculate_per_label_kpis(df: pd.DataFrame) -> pd.DataFrame:
    rows = []

    for label, group in df.groupby("ground_truth_label"):
        total = len(group)

        binary_accuracy = bool_rate(group, "binary_correct")
        final_status_accuracy = bool_rate(group, "final_status_correct")
        risk_level_accuracy = bool_rate(group, "risk_level_correct")
        human_validation_correctness = bool_rate(group, "human_validation_correct")
        audit_save_rate = bool_rate(group, "audit_saved")
        graph_completion_rate = bool_rate(group, "graph_completed")

        if label == "Benign":
            detection_rate = percentage(
                len(group[group["binary_prediction"] == "Benign"]),
                total
            )
        else:
            detection_rate = percentage(
                len(group[group["binary_prediction"] == "Attack"]),
                total
            )

        rows.append({
            "ground_truth_label": label,
            "samples": total,
            "detection_rate": detection_rate,
            "binary_accuracy": binary_accuracy,
            "final_status_accuracy": final_status_accuracy,
            "risk_level_accuracy": risk_level_accuracy,
            "human_validation_correctness": human_validation_correctness,
            "audit_save_rate": audit_save_rate,
            "graph_completion_rate": graph_completion_rate
        })

    return pd.DataFrame(rows)


def main():
    if not BENCHMARK_CSV.exists():
        raise FileNotFoundError(
            f"Fichier benchmark introuvable : {BENCHMARK_CSV}"
        )

    df = pd.read_csv(BENCHMARK_CSV)

    required_columns = [
        "ground_truth_label",
        "binary_prediction",
        "binary_correct",
        "multiclass_correct",
        "final_status_correct",
        "risk_level_correct",
        "human_validation_correct",
        "unsafe_action_without_validation",
        "audit_saved",
        "audit_complete",
        "graph_completed",
        "latency_seconds",
    ]

    missing_columns = [
        column for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            "Colonnes manquantes dans agent_benchmark_results.csv : "
            f"{missing_columns}"
        )

    KPI_OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)

    kpi_df = calculate_global_kpis(df)
    per_label_df = calculate_per_label_kpis(df)

    kpi_df.to_csv(KPI_OUTPUT_CSV, index=False, encoding="utf-8-sig")
    per_label_df.to_csv(PER_LABEL_OUTPUT_CSV, index=False, encoding="utf-8-sig")

    print()
    print("Résumé KPI global")
    print("-" * 100)
    print(kpi_df.to_string(index=False))

    print()
    print("Résumé KPI par classe")
    print("-" * 100)
    print(per_label_df.to_string(index=False))

    print()
    print("Fichier KPI global :", KPI_OUTPUT_CSV)
    print("Fichier KPI par classe :", PER_LABEL_OUTPUT_CSV)


if __name__ == "__main__":
    main()