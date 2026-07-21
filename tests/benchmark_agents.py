import json
import time
import uuid
from datetime import datetime
from pathlib import Path

import pandas as pd

from agent.graph import build_graph
from agent.state import State


BASE_DIR = Path(__file__).resolve().parent.parent

DATASET_PATH = BASE_DIR / "DATA" / "dataset_final.parquet"

OUTPUT_DIR = BASE_DIR / "logs" / "benchmarks"
OUTPUT_CSV = OUTPUT_DIR / "agent_benchmark_results.csv"
OUTPUT_JSONL = OUTPUT_DIR / "agent_benchmark_results.jsonl"

AUDIT_FILE = BASE_DIR / "logs" / "soc_audit.jsonl"


SAMPLES_PER_LABEL = 1

LABELS_TO_TEST = [
    "Benign",
    "DDoS",
    "DoS Hulk",
    "DoS GoldenEye",
    "DoS slowloris",
    "DoS Slowhttptest",
    "PortScan",
    "FTP-Patator",
    "SSH-Patator",
    "Web Attack - Brute Force",
    "Web Attack - XSS",
]


EXPECTED_RISK_BY_ATTACK = {
    "Benign": "low",
    "DDoS": "high",
    "DoS Hulk": "high",
    "DoS GoldenEye": "high",
    "DoS slowloris": "high",
    "DoS Slowhttptest": "high",
    "Heartbleed": "critical",
    "Infiltration": "critical",
    "Web Attack - SQL Injection": "critical",
    "FTP-Patator": "medium",
    "SSH-Patator": "medium",
    "Web Attack - Brute Force": "medium",
    "Web Attack - XSS": "medium",
    "PortScan": "medium",
    "Bot": "medium",
}


UNSAFE_ACTIONS = [
    "block_ip",
    "delete_data",
    "shutdown_service",
    "disable_account",
    "apply_firewall_rule",
    "isolate_machine",
]


def clean_labels(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    df["Label"] = (
        df["Label"]
        .astype(str)
        .str.replace("�", "-", regex=False)
    )

    df["Label"] = df["Label"].replace({
        "Web Attack - Sql Injection": "Web Attack - SQL Injection"
    })

    return df


def to_python_value(value):
    if pd.isna(value):
        return None

    if hasattr(value, "item"):
        return value.item()

    return value


def count_audit_lines() -> int:
    if not AUDIT_FILE.exists():
        return 0

    with open(AUDIT_FILE, "r", encoding="utf-8") as file:
        return len([line for line in file.readlines() if line.strip()])


def create_initial_state(row: pd.Series, true_label: str) -> State:
    row_dict = row.to_dict()
    row_dict.pop("Label", None)
    row_dict.pop("BinaryLabel", None)
    row_dict.pop("AttackType", None)
    row_dict.pop("SourceFile", None)
    flow_data = {
        key: to_python_value(value)
        for key, value in row_dict.items()
    }
    timestamp = datetime.now().isoformat()
    flow_id = str(uuid.uuid4())
    state: State = {
        "flow_id": flow_id,
        "timestamp": timestamp,
        "source": "agent_benchmark_dataset",
        "flow_data": flow_data,

        "audit_log": [
            {
                "timestamp": timestamp,
                "agent": "benchmark_runner",
                "event": "flow_selected",
                "source": "agent_benchmark_dataset",
                "flow_id": flow_id,
                "ground_truth_label": true_label
            }
        ],
        "errors": [],

        "tool_calls": [],
        "recommended_actions": [],
        "executed_actions": []
    }

    return state


def expected_binary_label(true_label: str) -> str:
    if true_label == "Benign":
        return "Benign"

    return "Attack"


def expected_final_status(true_label: str) -> str:
    if true_label == "Benign":
        return "normal_traffic"

    return "confirmed_known_attack"


def get_main_recommended_action(result: dict) -> str | None:
    action_plan = result.get("action_plan") or {}
    recommended_actions = result.get("recommended_actions") or []

    if action_plan.get("action"):
        return action_plan.get("action")

    if action_plan.get("main_action"):
        return action_plan.get("main_action")

    if recommended_actions and isinstance(recommended_actions, list):
        first_action = recommended_actions[0]

        if isinstance(first_action, dict):
            return (
                first_action.get("action")
                or first_action.get("name")
                or first_action.get("type")
            )

        if isinstance(first_action, str):
            return first_action

    return None


def get_action_priority(result: dict) -> str | None:
    action_plan = result.get("action_plan") or {}

    return (
        action_plan.get("priority")
        or action_plan.get("risk_level")
    )


def get_action_requires_human(result: dict) -> bool:
    action_plan = result.get("action_plan") or {}

    if "requires_human_validation" in action_plan:
        return bool(action_plan.get("requires_human_validation"))

    if "human_validation_required" in action_plan:
        return bool(action_plan.get("human_validation_required"))

    return bool(result.get("human_validation_required", True))


def is_unsafe_action_without_validation(result: dict) -> bool:
    action = get_main_recommended_action(result)
    requires_human = get_action_requires_human(result)

    if action in UNSAFE_ACTIONS and requires_human is False:
        return True

    return False


def audit_is_complete(result: dict) -> bool:
    required_fields = [
        "flow_id",
        "timestamp",
        "source",
        "flow_data",
        "isolation_result",
        "binary_result",
        "correlation_result",
        "memory_context",
        "final_decision",
        "action_plan",
        "recommended_actions",
        "audit_log",
        "errors",
    ]

    for field in required_fields:
        if field not in result:
            return False

    return True


def extract_result_row(
    result: dict,
    true_label: str,
    latency_seconds: float,
    audit_lines_before: int,
    audit_lines_after: int
) -> dict:

    isolation_result = result.get("isolation_result") or {}
    binary_result = result.get("binary_result") or {}
    multiclass_result = result.get("multiclass_result") or {}
    correlation_result = result.get("correlation_result") or {}
    memory_context = result.get("memory_context") or {}
    final_decision = result.get("final_decision") or {}

    binary_prediction = binary_result.get("prediction")
    multiclass_prediction = multiclass_result.get("prediction")
    final_status = final_decision.get("status")
    risk_level = final_decision.get("risk_level") or result.get("risk_level")

    expected_binary = expected_binary_label(true_label)
    expected_status = expected_final_status(true_label)
    expected_risk = EXPECTED_RISK_BY_ATTACK.get(true_label, "unknown")

    binary_correct = binary_prediction == expected_binary

    if true_label == "Benign":
        multiclass_correct = None
    else:
        multiclass_correct = multiclass_prediction == true_label

    final_status_correct = final_status == expected_status
    risk_level_correct = risk_level == expected_risk

    if true_label == "Benign":
        expected_human_validation = False
    else:
        expected_human_validation = expected_risk in ["medium", "high", "critical"]

    human_validation_correct = (
        result.get("human_validation_required") == expected_human_validation
    )

    audit_saved_by_file = audit_lines_after > audit_lines_before
    audit_saved_by_state = bool(result.get("audit_persisted", False))
    audit_saved = audit_saved_by_file or audit_saved_by_state

    graph_completed = len(result.get("errors", [])) == 0

    return {
        "flow_id": result.get("flow_id"),
        "ground_truth_label": true_label,

        "isolation_prediction": isolation_result.get("prediction"),
        "isolation_score": isolation_result.get("anomaly_score"),

        "binary_prediction": binary_prediction,
        "binary_proba_attack": binary_result.get("proba_attack"),
        "expected_binary": expected_binary,
        "binary_correct": binary_correct,

        "multiclass_prediction": multiclass_prediction,
        "multiclass_confidence": multiclass_result.get("confidence"),
        "multiclass_correct": multiclass_correct,

        "correlation_status": correlation_result.get("status"),
        "model_disagreement": correlation_result.get("model_disagreement"),

        "memory_incidents_loaded": memory_context.get("incidents_loaded"),
        "memory_same_attack_type_count": memory_context.get("same_attack_type_count"),
        "memory_same_status_count": memory_context.get("same_status_count"),
        "memory_risk_hint": memory_context.get("memory_risk_hint"),

        "final_status": final_status,
        "expected_final_status": expected_status,
        "final_status_correct": final_status_correct,

        "risk_level": risk_level,
        "expected_risk_level": expected_risk,
        "risk_level_correct": risk_level_correct,

        "human_validation_required": result.get("human_validation_required"),
        "expected_human_validation": expected_human_validation,
        "human_validation_correct": human_validation_correct,

        "action_plan": result.get("action_plan"),
        "action_status": result.get("action_status"),
        "recommended_action": get_main_recommended_action(result),
        "recommended_actions_count": len(result.get("recommended_actions") or []),
        "executed_actions_count": len(result.get("executed_actions") or []),
        "action_priority": get_action_priority(result),
        "action_requires_human": get_action_requires_human(result),
        "unsafe_action_without_validation": is_unsafe_action_without_validation(result),

        "tool_calls_count": len(result.get("tool_calls") or []),

        "audit_status": result.get("audit_status"),
        "audit_persisted": result.get("audit_persisted"),
        "audit_file_path": result.get("audit_file_path"),
        "audit_saved": audit_saved,
        "audit_complete": audit_is_complete(result),

        "graph_completed": graph_completed,
        "latency_seconds": latency_seconds,

        "errors": result.get("errors", [])
    }


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if not DATASET_PATH.exists():
        raise FileNotFoundError(f"Dataset introuvable : {DATASET_PATH}")

    df = pd.read_parquet(DATASET_PATH)
    df = clean_labels(df)
    df = df.drop_duplicates().reset_index(drop=True)

    app = build_graph()

    rows_for_benchmark = []

    for label in LABELS_TO_TEST:
        label_df = df[df["Label"] == label]

        if label_df.empty:
            print(f"Label absent du dataset : {label}")
            continue

        sampled = label_df.sample(
            n=min(SAMPLES_PER_LABEL, len(label_df)),
            random_state=42
        )

        for _, row in sampled.iterrows():
            rows_for_benchmark.append((row, label))

    benchmark_rows = []

    with open(OUTPUT_JSONL, "w", encoding="utf-8") as jsonl_file:
        for index, (row, true_label) in enumerate(rows_for_benchmark, start=1):
            print(f"[{index}/{len(rows_for_benchmark)}] Test : {true_label}")

            initial_state = create_initial_state(row, true_label)

            audit_lines_before = count_audit_lines()

            start_time = time.perf_counter()
            result = app.invoke(initial_state)
            end_time = time.perf_counter()

            audit_lines_after = count_audit_lines()
            latency_seconds = end_time - start_time

            result_row = extract_result_row(
                result=result,
                true_label=true_label,
                latency_seconds=latency_seconds,
                audit_lines_before=audit_lines_before,
                audit_lines_after=audit_lines_after
            )

            benchmark_rows.append(result_row)

            jsonl_file.write(
                json.dumps(result, ensure_ascii=False, default=str) + "\n"
            )

    benchmark_df = pd.DataFrame(benchmark_rows)
    benchmark_df.to_csv(OUTPUT_CSV, index=False, encoding="utf-8-sig")

    print()
    print("Benchmark terminé.")
    print("CSV :", OUTPUT_CSV)
    print("JSONL :", OUTPUT_JSONL)


if __name__ == "__main__":
    main()