import time
import uuid
from datetime import datetime
from pathlib import Path

import pandas as pd

from agent.graph import build_graph
from agent.state import State


BASE_DIR = Path(__file__).resolve().parent.parent.parent
DEFAULT_DATASET_PATH = BASE_DIR / "DATA" / "dataset_final.parquet"


def to_python_value(value):
    if pd.isna(value):
        return None

    if hasattr(value, "item"):
        return value.item()

    return value


def load_flow_source(dataset_path: Path) -> pd.DataFrame:
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset introuvable : {dataset_path}")

    if dataset_path.suffix == ".parquet":
        return pd.read_parquet(dataset_path)

    if dataset_path.suffix == ".csv":
        return pd.read_csv(dataset_path)

    raise ValueError("Format non supporté. Utilise .parquet ou .csv")


def create_initial_state(row: pd.Series, source: str) ->State:
    row_dict = row.to_dict()


    ground_truth_label = row_dict.pop("Label", None)

    row_dict.pop("BinaryLabel", None)
    row_dict.pop("AttackType", None)
    row_dict.pop("SourceFile", None)

    flow_data = {
        key: to_python_value(value)
        for key, value in row_dict.items()
    }

    timestamp = datetime.now().isoformat()

    state: State = {
        "flow_id": str(uuid.uuid4()),
        "timestamp": timestamp,
        "source": source,
        "flow_data": flow_data,
        "ground_truth_label": ground_truth_label,
        "audit_log": [
            {
                "timestamp": timestamp,
                "agent": "traffic_monitor_agent",
                "event": "flow_received",
                "source": source
            }
        ],
        "errors": []
    }

    return state
def monitor_dataset_flows(
    dataset_path: Path = DEFAULT_DATASET_PATH,
    max_flows: int = 5,
    delay_seconds: float = 1.0,
    attack_only: bool = False
):
    app = build_graph()

    df = load_flow_source(dataset_path)

    if "Label" in df.columns:
        df["Label"] = (
            df["Label"]
            .astype(str)
            .str.replace("�", "-", regex=False)
        )

    df = df.drop_duplicates().reset_index(drop=True)

    if attack_only and "Label" in df.columns:
        df = df[df["Label"] != "Benign"].reset_index(drop=True)

    print("Traffic Monitoring Agent démarré")
    print("Source :", dataset_path)
    print("Nombre de flows à analyser :", max_flows)
    print("Attack only :", attack_only)
    print("-" * 60)

    for index, row in df.head(max_flows).iterrows():
        state = create_initial_state(
            row=row,
            source="dataset_realtime_simulation"
        )

        result = app.invoke(state)

        final_decision = result.get("final_decision", {})
        binary_result = result.get("binary_result", {})
        multiclass_result = result.get("multiclass_result")

        print("Flow ID :", result.get("flow_id"))
        print("Vrai label :", result.get("ground_truth_label"))
        print("Binary :", binary_result.get("prediction"))

        if multiclass_result:
            print("Type prédit :", multiclass_result.get("prediction"))
            print("Confiance :", round(multiclass_result.get("confidence", 0), 4))

        print("Décision finale :", final_decision.get("status"))
        print("Risque :", result.get("risk_level"))

        if result.get("errors"):
            print("Erreurs :", result.get("errors"))

        print("-" * 60)

        time.sleep(delay_seconds)


if __name__ == "__main__":
    monitor_dataset_flows(
        max_flows=5,
        delay_seconds=1.0,
        attack_only=True
    )