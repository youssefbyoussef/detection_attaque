import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

from agent.adapters.live_flow_adapter import (
    MAPPING_FILE,
    adapt_live_flow,
    load_saved_mapping,
)
from agent.graph import build_graph
from agent.state import State

BASE_DIR = Path(__file__).resolve().parent.parent.parent
LIVE_FLOW_FILE = BASE_DIR / "live_flows" / "live_flows.csv"


def create_live_state(flow_data: dict[str, Any], mapping_report: dict[str, Any]) -> State:
    timestamp = datetime.now().isoformat()
    ground_truth_label = flow_data.pop("Label", None)

    return {
        "flow_id": str(uuid.uuid4()),
        "timestamp": timestamp,
        "source": "live_cicflowmeter",
        "flow_data": flow_data,
        "ground_truth_label": ground_truth_label,
        "mapping_report": mapping_report,
        "audit_log": [
            {
                "timestamp": timestamp,
                "agent": "traffic_monitor_agent",
                "event": "live_flow_adapted",
                "source": "live_cicflowmeter",
                "mapping_report": mapping_report,
            }
        ],
        "errors": []
    }


def monitor_live_flows(
    live_file: Path = LIVE_FLOW_FILE,
    poll_interval: float = 2.0,
    max_flows: int | None = None
):
    """
    Surveille le fichier live_flows/live_flows.csv en temps réel.
    Pour chaque nouveau flow :
    1. Applique adapt_live_flow(raw_flow) via mapping sans appeler le LLM.
    2. Invoque le graphe LangGraph app.invoke(state).
    """
    try:
        load_saved_mapping()
    except FileNotFoundError:
        print("=" * 60)
        print("[ERREUR CRITIQUE] Mapping introuvable !")
        print(f"Le fichier '{MAPPING_FILE}' n'existe pas.")
        print("Générez d'abord le mapping avec generate_column_mapping().")
        print("=" * 60)
        return

    if not live_file.exists():
        print(f"Attente de la création du fichier : {live_file}")
        live_file.parent.mkdir(parents=True, exist_ok=True)

    app = build_graph()
    print(f"Traffic Monitoring Agent démarré (Surveillance : {live_file})")
    print("-" * 60)

    last_seen_rows = 0
    processed_count = 0

    while True:
        try:
            if live_file.exists():
                df = pd.read_csv(live_file)
                total_rows = len(df)

                if total_rows > last_seen_rows:
                    new_rows = df.iloc[last_seen_rows:total_rows]

                    for idx, row in new_rows.iterrows():
                        raw_flow = row.to_dict()
                        flow_data, mapping_report = adapt_live_flow(raw_flow)
                        state = create_live_state(flow_data, mapping_report)

                        result = app.invoke(state)

                        final_decision = result.get("final_decision", {})
                        executed_actions = result.get("executed_actions", [])
                        now_str = datetime.now().strftime("%H:%M:%S")

                        print(f"[{now_str}] FLOW #{processed_count + 1} | ID: {result.get('flow_id')}")
                        print(f"  Décision: {final_decision.get('status')} | Risque: {result.get('risk_level')}")
                        print(f"  Colonnes Mappées: {mapping_report['mapped_columns_count']}/{mapping_report['total_raw_columns']}")
                        print(f"  Actions Exécutées: {executed_actions}")
                        if result.get("errors"):
                            print(f"  Erreurs: {result.get('errors')}")
                        print("-" * 60)

                        processed_count += 1
                        if max_flows and processed_count >= max_flows:
                            print(f"Limite ({max_flows}) atteinte. Arrêt.")
                            return

                    last_seen_rows = total_rows

            time.sleep(poll_interval)

        except KeyboardInterrupt:
            print("\nSurveillance interrompue par l'utilisateur.")
            break
        except Exception as exc:
            print(f"Erreur pendant la surveillance live: {exc}")
            time.sleep(poll_interval)


if __name__ == "__main__":
    monitor_live_flows()