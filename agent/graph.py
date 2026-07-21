from langgraph.graph import StateGraph, START, END
from agent.state import State
from agent.agents.anomaly_analysis_agent import anomaly_analysis_agent
from agent.agents.binary_analysis_agent import binary_analysis_agent
from agent.agents.multiclass_analysis_agent import multiclass_analysis_agent
from agent.agents.correlation_agent import correlation_agent
from agent.agents.memory_agent import memory_agent
from agent.agents.decision_agent import decision_agent
from agent.agents.action_agent import action_agent
from agent.agents.audit_agent import audit_agent
from agent.gates.binary_gate import binary_gate
from agent.gates.human_validation_gate import human_validation_gate


def build_graph():
    graph = StateGraph(State)

    graph.add_node("anomaly_analysis_agent", anomaly_analysis_agent)
    graph.add_node("binary_analysis_agent", binary_analysis_agent)
    graph.add_node("multiclass_analysis_agent", multiclass_analysis_agent)
    graph.add_node("correlation_agent", correlation_agent)
    graph.add_node("memory_agent", memory_agent)
    graph.add_node("decision_agent", decision_agent)
    graph.add_node("action_agent", action_agent)
    graph.add_node("audit_agent", audit_agent)

    graph.add_edge(START, "anomaly_analysis_agent")
    graph.add_edge("anomaly_analysis_agent", "binary_analysis_agent")

    graph.add_conditional_edges(
        "binary_analysis_agent",
        binary_gate,
        {
            "attack": "multiclass_analysis_agent",
            "benign": "correlation_agent",
            "error": "audit_agent"
        }
    )

    graph.add_edge("multiclass_analysis_agent", "correlation_agent")

    graph.add_edge("correlation_agent", "memory_agent")
    graph.add_edge("memory_agent", "decision_agent")
    graph.add_edge("decision_agent", "action_agent")

    graph.add_conditional_edges(
        "action_agent",
        human_validation_gate,
        {
            "continue": "audit_agent",
            "human_required": "audit_agent",
            "error": "audit_agent"
        }
    )

    graph.add_edge("audit_agent", END)

    return graph.compile()