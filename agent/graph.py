from langgraph.graph import StateGraph, START, END

from .state import AgentState
from .nodes import make_nodes


def _route_intent(state: AgentState) -> str:
    return state["intent"]


def build_graph(groq_key: str, tavily_key: str):
    nodes = make_nodes(groq_key, tavily_key)

    g = StateGraph(AgentState)

    # Register nodes
    g.add_node("planner",      nodes["planner"])
    g.add_node("explainer",    nodes["explainer"])
    g.add_node("analyst",      nodes["analyst"])
    g.add_node("creator",      nodes["creator"])
    g.add_node("web_searcher", nodes["web_searcher"])
    g.add_node("formatter",    nodes["formatter"])

    # Entry point
    g.add_edge(START, "planner")

    # Planner routes to one of 4 specialists based on classified intent
    g.add_conditional_edges(
        "planner",
        _route_intent,
        {
            "explain": "explainer",
            "analyze": "analyst",
            "create":  "creator",
            "search":  "web_searcher",
        },
    )

    # All specialists flow into the formatter, then done
    for specialist in ("explainer", "analyst", "creator", "web_searcher"):
        g.add_edge(specialist, "formatter")

    g.add_edge("formatter", END)

    return g.compile()
