from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition
from .tools import TOOLS
from .checkpointer import get_checkpointer
from .state import AgentState
from .nodes import (classify_and_extract_node,agent_node,update_state_from_tools_node)
# ── Intent → node routing map ────────────────────────────────────────────────
#
#   This dict IS the routing logic.
#   Add a new tool → add one line here. Zero if/else needed anywhere.
#
INTENT_TO_TOOL_NODE = "tools"  # ToolNode handles all four tools automatically


def should_use_tools(state: AgentState) -> str:
    """
    Conditional edge after classify_and_extract.
    Skips the agent entirely for chitchat — goes straight to agent reply.
    For everything else, runs the agent (which may call tools).
    """
    intent = state.get("intent", "browse")
    if intent == "chitchat":
        return "agent"  # no tool needed, agent replies directly
    return "agent"  # agent decides which tool to call (via tool_calls)


def build_graph():
    """
    Graph topology
    ──────────────
    START
      │
      ▼
    classify_and_extract      ← sets intent + customer profile
      │
      ▼
    agent                     ← LLM, may emit tool_calls
      │
      ├─(has tool_calls)──► tools ──► update_state_from_tools ──► agent
      │
      └─(no tool_calls)───► END
    """
    graph = StateGraph(AgentState)

    # ── Nodes ────────────────────────────────────────────────────────────────
    graph.add_node("classify_and_extract", classify_and_extract_node)
    graph.add_node("agent", agent_node)
    graph.add_node("tools", ToolNode(TOOLS))
    graph.add_node("update_state_from_tools", update_state_from_tools_node)

    # ── Edges ────────────────────────────────────────────────────────────────
    graph.add_edge(START, "classify_and_extract")
    graph.add_edge("classify_and_extract", "agent")

    # tools_condition: built-in — returns "tools" if AIMessage has tool_calls, else END
    graph.add_conditional_edges(
        "agent",
        tools_condition,
        {"tools": "tools", END: END},
    )

    graph.add_edge("tools", "update_state_from_tools")
    graph.add_edge("update_state_from_tools", "agent")  # loop back

    return graph.compile(checkpointer=get_checkpointer())
