from langchain_core.messages import HumanMessage as _HumanMessage
from agents import build_graph

def run_agent(customer_id: str, user_input: str, app) -> str:
    """
    Invoke the graph for one customer turn.
    thread_id = customer_id → Postgres will persist per customer.
    """
    config = {"configurable": {"thread_id": customer_id}}
    result = app.invoke(
        {"messages": [_HumanMessage(content=user_input)]},
        config=config,
    )
    last = result["messages"][-1]
    return last.content if isinstance(last.content, str) else str(last.content)


def inspect_state(customer_id: str, app) -> None:
    """Print current AgentState snapshot for a customer session."""
    config = {"configurable": {"thread_id": customer_id}}
    snapshot = app.get_state(config)
    state = snapshot.values

    print("\n── AgentState snapshot ──────────────────────────")
    print(f"  customer_name  : {state.get('customer_name')}")
    print(f"  customer_budget: {state.get('customer_budget')}")
    print(f"  customer_needs : {state.get('customer_needs')}")
    print(f"  intent         : {state.get('intent')}")
    print(f"  stage          : {state.get('conversation_stage')}")
    print(f"  products found : {len(state.get('recommended_products') or [])}")
    print(f"  payment_link   : {state.get('payment_link')}")
    print(f"  calendly_link  : {state.get('calendly_link')}")
    print(f"  message count  : {len(state.get('messages', []))}")
    print("─────────────────────────────────────────────────\n")


if __name__ == "__main__":
    print("TechNerds AI Sales Agent")
    print("Type 'state' to inspect session, 'quit' to exit.\n")

    app = build_graph()
    customer_id = "customer_001"  # In production: UUID per logged-in user

    while True:
        user_input = input("You: ").strip()
        if not user_input:
            continue
        if user_input.lower() == "quit":
            break
        if user_input.lower() == "state":
            inspect_state(customer_id, app)
            continue

        reply = run_agent(customer_id, user_input, app)
        print(f"\nAgent: {reply}\n")
