"""
Postgres persistent memory (Phase 2).

In Phase 1 we use the in-memory checkpointer.
In Phase 2 swap the import in graph.py — zero graph code changes needed.

Phase 2 wiring:
    pip install langgraph-checkpoint-postgres psycopg[binary]

    from langgraph.checkpoint.postgres import PostgresSaver

    DB_URI = "postgresql://user:pass@localhost:5432/technerd_agent"
    checkpointer = PostgresSaver.from_conn_string(DB_URI)
    checkpointer.setup()   # creates tables on first run

    # Each customer session gets its own thread_id:
    config = {"configurable": {"thread_id": customer_id}}
    graph.invoke({"messages": [...]}, config=config)

    # Replaying a session (full history):
    history = list(graph.get_state_history(config))

What Postgres stores per thread
────────────────────────────────
  • Full AgentState snapshot after every node
  • Message history (no re-fetching needed)
  • customer_name, intent, recommended_products, payment_link, etc.
  → Customer can pick up exactly where they left off across browser sessions.
"""

from langgraph.checkpoint.memory import MemorySaver


def get_checkpointer():
    """
    Phase 1: in-memory (no persistence).
    Phase 2: swap body to return PostgresSaver (see docstring above).
    """
    return MemorySaver()

# from langgraph.checkpoint.postgres import PostgresSaver
#
# def get_checkpointer():
#     cp = PostgresSaver.from_conn_string("postgresql://user:pass@host/db")
#     cp.setup()   # creates tables once
#     return cp