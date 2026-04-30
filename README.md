# sales_agent

AI-powered sales agent for an eCommerce platform that automates customer engagement, product recommendations, consultation scheduling, and payment processing via Stripe.

---

## 🏗️ System Architecture & Logic

The agent is built on a modular state-machine architecture. Below are the logic flows that govern how the agent processes user intent and manages data.

### Agent Flow
<img src="technerd_agent_graph.svg" alt="Technerd Agent Graph" width="600" style="max-width: 100%; height: auto;">

### State Flow
<img src="sales_agent_state_flow.svg" alt="Technerd State Graph" width="600" style="max-width: 100%; height: auto;">

---

## 📂 Project Organization

The codebase is split into five logical modules to ensure clean separation of concerns:

1. **`state.py` (The Memory)** Defines a single `TypedDict`. Every field includes a `# "value1|value2"` comment for allowed values. **Rule:** All cross-node communication happens here, never via raw messages.

2. **`tools.py` (The Actions)** Contains four `@tool` functions (Stripe, scheduling, etc.). Includes full docstrings for the LLM and a central `TOOLS` list as the single source of truth.

3. **`nodes.py` (The Brains)** * **`classify_and_extract_node`**: Uses structured JSON to extract intent immediately.
   * **`agent_node`**: Main LLM logic processing message history.
   * **`update_state_from_tools_node`**: Extracts data from `ToolMessages` and promotes it to the global state.

4. **`checkpointer.py` (The Persistence)** Handles the swap between Phase 1 (Local `MemorySaver`) and Phase 2 (Production `PostgresSaver`).

5. **`graph.py` (The Topology)** The orchestration layer. Uses `tools_condition` to manage the loop between the agent and its tools.

---

## 🚀 Phase 2: Postgres Migration

Scaling to production requires changing only **three lines** in `checkpointer.py`:

```python
from langgraph.checkpoint.postgres import PostgresSaver

def get_checkpointer():
    cp = PostgresSaver.from_conn_string("postgresql://user:pass@host/db")
    cp.setup()   # Initializes tables
    return cp
```

### Session Persistence
In `main.py`, assign a unique `thread_id` to each user:
```python
config = {"configurable": {"thread_id": customer_uuid}}
```
**Impact:** Because the state is snapshotted after every node, customers can resume their journey (including saved recommendations and carts) even after closing the browser.