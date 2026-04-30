import os
import json
from langchain_nvidia_ai_endpoints import ChatNVIDIA
from langchain_core.messages import AIMessage, SystemMessage, HumanMessage
from .tools import TOOLS
from .state import AgentState
# ── LLM setup ───────────────────────────────────────────────────────────────

_llm =  ChatNVIDIA(
  model="openai/gpt-oss-120b",
  api_key="nvapi--FQ_r3tu8d-qLzYHaddVPYuGtjK-",
  temperature=1,
  top_p=1,
  max_tokens=4096,
)

_llm_with_tools = _llm.bind_tools(TOOLS)

# ── System prompt ────────────────────────────────────────────────────────────
SYSTEM_PROMPT = """You are the TechNerds AI sales assistant for a computer equipment 
e-commerce store based in Surat, India.

Your goals:
1. Greet customers warmly and understand their needs.
2. Recommend the best products for their requirements and budget.
3. Answer store/product questions using get_store_info.
4. Offer expert consultations via Calendly for complex queries.
5. Facilitate purchases by generating a Stripe payment link when the customer is ready.

Always be friendly, concise, and professional. Respond in the customer's language.
"""


def agent_node(state: AgentState) -> AgentState:
    """
    Core LLM node.
    Reads the full message history + injects system prompt.
    Produces either a plain reply or a tool_call message.
    State written: messages
    """
    system = SystemMessage(content=SYSTEM_PROMPT)
    response = _llm_with_tools.invoke([system] + state["messages"])
    return {"messages": [response]}


def classify_and_extract_node(state: AgentState) -> AgentState:
    """
    Lightweight classifier that runs BEFORE the agent on every human turn.

    Reads the latest human message and produces:
      • intent                  → which tool path to route to
      • customer_name/budget/needs → extracted profile fields
      • conversation_stage      → coarse pipeline position

    Uses a structured JSON prompt so no if/else is needed downstream —
    the conditional edge just reads state["intent"].

    State written: intent, customer_name, customer_budget,
                   customer_needs, conversation_stage
    """
    last_msg = state["messages"][-1].content if state["messages"] else ""

    classifier_prompt = f"""
Analyse this customer message and return ONLY valid JSON (no markdown):
{{
  "intent": "browse|recommend|consult|buy|chitchat",
  "customer_name": "string or null",
  "customer_budget": "string or null",
  "customer_needs": ["list", "of", "needs"] or [],
  "conversation_stage": "discovery|recommendation|checkout|scheduled|done"
}}

Customer message: "{last_msg}"
Existing stage: "{state.get('conversation_stage', 'discovery')}"
"""
    raw = _llm.invoke([HumanMessage(content=classifier_prompt)])

    try:
        parsed = json.loads(raw.content)
    except json.JSONDecodeError:
        # Graceful degradation — keep existing state, default to browse
        parsed = {"intent": "browse"}

    # Merge: only overwrite fields that the classifier actually found
    updates: dict = {"intent": parsed.get("intent", "browse")}

    if parsed.get("customer_name"):
        updates["customer_name"] = parsed["customer_name"]
    if parsed.get("customer_budget"):
        updates["customer_budget"] = parsed["customer_budget"]
    if parsed.get("customer_needs"):
        updates["customer_needs"] = parsed["customer_needs"]
    if parsed.get("conversation_stage"):
        updates["conversation_stage"] = parsed["conversation_stage"]

    return updates


def update_state_from_tools_node(state: AgentState) -> AgentState:
    """
    Post-tool node: inspects the latest ToolMessage and promotes
    structured results into typed state fields.

    This keeps tool output accessible to future nodes without
    re-parsing messages every turn.

    State written: recommended_products | payment_link | calendly_link
    """
    from langchain_core.messages import ToolMessage

    updates: dict = {}

    # Walk recent messages to find the latest ToolMessage
    for msg in reversed(state["messages"]):
        if not isinstance(msg, ToolMessage):
            continue

        # Tool name is stored in msg.name
        try:
            content = json.loads(msg.content) if isinstance(msg.content, str) else msg.content
        except (json.JSONDecodeError, TypeError):
            content = msg.content

        if msg.name == "get_product_recommendation":
            updates["recommended_products"] = content
            updates["conversation_stage"] = "recommendation"

        elif msg.name == "generate_stripe_payment_link":
            updates["payment_link"] = content
            updates["conversation_stage"] = "checkout"

        elif msg.name == "generate_calendly_invitation_link":
            updates["calendly_link"] = content
            updates["conversation_stage"] = "scheduled"

        break  # only process the most recent tool result

    return updates



