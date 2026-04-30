from __future__ import annotations

from typing import Annotated, Optional
from typing_extensions import TypedDict
from langgraph.graph.message import add_messages


class AgentState(TypedDict):
    """
    Single source of truth shared across every node and tool.

    Design rules
    ─────────────
    • messages         — reduced by add_messages (append-only, never overwrite)
    • customer_*       — accumulated profile, set by classify_and_extract node
    • intent           — drives conditional edges (no if/else in node code)
    • conversation_stage — coarse pipeline position, persisted to Postgres
    • recommended_products / payment_link / calendly_link
                       — write-once tool outputs, reused across turns
    """

    # ── Core conversation ────────────────────────────────────────────────────
    messages: Annotated[list, add_messages]

    # ── Customer profile (built up incrementally) ────────────────────────────
    customer_name: Optional[str]  # "Priya Shah"
    customer_budget: Optional[str]  # "under ₹70,000"
    customer_needs: Optional[list[str]]  # ["video editing", "16GB RAM"]

    # ── Routing / pipeline control ───────────────────────────────────────────
    intent: Optional[str]
    # Allowed values:
    #   "browse"    → get_store_info
    #   "recommend" → get_product_recommendation
    #   "consult"   → generate_calendly_invitation_link
    #   "buy"       → generate_stripe_payment_link
    #   "chitchat"  → agent replies directly, no tool call

    conversation_stage: Optional[str]
    # "discovery" | "recommendation" | "checkout" | "scheduled" | "done"

    # ── Tool outputs (write-once, reused on follow-ups) ──────────────────────
    recommended_products: Optional[list[dict]]
    payment_link: Optional[str]
    calendly_link: Optional[str]