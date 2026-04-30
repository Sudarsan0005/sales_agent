from langchain_core.tools import tool


@tool
def get_store_info(query: str) -> str:
    """
    RAG search over TechNerds business info, services, and product catalogue.
    Source: docs/Docs.txt  (vector store in production)

    Args:
        query: customer's natural-language question about the store
    """
    # TODO: replace with vector store retrieval
    # e.g.  docs = retriever.invoke(query)
    #        return "\n\n".join(d.page_content for d in docs)
    return (
        "TechNerds is a Surat-based computer equipment store. "
        "We stock laptops, desktops, peripherals, and accessories. "
        "Free delivery on orders above ₹5,000. EMI available."
    )


@tool
def get_product_recommendation(
        needs: list[str],
        budget: str,
        category: str = "laptop",
) -> list[dict]:
    """
    Expert sub-agent that finds the best-matching products from inventory.

    Args:
        needs:    customer requirements, e.g. ["gaming", "RTX 4060"]
        budget:   budget string, e.g. "under ₹80,000"
        category: product category — "laptop" | "desktop" | "peripheral"
    """
    # TODO: query product DB / call recommendation sub-agent
    return [
        {
            "sku": "LT-001",
            "name": "ASUS ROG Strix G16",
            "price": 74999,
            "specs": "RTX 4060, i7-13650HX, 16GB DDR5, 512GB NVMe",
            "match_score": 0.94,
        },
        {
            "sku": "LT-002",
            "name": "Lenovo Legion 5 Pro",
            "price": 68999,
            "specs": "RTX 4060, Ryzen 7 7745HX, 16GB DDR5, 1TB NVMe",
            "match_score": 0.89,
        },
    ]


@tool
def generate_calendly_invitation_link(
        customer_name: str,
        topic: str = "Tech consultation",
) -> str:
    """
    Generate a personalised Calendly booking link for a tech-expert consultation.

    Args:
        customer_name: used to pre-fill the booking form
        topic:         consultation subject shown to the expert
    """
    # TODO: call Calendly API to create a one-off scheduling link
    # e.g. response = calendly_client.create_single_use_link(
    #          event_type_uri=EVENT_TYPE_URI,
    #          invitee_email=email,
    #      )
    #      return response["resource"]["booking_url"]
    return f"https://calendly.com/technerd-expert/consultation?name={customer_name.replace(' ', '+')}"


@tool
def generate_stripe_payment_link(
        sku: str,
        product_name: str,
        price_inr: int,
        customer_email: str = "",
) -> str:
    """
    Create a Stripe payment link for a specific product.

    Args:
        sku:            product identifier
        product_name:   display name on the Stripe checkout page
        price_inr:      price in Indian Rupees (paise conversion handled internally)
        customer_email: pre-fill checkout email if known
    """
    # TODO: call Stripe API
    # e.g. session = stripe.checkout.Session.create(
    #          line_items=[{"price_data": {...}, "quantity": 1}],
    #          mode="payment",
    #          customer_email=customer_email,
    #          success_url="https://technerd.in/success",
    #      )
    #      return session.url
    return f"https://buy.stripe.com/test_{sku}_{price_inr}"


# Bundle all tools for ToolNode
TOOLS = [
    get_store_info,
    get_product_recommendation,
    generate_calendly_invitation_link,
    generate_stripe_payment_link,
]
