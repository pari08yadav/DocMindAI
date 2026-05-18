import re
import json
import requests
import numpy as np
from typing import TypedDict, Literal
from langgraph.graph import StateGraph, END

# ── Dummy order database ──────────────────────────────────────────────────────
DUMMY_ORDERS = {
    "ORD001": {"status": "Shipped",    "item": "Laptop Pro 15",      "customer": "Alice Johnson",  "eta": "2025-05-10"},
    "ORD002": {"status": "Processing", "item": "Wireless Headphones", "customer": "Bob Smith",      "eta": "2025-05-12"},
    "ORD003": {"status": "Delivered",  "item": "USB-C Hub",           "customer": "Carol White",    "eta": "2025-05-03"},
    "ORD004": {"status": "Cancelled",  "item": "Mechanical Keyboard", "customer": "David Brown",    "eta": "N/A"},
    "ORD005": {"status": "Out for Delivery", "item": "Monitor 27\"",  "customer": "Eva Martinez",  "eta": "2025-05-07"},
}

def dummy_order_api(order_id: str) -> dict:
    """Simulates an external order status API call."""
    order_id = order_id.upper().strip()
    if order_id in DUMMY_ORDERS:
        return {"found": True, "order_id": order_id, **DUMMY_ORDERS[order_id]}
    return {"found": False, "order_id": order_id}


# ── Graph State ───────────────────────────────────────────────────────────────
class AgentState(TypedDict):
    question: str
    route: Literal["order_status", "rag"]
    order_id: str | None
    context: str
    answer: str


# ── Node: Router ─────────────────────────────────────────────────────────────
ORDER_PATTERN = re.compile(
    r'\b(order|status|track|shipment|delivery|shipped|processing|cancelled|parcel)\b',
    re.IGNORECASE
)
ORDER_ID_PATTERN = re.compile(r'\b(ORD\d{3,})\b', re.IGNORECASE)

def router_node(state: AgentState) -> AgentState:
    question = state["question"]
    order_id_match = ORDER_ID_PATTERN.search(question)
    if order_id_match or ORDER_PATTERN.search(question):
        return {
            **state,
            "route": "order_status",
            "order_id": order_id_match.group(1) if order_id_match else None,
        }
    return {**state, "route": "rag", "order_id": None}


# ── Node: Order Status ────────────────────────────────────────────────────────
def order_status_node(state: AgentState) -> AgentState:
    order_id = state.get("order_id")

    if not order_id:
        # Try to extract from question again or list all
        match = ORDER_ID_PATTERN.search(state["question"])
        order_id = match.group(1) if match else None

    if order_id:
        result = dummy_order_api(order_id)
        if result["found"]:
            context = (
                f"Order ID: {result['order_id']}\n"
                f"Customer: {result['customer']}\n"
                f"Item: {result['item']}\n"
                f"Status: {result['status']}\n"
                f"ETA: {result['eta']}"
            )
            answer = (
                f"Here's the status for order **{result['order_id']}**:\n\n"
                f"- 📦 Item: {result['item']}\n"
                f"- 👤 Customer: {result['customer']}\n"
                f"- 🚚 Status: {result['status']}\n"
                f"- 📅 ETA: {result['eta']}"
            )
        else:
            context = f"Order {order_id} not found."
            answer = f"Sorry, I couldn't find any order with ID **{order_id}**. Please check the order ID and try again."
    else:
        # No specific order ID — list available orders
        lines = []
        for oid, info in DUMMY_ORDERS.items():
            lines.append(f"- {oid}: {info['item']} → {info['status']}")
        context = "\n".join(lines)
        answer = (
            "I can look up order status for you. Here are the available orders:\n\n"
            + "\n".join(lines)
            + "\n\nPlease provide a specific order ID (e.g. ORD001) for details."
        )

    return {**state, "context": context, "answer": answer}


# ── Node: RAG ─────────────────────────────────────────────────────────────────
def rag_node(state: AgentState, embed_model, index_chunks, index_embeddings, ollama_url, chat_model) -> AgentState:
    question = state["question"]

    if index_embeddings is None or not index_chunks:
        return {**state, "context": "", "answer": "No documents indexed yet. Ask admin to upload files."}

    query_embedding = embed_model.encode([question])
    similarities = np.dot(index_embeddings, query_embedding.T).flatten()
    top_indices = np.argsort(similarities)[-3:][::-1]
    context = "\n".join([index_chunks[i] for i in top_indices])

    return {**state, "context": context}


# ── Routing condition ─────────────────────────────────────────────────────────
def route_condition(state: AgentState) -> Literal["order_status", "rag"]:
    return state["route"]


# ── Build Graph ───────────────────────────────────────────────────────────────
def build_graph(embed_model, index_chunks, index_embeddings, ollama_url, chat_model):

    def _rag_node(state):
        return rag_node(state, embed_model, index_chunks, index_embeddings, ollama_url, chat_model)

    graph = StateGraph(AgentState)
    graph.add_node("router", router_node)
    graph.add_node("order_status", order_status_node)
    graph.add_node("rag", _rag_node)

    graph.set_entry_point("router")
    graph.add_conditional_edges("router", route_condition, {
        "order_status": "order_status",
        "rag": "rag",
    })
    graph.add_edge("order_status", END)
    graph.add_edge("rag", END)

    return graph.compile()
