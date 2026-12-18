"""
Week 2: Support Ticket Triage Agent (TicketPilot)

Builds on Week 1 by turning a single tool call into a multi-round triage agent:
- Reads support tickets from tickets.json
- Uses a 5-tool workflow (classify, lookup order, lookup customer, refund check, escalate)
- Enforces a safety cap (max_rounds=5) so a confused agent cannot loop forever
- Logs every tool call, arguments, and result to the console
"""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Callable

from dotenv import load_dotenv
from google import genai
from google.genai import types

from main import (
    ORDERS_DB,
    generate_with_retry,
    lookup_customer,
    lookup_order_status,
)

# ---------------------------------------------------------------------------
# 1. Week 2 Tools (Classifier, Refund Eligibility, Human Escalation)
# ---------------------------------------------------------------------------

CATEGORY_KEYWORDS: dict[str, list[str]] = {
    "bug": [
        "bug",
        "crash",
        "error",
        "freeze",
        "freezes",
        "disconnect",
        "disconnecting",
        "firmware",
        "glitch",
    ],
    "billing": [
        "charge",
        "charged",
        "billing",
        "invoice",
        "payment",
        "refund",
        "credit card",
        "unauthorized",
    ],
    "shipping": [
        "shipping",
        "shipped",
        "delivery",
        "carrier",
        "transit",
        "package",
        "lost",
        "arrive",
        "arriving",
        "where is my",
    ],
}


def classify_ticket_category(text: str) -> dict[str, Any]:
    """Classify a support ticket into billing, shipping, bug, or other using keyword rules."""
    lowered = text.lower()
    scores: dict[str, list[str]] = {}

    for category, keywords in CATEGORY_KEYWORDS.items():
        matched = [kw for kw in keywords if kw in lowered]
        if matched:
            scores[category] = matched

    if not scores:
        return {"category": "other", "matched_keywords": []}

    best_category = max(scores, key=lambda cat: len(scores[cat]))
    return {
        "category": best_category,
        "matched_keywords": scores[best_category],
    }


def check_refund_eligibility(order_id: str) -> dict[str, Any]:
    """Check whether an order is eligible for a refund based on its current status."""
    normalized_id = order_id.strip().upper()
    order = ORDERS_DB.get(normalized_id)
    if order is None:
        return {
            "order_id": order_id,
            "eligible": False,
            "status": "not found",
            "reason": f"No order found with ID '{order_id}'.",
        }

    status = order["status"]
    if status == "Delivered":
        return {
            "order_id": normalized_id,
            "eligible": True,
            "status": status,
            "reason": "Order was delivered within the 30-day return window.",
        }
    if status in ("Processing", "Shipped", "In Transit", "Out for Delivery"):
        return {
            "order_id": normalized_id,
            "eligible": True,
            "status": status,
            "reason": (
                f"Order is currently '{status}' and can be cancelled/refunded upon request."
            ),
        }
    if status == "Cancelled":
        return {
            "order_id": normalized_id,
            "eligible": False,
            "status": status,
            "reason": (
                "Order is already cancelled; no additional refund is needed unless a duplicate charge occurred."
            ),
        }

    return {
        "order_id": normalized_id,
        "eligible": False,
        "status": status,
        "reason": f"Manual review required for order status '{status}'.",
    }


def escalate_to_human(reason: str) -> dict[str, Any]:
    """Escalate a complex, ambiguous, or high-risk ticket to a human support agent."""
    return {
        "escalated": True,
        "queue": "Tier-2 Human Support",
        "reason": reason,
    }


TRIAGE_TOOL_REGISTRY: dict[str, Callable[..., dict[str, Any]]] = {
    "classify_ticket_category": classify_ticket_category,
    "lookup_order_status": lookup_order_status,
    "lookup_customer": lookup_customer,
    "check_refund_eligibility": check_refund_eligibility,
    "escalate_to_human": escalate_to_human,
}


# ---------------------------------------------------------------------------
# 2. Tool JSON Schemas & Agent System Prompt
# ---------------------------------------------------------------------------

TRIAGE_TOOLS = types.Tool(
    function_declarations=[
        types.FunctionDeclaration(
            name="classify_ticket_category",
            description=(
                "Classify a support ticket into 'billing', 'shipping', 'bug', or 'other' "
                "based on the ticket subject and body text."
            ),
            parameters_json_schema={
                "type": "object",
                "properties": {
                    "text": {
                        "type": "string",
                        "description": "The combined ticket subject and body text.",
                    }
                },
                "required": ["text"],
            },
        ),
        types.FunctionDeclaration(
            name="lookup_order_status",
            description=(
                "Look up the current shipping status, item, carrier, and "
                "estimated delivery date of an order by its order ID."
            ),
            parameters_json_schema={
                "type": "object",
                "properties": {
                    "order_id": {
                        "type": "string",
                        "description": "The unique order identifier, e.g. 'A123'.",
                    }
                },
                "required": ["order_id"],
            },
        ),
        types.FunctionDeclaration(
            name="lookup_customer",
            description=(
                "Look up a customer's profile and their list of order IDs "
                "using their email address."
            ),
            parameters_json_schema={
                "type": "object",
                "properties": {
                    "email": {
                        "type": "string",
                        "description": "The customer's email address.",
                    }
                },
                "required": ["email"],
            },
        ),
        types.FunctionDeclaration(
            name="check_refund_eligibility",
            description=(
                "Check whether an order is eligible for a refund based on its order ID "
                "and current status."
            ),
            parameters_json_schema={
                "type": "object",
                "properties": {
                    "order_id": {
                        "type": "string",
                        "description": "The unique order identifier, e.g. 'B456'.",
                    }
                },
                "required": ["order_id"],
            },
        ),
        types.FunctionDeclaration(
            name="escalate_to_human",
            description=(
                "Escalate a ticket to a human support agent when the request is ambiguous, "
                "involves legal threats or unauthorized charges, or cannot be resolved with tools."
            ),
            parameters_json_schema={
                "type": "object",
                "properties": {
                    "reason": {
                        "type": "string",
                        "description": "Short explanation of why human escalation is needed.",
                    }
                },
                "required": ["reason"],
            },
        ),
    ]
)

TRIAGE_SYSTEM_PROMPT = """You are TicketPilot, an AI support ticket triage agent.

Your job is to read each incoming support ticket, gather all needed context using your tools, and then produce a clear category and short draft reply.

Follow these rules strictly:
1. Always call `classify_ticket_category` first using the ticket's subject and body.
2. Gather context before replying:
   - If an `order_id` is provided or mentioned AND the ticket is about an order, shipping, or refund, call `lookup_order_status`.
   - If the customer asks about their orders or a billing charge without an `order_id`, call `lookup_customer` with their email, then call `lookup_order_status` for their orders.
   - Do NOT call `lookup_customer` or `lookup_order_status` for pure software bug reports (e.g., app crashes or freezes) or general inquiries that do not mention an order or billing issue.
   - Always check BOTH `lookup_order_status` and `check_refund_eligibility` before replying about a refund.
3. Escalate when uncertain or high-risk:
   - Call `escalate_to_human` if the ticket involves unauthorized charges, legal threats, or conflicting/ambiguous information you cannot verify.
4. Never guess order statuses or refund eligibility. If a tool returns 'not found', state that honestly in your reply.
5. Once you have finished calling tools, respond in this exact format:
Category: <billing|shipping|bug|other>
Escalated: <Yes|No>
Draft Reply: <short, polite, tool-grounded reply to the customer>
"""


# ---------------------------------------------------------------------------
# 3. Multi-Round Tool-Calling Loop with Safety Cap
# ---------------------------------------------------------------------------


def format_ticket_prompt(ticket: dict[str, Any]) -> str:
    """Format a ticket dictionary into a structured prompt for the triage agent."""
    return (
        f"Ticket ID: {ticket['ticket_id']}\n"
        f"Customer Email: {ticket['customer_email']}\n"
        f"Order ID: {ticket.get('order_id') or 'Not provided'}\n"
        f"Subject: {ticket['subject']}\n"
        f"Body: {ticket['body']}"
    )


def parse_agent_output(raw_text: str) -> dict[str, str]:
    """Extract Category, Escalated, and Draft Reply from the agent's final text."""
    category = "unknown"
    escalated = "No"
    reply_lines: list[str] = []
    in_reply = False

    for line in raw_text.splitlines():
        stripped = line.strip()
        if stripped.lower().startswith("category:"):
            category = stripped.split(":", 1)[1].strip().lower()
            in_reply = False
        elif stripped.lower().startswith("escalated:"):
            escalated = stripped.split(":", 1)[1].strip()
            in_reply = False
        elif stripped.lower().startswith("draft reply:"):
            first_part = stripped.split(":", 1)[1].strip()
            if first_part:
                reply_lines.append(first_part)
            in_reply = True
        elif in_reply:
            reply_lines.append(line)

    draft_reply = "\n".join(reply_lines).strip() if reply_lines else raw_text.strip()
    return {
        "category": category,
        "escalated": escalated,
        "draft_reply": draft_reply,
    }


def triage_ticket(
    client: genai.Client,
    ticket: dict[str, Any],
    max_rounds: int = 5,
) -> dict[str, Any]:
    """Run the multi-round tool-calling loop for a single ticket with a safety cap."""
    ticket_id = ticket["ticket_id"]
    print("\n" + "=" * 72)
    print(f"TICKET {ticket_id}: {ticket['subject']}")
    print("=" * 72)

    contents: list[types.Content] = [
        types.Content(
            role="user",
            parts=[types.Part.from_text(text=format_ticket_prompt(ticket))],
        )
    ]

    config = types.GenerateContentConfig(
        tools=[TRIAGE_TOOLS],
        temperature=0.0,
        system_instruction=TRIAGE_SYSTEM_PROMPT,
    )

    tools_called: list[str] = []
    escalated_by_tool = False

    for round_num in range(1, max_rounds + 1):
        response = generate_with_retry(client, contents, config)

        if response.candidates and response.candidates[0].content:
            contents.append(response.candidates[0].content)

        # No tool calls -> final natural-language answer
        if not response.function_calls:
            final_text = response.text or ""
            parsed = parse_agent_output(final_text)
            if escalated_by_tool:
                parsed["escalated"] = "Yes"

            print(f"\n[Final Output | Round {round_num}]")
            print(f"Category:    {parsed['category']}")
            print(f"Tools Used:  {tools_called}")
            print(f"Escalated:   {parsed['escalated']}")
            print(f"Draft Reply: {parsed['draft_reply']}")

            return {
                "ticket_id": ticket_id,
                "category": parsed["category"],
                "tools_called": tools_called,
                "escalated": parsed["escalated"] == "Yes",
                "draft_reply": parsed["draft_reply"],
                "hit_safety_cap": False,
            }

        # Execute every requested tool call in this round
        tool_response_parts: list[types.Part] = []
        for fn_call in response.function_calls:
            fn_name = fn_call.name
            fn_args = dict(fn_call.args or {})
            tools_called.append(fn_name)
            if fn_name == "escalate_to_human":
                escalated_by_tool = True

            print(f"[Round {round_num} Tool Call] {fn_name}({json.dumps(fn_args)})")
            tool_fn = TRIAGE_TOOL_REGISTRY.get(fn_name)
            if tool_fn is None:
                result: dict[str, Any] = {"error": f"Unknown tool '{fn_name}'"}
            else:
                result = tool_fn(**fn_args)

            print(f"[Round {round_num} Tool Result] {json.dumps(result)}")
            tool_response_parts.append(
                types.Part.from_function_response(
                    name=fn_name,
                    response=result,
                )
            )

        contents.append(types.Content(role="user", parts=tool_response_parts))

    # Safety cap reached
    warning_msg = (
        f"[WARNING] Safety cap reached for ticket {ticket_id} "
        f"(max_rounds={max_rounds}). Stopping tool-calling loop."
    )
    print(f"\n{warning_msg}", file=sys.stderr)
    return {
        "ticket_id": ticket_id,
        "category": "escalated",
        "tools_called": tools_called,
        "escalated": True,
        "draft_reply": (
            "Your request requires manual review by our support team. "
            "We have escalated your ticket and will follow up shortly."
        ),
        "hit_safety_cap": True,
    }


def test_safety_cap(client: genai.Client) -> None:
    """Verify the safety cap stops a deliberately confusing multi-step ticket."""
    confusing_ticket = {
        "ticket_id": "T-CAP-TEST",
        "customer_email": "alice@example.com",
        "order_id": "A123",
        "subject": "Confusing multi-part refund, bug, and order lookup",
        "body": (
            "Check my customer profile for alice@example.com, check order A123, "
            "check order D101, check refund eligibility for both, classify this bug "
            "and billing issue, and escalate if anything is unclear."
        ),
    }
    print("\n--- Testing Safety Cap (max_rounds=1) ---")
    result = triage_ticket(client, confusing_ticket, max_rounds=1)
    assert result["hit_safety_cap"] is True, "Expected safety cap to trigger!"
    print("[PASS] Safety cap triggered cleanly and prevented infinite looping.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Week 2 Support Ticket Triage Agent")
    parser.add_argument(
        "--tickets",
        default="tickets.json",
        help="Path to the JSON file of support tickets (default: tickets.json)",
    )
    parser.add_argument(
        "--ticket",
        default=None,
        help="Optional single ticket ID to process (e.g. T-109)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional limit on number of tickets to process",
    )
    parser.add_argument(
        "--max-rounds",
        type=int,
        default=5,
        help="Maximum tool-calling rounds per ticket (default: 5)",
    )
    parser.add_argument(
        "--test-cap",
        action="store_true",
        help="Run the safety cap verification test",
    )
    args = parser.parse_args()

    load_dotenv()
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key or api_key == "your_gemini_api_key_here":
        print("Error: GEMINI_API_KEY is not set in .env.", file=sys.stderr)
        sys.exit(1)

    client = genai.Client(api_key=api_key)

    if args.test_cap:
        test_safety_cap(client)
        return

    tickets_path = Path(args.tickets)
    tickets: list[dict[str, Any]] = json.loads(tickets_path.read_text(encoding="utf-8"))
    if args.ticket is not None:
        tickets = [t for t in tickets if t["ticket_id"] == args.ticket]
    if args.limit is not None:
        tickets = tickets[: args.limit]

    results = [triage_ticket(client, t, max_rounds=args.max_rounds) for t in tickets]

    # Print final summary
    multi_tool_count = sum(1 for r in results if len(set(r["tools_called"])) >= 2)
    escalated_count = sum(1 for r in results if r["escalated"])
    cap_hits = sum(1 for r in results if r["hit_safety_cap"])

    print("\n" + "=" * 72)
    print("TRIAGE SUMMARY")
    print("=" * 72)
    print(f"Total tickets processed:      {len(results)}")
    print(f"Tickets using 2+ tools:       {multi_tool_count}")
    print(f"Escalated to human (stretch): {escalated_count}")
    print(f"Safety cap hits:              {cap_hits}")


if __name__ == "__main__":
    main()
