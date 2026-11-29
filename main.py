"""
Your First Tool-Calling LLM Call (Google Gemini API)

Demonstrates end-to-end tool/function calling:
1. Define Python functions and their JSON schemas.
2. Send a user prompt to Gemini with the tool schemas attached.
3. Inspect the raw response to see the model's tool-call request.
4. Execute the matching Python function and send the result back.
5. Print the model's final grounded natural-language answer.
"""

import json
import os
import sys
import time
from typing import Any, Callable

from dotenv import load_dotenv
from google import genai
from google.genai import errors, types

# ---------------------------------------------------------------------------
# 1. Mock Databases & Python Tool Functions
# ---------------------------------------------------------------------------

ORDERS_DB: dict[str, dict[str, str]] = {
    "A123": {
        "order_id": "A123",
        "item": "Wireless Mechanical Keyboard",
        "status": "In Transit",
        "carrier": "FedEx",
        "estimated_delivery": "2026-12-02",
    },
    "B456": {
        "order_id": "B456",
        "item": "USB-C Docking Station",
        "status": "Delivered",
        "carrier": "UPS",
        "estimated_delivery": "2026-11-27",
    },
    "C789": {
        "order_id": "C789",
        "item": "27-inch 4K Monitor",
        "status": "Processing",
        "carrier": "Pending Assignment",
        "estimated_delivery": "2026-12-05",
    },
    "D101": {
        "order_id": "D101",
        "item": "Noise-Canceling Headphones",
        "status": "Out for Delivery",
        "carrier": "DHL",
        "estimated_delivery": "2026-11-29",
    },
    "E202": {
        "order_id": "E202",
        "item": "Ergonomic Mouse",
        "status": "Cancelled",
        "carrier": "N/A",
        "estimated_delivery": "N/A",
    },
    "F303": {
        "order_id": "F303",
        "item": "Laptop Stand",
        "status": "Shipped",
        "carrier": "USPS",
        "estimated_delivery": "2026-12-03",
    },
}

CUSTOMERS_DB: dict[str, dict[str, Any]] = {
    "alice@example.com": {
        "name": "Alice Johnson",
        "email": "alice@example.com",
        "tier": "Pro",
        "order_ids": ["A123", "D101"],
    },
    "bob@example.com": {
        "name": "Bob Smith",
        "email": "bob@example.com",
        "tier": "Standard",
        "order_ids": ["B456"],
    },
    "carol@example.com": {
        "name": "Carol Lee",
        "email": "carol@example.com",
        "tier": "Pro",
        "order_ids": ["C789", "F303"],
    },
}


def lookup_order_status(order_id: str) -> dict[str, Any]:
    """Look up the current shipping status of an order by its ID."""
    normalized_id = order_id.strip().upper()
    order = ORDERS_DB.get(normalized_id)
    if order is None:
        return {
            "order_id": order_id,
            "status": "not found",
            "message": f"No order found with ID '{order_id}'.",
        }
    return order


def lookup_customer(email: str) -> dict[str, Any]:
    """Look up a customer profile and their associated order IDs by email."""
    normalized_email = email.strip().lower()
    customer = CUSTOMERS_DB.get(normalized_email)
    if customer is None:
        return {
            "email": email,
            "status": "not found",
            "message": f"No customer found with email '{email}'.",
        }
    return customer


TOOL_REGISTRY: dict[str, Callable[..., dict[str, Any]]] = {
    "lookup_order_status": lookup_order_status,
    "lookup_customer": lookup_customer,
}


# ---------------------------------------------------------------------------
# 2. Tool JSON Schemas for Gemini
# ---------------------------------------------------------------------------

TOOLS = types.Tool(
    function_declarations=[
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
                        "description": "The customer's email address, e.g. 'alice@example.com'.",
                    }
                },
                "required": ["email"],
            },
        ),
    ]
)


# ---------------------------------------------------------------------------
# 3. Tool-Calling Loop
# ---------------------------------------------------------------------------

MODEL_NAME = "gemini-3.1-flash-lite"
FALLBACK_MODELS = [
    "gemini-3.1-flash-lite",
    "gemini-3.5-flash",
    "gemini-3.6-flash",
]


def generate_with_retry(
    client: genai.Client,
    contents: list[types.Content],
    config: types.GenerateContentConfig,
) -> types.GenerateContentResponse:
    """Call generate_content with fallback models and free-tier 429/503 retries."""
    last_error: Exception | None = None
    for model_name in FALLBACK_MODELS:
        for attempt in range(1, 3):
            try:
                return client.models.generate_content(
                    model=model_name,
                    contents=contents,
                    config=config,
                )
            except (errors.ClientError, errors.ServerError) as exc:
                last_error = exc
                if getattr(exc, "code", None) in (429, 503):
                    print(
                        f"\n[{model_name} returned {exc.code}] Trying next option..."
                    )
                    if exc.code == 429 and attempt == 1:
                        time.sleep(5)
                        continue
                    break
                raise
    assert last_error is not None
    raise last_error


def run_tool_calling_agent(
    client: genai.Client,
    user_prompt: str,
    max_turns: int = 5,
) -> str:
    """Send a prompt to Gemini and handle any requested tool calls."""
    print("\n" + "=" * 70)
    print(f"USER PROMPT: {user_prompt}")
    print("=" * 70)

    contents: list[types.Content] = [
        types.Content(
            role="user",
            parts=[types.Part.from_text(text=user_prompt)],
        )
    ]

    config = types.GenerateContentConfig(
        tools=[TOOLS],
        temperature=0.0,
        system_instruction=(
            "You are a helpful order support assistant. Always use the provided "
            "tools to look up customer and order details. Never guess order "
            "statuses; if a tool reports 'not found', state that clearly."
        ),
    )

    for turn in range(1, max_turns + 1):
        response = generate_with_retry(client, contents, config)

        print(f"\n--- Raw API Response (Turn {turn}) ---")
        print(response.model_dump_json(indent=2, exclude_none=True))

        # Append the model's response turn to conversation history
        if response.candidates and response.candidates[0].content:
            contents.append(response.candidates[0].content)

        # If the model did not request any tool calls, we have our final answer
        if not response.function_calls:
            final_text = response.text or ""
            print("\n--- Final Natural-Language Answer ---")
            print(final_text)
            return final_text

        # Execute each requested tool call and collect the tool response parts
        tool_response_parts: list[types.Part] = []
        for fn_call in response.function_calls:
            fn_name = fn_call.name
            fn_args = dict(fn_call.args or {})
            print(f"\n[Executing Tool] {fn_name}({json.dumps(fn_args)})")

            tool_fn = TOOL_REGISTRY.get(fn_name)
            if tool_fn is None:
                result = {"error": f"Unknown tool '{fn_name}'"}
            else:
                result = tool_fn(**fn_args)

            print(f"[Tool Result]    {json.dumps(result)}")
            tool_response_parts.append(
                types.Part.from_function_response(
                    name=fn_name,
                    response=result,
                )
            )

        # Send tool results back to the model for the next turn
        contents.append(
            types.Content(role="user", parts=tool_response_parts)
        )

    raise RuntimeError(f"Exceeded max_turns ({max_turns}) without a final answer.")


def main() -> None:
    load_dotenv()
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key or api_key == "your_gemini_api_key_here":
        print(
            "Error: GEMINI_API_KEY is not set.\n"
            "1. Get a free key at https://aistudio.google.com/apikey\n"
            "2. Copy .env.example to .env and add your key:\n"
            "   GEMINI_API_KEY=your_actual_api_key_here",
            file=sys.stderr,
        )
        sys.exit(1)

    client = genai.Client(api_key=api_key)

    if len(sys.argv) > 1:
        custom_prompt = " ".join(sys.argv[1:])
        run_tool_calling_agent(client, custom_prompt)
        return

    demo_prompts = [
        # 1. Known order ID
        "What's the status of order A123?",
        # 2. Unknown order ID
        "What's the status of order Z999?",
        # 3. Stretch goal: chaining lookup_customer -> lookup_order_status
        "Can you check the shipping status of all orders for alice@example.com?",
    ]

    for prompt in demo_prompts:
        run_tool_calling_agent(client, prompt)


if __name__ == "__main__":
    main()
