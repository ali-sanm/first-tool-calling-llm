# Your First Tool-Calling LLM Call

A beginner-friendly Python project demonstrating **LLM tool calling (function calling)** using the **Google Gemini API** (`google-genai` SDK). Instead of guessing answers from memory, the model decides when to call Python functions (`lookup_order_status` and `lookup_customer`), receives the structured tool results, and produces a grounded natural-language response.

## What Is a Tool Call?

Normally, an LLM only takes text in and returns text out. **Tool calling** lets you give the model a list of functions (with JSON schemas describing their names, purposes, and parameters). When a user asks a question that requires real data:

1. **Model requests a tool call:** Instead of answering immediately, the model returns a `function_call` specifying which function to run and what arguments to pass (e.g., `lookup_order_status(order_id="A123")`).
2. **Your code executes the function:** Your Python glue code reads the function name and arguments, runs the actual Python function locally, and captures the return value.
3. **Send the result back:** You send the function's output back to the model as a `function_response` message.
4. **Final grounded answer:** The model reads the tool output and writes a clear, accurate natural-language answer (or chains another tool call if needed).

## Project Structure

```text
first-tool-calling-llm/
├── main.py            # Tool definitions, JSON schemas, and Gemini tool-calling loop
├── requirements.txt   # Python dependencies (google-genai, python-dotenv)
├── .env.example       # Template for your GEMINI_API_KEY
├── .gitignore         # Ensures .env and .venv are never committed
└── README.md          # Project documentation
```

## Setup & How to Run

### 1. Get a Free Gemini API Key
1. Go to [Google AI Studio](https://aistudio.google.com/apikey).
2. Sign in and create a free API key.

### 2. Install Dependencies
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```
*(On macOS/Linux: `source .venv/bin/activate`)*

### 3. Configure Your `.env` File
Copy `.env.example` to `.env` and paste your API key:
```powershell
Copy-Item .env.example .env
```
Then edit `.env`:
```env
GEMINI_API_KEY=your_actual_api_key_here
```

### 4. Run the Script
Run the built-in demo scenarios (known order, unknown order, and multi-tool customer lookup):
```powershell
python main.py
```

Or pass your own custom question:
```powershell
python main.py "What is the status of order B456?"
```

## Implemented Tools

- `lookup_order_status(order_id: str) -> dict` — Looks up the current shipping status, carrier, and ETA for an order ID from a mock order database (returns `"not found"` if the ID doesn't exist).
- `lookup_customer(email: str) -> dict` *(Stretch Goal)* — Looks up a customer's profile and associated order IDs by email, enabling the model to chain `lookup_customer` → `lookup_order_status` in a single conversation.
