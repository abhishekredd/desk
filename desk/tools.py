"""Challenge 6: provider-native tool calling for Desk.

Tools are deliberately small, validated, logged, and read-only except for the safe calculator.
"""
from __future__ import annotations

import ast
import csv
import json
import operator
import os
import re
import sqlite3
import time
from pathlib import Path
from typing import Any

from . import llm, rag

ROOT = Path(__file__).resolve().parent.parent
ORDERS_PATH = ROOT / "data" / "orders.db"
CATALOG_PATH = ROOT / "catalog.csv"
LOG_PATH = ROOT / "logs" / "tool_calls.jsonl"
MAX_TOOL_ROUNDS = 8

# Provider-neutral definitions are converted to each provider's native schema below.
TOOL_SPECS = [
    {"name": "get_order", "description": "Look up one exact Meridian order ID in the order database. Use this for order status, customer, line items, shipment status and dates. Never guess an order ID. Returns a structured not_found result for unknown IDs.", "parameters": {"type": "object", "properties": {"order_id": {"type": "string", "description": "Exact order ID, e.g. MS-10422"}}, "required": ["order_id"], "additionalProperties": False}},
    {"name": "search_catalog", "description": "Search Meridian's product catalog by product words, SKU fragments, category or optional filters. Use when the user describes a product or asks to find matching catalog items. Filters may include category, min_price, max_price and in_stock.", "parameters": {"type": "object", "properties": {"query": {"type": "string", "description": "Product name, description, SKU or search terms"}, "filters": {"type": "object", "properties": {"category": {"type": ["string", "null"]}, "min_price": {"type": ["number", "null"]}, "max_price": {"type": ["number", "null"]}, "in_stock": {"type": ["boolean", "null"]}}, "required": ["category", "min_price", "max_price", "in_stock"], "additionalProperties": False}}, "required": ["query", "filters"], "additionalProperties": False}},
    {"name": "check_stock", "description": "Check the current catalog stock quantity for one exact SKU. Use only when an exact SKU is known; do not infer or alter SKU punctuation.", "parameters": {"type": "object", "properties": {"sku": {"type": "string", "description": "Exact catalog SKU"}}, "required": ["sku"], "additionalProperties": False}},
    {"name": "calculate", "description": "Safely evaluate a basic arithmetic expression. Supports numbers, parentheses, +, -, *, /, //, %, and **. Use for all requested arithmetic instead of mental calculation. No variables, names, functions or code execution.", "parameters": {"type": "object", "properties": {"expression": {"type": "string", "description": "Arithmetic expression, e.g. (340 * 1875) * (1 - 0.12)"}}, "required": ["expression"], "additionalProperties": False}},
    {"name": "search_policies", "description": "Search Meridian's policy knowledge using the Challenge 5 hybrid retriever. Use for policy terms, eligibility, procedures, discounts and exceptions. Return source chunk IDs and excerpts; cite those IDs in the answer.", "parameters": {"type": "object", "properties": {"query": {"type": "string", "description": "Specific policy question or search query"}}, "required": ["query"], "additionalProperties": False}},
]

OPENAI_TOOLS = [{"type": "function", "name": x["name"], "description": x["description"], "parameters": x["parameters"], "strict": True} for x in TOOL_SPECS]
ANTHROPIC_TOOLS = [{"name": x["name"], "description": x["description"], "input_schema": x["parameters"]} for x in TOOL_SPECS]


def _log(name: str, args: dict, result: dict, elapsed_ms: float) -> None:
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    row = {"timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "tool": name,
           "arguments": args, "result_ok": result.get("ok", False), "elapsed_ms": round(elapsed_ms, 2)}
    with LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _ok(data: Any) -> dict:
    return {"ok": True, "data": data}


def _error(kind: str, message: str) -> dict:
    return {"ok": False, "error": {"type": kind, "message": message}}


def _read_order(order_id: str) -> dict | None:
    if not ORDERS_PATH.exists():
        raise FileNotFoundError(f"Order database not found: {ORDERS_PATH}")
    with sqlite3.connect(ORDERS_PATH) as conn:
        conn.row_factory = sqlite3.Row
        row = conn.execute(
            "SELECT order_id, status, status_label, note FROM orders WHERE order_id = ?",
            (order_id,),
        ).fetchone()
    return dict(row) if row else None


def get_order(order_id: str) -> dict:
    if not isinstance(order_id, str) or not re.fullmatch(r"MS-[A-Z0-9]+", order_id.strip().upper()):
        return _error("validation_error", "Provide an order ID in the form MS-... .")
    try:
        order = _read_order(order_id.strip().upper())
    except Exception as e:
        return _error("data_error", str(e))
    if order is None:
        return _error("not_found", f"Order {order_id.strip().upper()} was not found.")
    return _ok(order)


def _catalog_rows() -> list[dict]:
    if not CATALOG_PATH.exists():
        raise FileNotFoundError(f"Catalog not found: {CATALOG_PATH}")
    with CATALOG_PATH.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def search_catalog(query: str, filters: dict | None = None) -> dict:
    if not isinstance(query, str) or not query.strip():
        return _error("validation_error", "query must be a non-empty string")
    filters = filters or {}
    allowed = {"category", "min_price", "max_price", "in_stock"}
    if not isinstance(filters, dict) or set(filters) - allowed:
        return _error("validation_error", "filters may contain category, min_price, max_price and in_stock only")
    terms = set(re.findall(r"[a-z0-9]+", query.lower()))
    try:
        rows = _catalog_rows()
        scored = []
        for row in rows:
            price, stock = float(row["unit_price"]), int(row["stock"])
            if filters.get("category") and filters["category"].lower() not in row["category"].lower(): continue
            if filters.get("min_price") is not None and price < float(filters["min_price"]): continue
            if filters.get("max_price") is not None and price > float(filters["max_price"]): continue
            if filters.get("in_stock") is True and stock <= 0: continue
            if filters.get("in_stock") is False and stock > 0: continue
            hay = " ".join(str(v) for v in row.values()).lower()
            name = row.get("name", "").lower()
            sku = row.get("sku", "").lower()
            phrase = query.lower().strip()
            score = sum(5 for t in terms if t in name) + sum(1 for t in terms if t in hay)
            if phrase in name: score += 100
            if phrase == sku: score += 200
            if score or not terms:
                scored.append((score, row))
        scored.sort(key=lambda x: (-x[0], x[1]["sku"]))
        return _ok({"count": min(len(scored), 10), "results": [r for _, r in scored[:10]]})
    except Exception as e:
        return _error("data_error", str(e))


def check_stock(sku: str) -> dict:
    if not isinstance(sku, str) or not sku.strip():
        return _error("validation_error", "sku must be a non-empty string")
    try:
        row = next((r for r in _catalog_rows() if r["sku"].upper() == sku.strip().upper()), None)
    except Exception as e:
        return _error("data_error", str(e))
    if row is None:
        return _error("not_found", f"SKU {sku.strip()} was not found in the catalog.")
    return _ok({"sku": row["sku"], "name": row["name"], "stock": int(row["stock"]), "unit_price": float(row["unit_price"])})


_BINOPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
           ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod, ast.Pow: operator.pow}
_UNARY = {ast.UAdd: operator.pos, ast.USub: operator.neg}

def _eval_node(node):
    if isinstance(node, ast.Expression): return _eval_node(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool): return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _BINOPS:
        left, right = _eval_node(node.left), _eval_node(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 10: raise ValueError("Exponent magnitude must be 10 or less")
        value = _BINOPS[type(node.op)](left, right)
        if abs(value) > 1e15: raise ValueError("Result is too large")
        return value
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY: return _UNARY[type(node.op)](_eval_node(node.operand))
    raise ValueError("Only numeric arithmetic is allowed")


def calculate(expression: str) -> dict:
    if not isinstance(expression, str) or not expression.strip() or len(expression) > 200:
        return _error("validation_error", "expression must be 1-200 characters")
    try:
        tree = ast.parse(expression, mode="eval")
        value = _eval_node(tree)
        if isinstance(value, float) and not (float("-inf") < value < float("inf")):
            raise ValueError("Result is not finite")
        return _ok({"expression": expression, "result": value})
    except ZeroDivisionError:
        return _error("calculation_error", "Division by zero")
    except Exception as e:
        return _error("validation_error", str(e))


def search_policies(query: str) -> dict:
    if not isinstance(query, str) or not query.strip(): return _error("validation_error", "query must be non-empty")
    try:
        hits = rag.retrieve(query, top_k=5, mode="hybrid")
        hits = rag.prefer_latest_policy(hits, query)
        return _ok({"results": [{"source": c.id, "effective_date": c.effective_date, "excerpt": c.text[:1800]} for c, _ in hits]})
    except Exception as e:
        return _error("retrieval_error", str(e))


_DISPATCH = {"get_order": get_order, "search_catalog": search_catalog, "check_stock": check_stock,
             "calculate": calculate, "search_policies": search_policies}


def execute_tool(name: str, arguments: dict) -> dict:
    started = time.perf_counter()
    if name not in _DISPATCH:
        result = _error("unknown_tool", f"Tool '{name}' is not available.")
        _log(name, arguments if isinstance(arguments, dict) else {}, result, (time.perf_counter()-started)*1000)
        return result
    if not isinstance(arguments, dict):
        result = _error("validation_error", "Tool arguments must be a JSON object.")
    else:
        try:
            fn = _DISPATCH[name]
            result = fn(**arguments)
            if not isinstance(result, dict) or "ok" not in result: result = _error("tool_error", "Tool returned an invalid result")
        except TypeError as e:
            result = _error("validation_error", f"Invalid tool arguments: {e}")
        except Exception as e:
            result = _error("tool_error", str(e))
    _log(name, arguments, result, (time.perf_counter()-started)*1000)
    return result


SYSTEM = """You are Desk, Meridian Supply Co.'s customer-operations assistant. Use the provided tools for order, catalog, stock, arithmetic and policy questions. Do not invent tool results. If a tool returns an error or not_found, explain it clearly and do not pretend the action succeeded. These tools are read-only: do not claim to create, update, cancel or submit anything. For calculations, call calculate. For policies, use search_policies and cite the exact source IDs returned. You may request multiple tools in one turn when independently useful. If a tool fails, use the structured error result and continue when possible. Be concise and professional."""


def _anthropic_agent(question: str, max_rounds: int) -> str:
    import json
    model = llm.default_model()
    mod = __import__("anthropic")
    client = llm._anthropic_client(bedrock=llm.provider_name() == "bedrock")
    messages = [{"role": "user", "content": question}]
    for _ in range(max_rounds):
        response = llm.with_retries(lambda: client.messages.create(model=model, system=SYSTEM,
            max_tokens=min(llm.MAX_OUTPUT_TOKENS, 4096), tools=ANTHROPIC_TOOLS, messages=messages), mod, model)
        messages.append({"role": "assistant", "content": response.content})
        calls = [b for b in response.content if getattr(b, "type", None) == "tool_use"]
        if not calls:
            return "\n".join(b.text for b in response.content if getattr(b, "type", None) == "text") or "I couldn't produce a final answer."
        results = []
        for call in calls:
            try: args = dict(call.input)
            except Exception: args = {}
            result = execute_tool(call.name, args)
            results.append({"type": "tool_result", "tool_use_id": call.id, "content": json.dumps(result, ensure_ascii=False)})
        messages.append({"role": "user", "content": results})
    return "I reached the tool-call limit before completing the request. Please narrow the question."


def _openai_agent(question: str, max_rounds: int) -> str:
    import json
    model = llm.default_model()
    mod = __import__("openai")
    client = llm._azure_client()
    inputs: list[Any] = [{"role": "user", "content": question}]
    for _ in range(max_rounds):
        response = llm.with_retries(lambda: client.responses.create(model=model, instructions=SYSTEM,
            input=inputs, tools=OPENAI_TOOLS, max_output_tokens=llm.MAX_OUTPUT_TOKENS), mod, model, env="AZURE_OPENAI_BASE_URL")
        outputs = list(response.output)
        calls = [x for x in outputs if getattr(x, "type", None) == "function_call"]
        if not calls:
            return response.output_text or "I couldn't produce a final answer."
        inputs.extend(outputs)
        for call in calls:
            try: args = json.loads(call.arguments)
            except Exception: args = {}
            result = execute_tool(call.name, args)
            inputs.append({"type": "function_call_output", "call_id": call.call_id,
                           "output": json.dumps(result, ensure_ascii=False)})
    return "I reached the tool-call limit before completing the request. Please narrow the question."


def run_agent(question: str, max_rounds: int = MAX_TOOL_ROUNDS) -> str:
    if not question.strip(): raise llm.DeskError("Question cannot be empty")
    provider = llm.provider_name()
    if provider in {"bedrock", "anthropic"}: return _anthropic_agent(question, max_rounds)
    if provider == "azure": return _openai_agent(question, max_rounds)
    raise llm.DeskError(f"Tool calling is not configured for provider '{provider}'.")
