from __future__ import annotations

import json
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Literal

from agents.persona import AgentPersona

Role = Literal["buyer", "seller"]


@dataclass
class PolicyConfig:
    base_url: str = "http://localhost:11434"
    model: str = "qwen2.5:3b"
    timeout_s: float = 15.0
    temperature: float = 0.3
    max_tokens: int = 120
    num_ctx: int = 1024


ACTION_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "action": {
            "type": "string",
            "enum": ["limit_buy", "market_buy", "limit_sell", "market_sell", "restock", "hold"],
        },
        "price": {"type": ["number", "null"]},
        "qty": {"type": "integer", "minimum": 1},
    },
    "required": ["action", "qty"],
}

def build_messages(
    persona: AgentPersona,
    snapshot: dict[str, Any],
    book_summary: dict[str, Any] | None = None,
) -> list[dict[str, str]]:
    """minimal system + user messages to save VRAM and KV cache."""
    allowed_actions = (
        ["limit_buy", "market_buy", "hold"]
        if persona.role == "buyer"
        else ["limit_sell", "market_sell", "restock", "hold"]
    )
    compact_state = {
        "tick": snapshot.get("tick"),
        "you": snapshot.get("you"),
        "recent_prices": snapshot.get("recent_clearing_prices", [])[-4:],
        "book": book_summary or {},
        "allowed_actions": allowed_actions,
        "output_format": {"action": "<one allowed_action>", "price": "<float or null>", "qty": "<int >= 1>"},
    }
    return [
        {"role": "system", "content": persona.to_system_prompt()},
        {"role": "user", "content": json.dumps(compact_state, separators=(",", ":"))},
    ]


def extract_json_object(raw_text: str) -> dict[str, Any] | None:
    """Parse JSON from raw model output, tolerating markdown code fences."""
    text = raw_text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        # Drop opening ```... and closing ```
        lines = [ln for ln in lines[1:] if not ln.strip().startswith("```")]
        text = "\n".join(lines).strip()

    try:
        parsed = json.loads(text)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1 and end > start:
            try:
                parsed = json.loads(text[start : end + 1])
                return parsed if isinstance(parsed, dict) else None
            except json.JSONDecodeError:
                return None
    return None

def fallback_action(
    persona: AgentPersona,
    snapshot: dict[str, Any],
    book_summary: dict[str, Any] | None = None,
    fee_rate: float = 0.02,
) -> dict[str, Any]:
    """Deterministic fallback so a malformed/illegal SLM output never stalls a tick."""
    you = snapshot.get("you", {})
    cash = float(you.get("cash", 0.0))
    inv = int(you.get("inventory", 0))
    book = book_summary or {}
    best_ask = book.get("best_ask")
    best_bid = book.get("best_bid")
    recent_prices = snapshot.get("recent_clearing_prices") or []
    ref_price = (
        float(best_ask)
        if isinstance(best_ask, (int, float))
        else float(recent_prices[-1])
        if recent_prices
        else 10.0
    )

    if persona.role == "buyer":
        max_val = float(you.get("max_valuation", ref_price * 1.2))
        cap_price = round(max_val * (1.0 - persona.margin_or_discount * 0.5), 2)
        affordable_qty = int(cash // max(cap_price * (1.0 + fee_rate), 1e-6))
        needed_qty = max(0, persona.target_inventory - inv)
        qty = min(persona.max_order_qty, needed_qty, affordable_qty)

        if qty <= 0 or cap_price <= 0:
            return {"action": "hold", "price": None, "qty": 1}

        if persona.patience < 0.4 and isinstance(best_ask, (int, float)) and best_ask <= cap_price:
            return {"action": "market_buy", "price": None, "qty": qty}
        return {"action": "limit_buy", "price": max(0.01, cap_price), "qty": qty}

    # Seller fallback
    unit_cost = float(you.get("unit_cost", 5.0))
    min_price = round(unit_cost * (1.0 + persona.margin_or_discount), 2)

    if inv <= 0:
        restock_qty = min(persona.max_order_qty, max(1, persona.target_inventory))
        if cash >= restock_qty * unit_cost:
            return {"action": "restock", "price": None, "qty": restock_qty}
        return {"action": "hold", "price": None, "qty": 1}

    sell_qty = min(persona.max_order_qty, inv)
    ask_price = min_price
    if isinstance(best_bid, (int, float)) and best_bid >= min_price and persona.patience < 0.4:
        return {"action": "market_sell", "price": None, "qty": sell_qty}
    if isinstance(best_ask, (int, float)) and best_ask > min_price:
        ask_price = round(max(min_price, float(best_ask) * 0.98), 2)
    return {"action": "limit_sell", "price": ask_price, "qty": sell_qty}


def sanitize_action(
    raw_action: dict[str, Any] | None,
    persona: AgentPersona,
    snapshot: dict[str, Any],
    book_summary: dict[str, Any] | None = None,
    fee_rate: float = 0.02,
) -> tuple[dict[str, Any], str]:
    """Validate and clamp an SLM action; return (final_action, source_tag)."""
    if not raw_action or not isinstance(raw_action.get("action"), str):
        return fallback_action(persona, snapshot, book_summary, fee_rate), "fallback:parse_or_schema"

    kind = raw_action["action"].strip()
    you = snapshot.get("you", {})
    cash = float(you.get("cash", 0.0))
    inv = int(you.get("inventory", 0))

    try:
        qty = int(raw_action.get("qty", 1))
    except (TypeError, ValueError):
        qty = 1
    qty = max(1, min(qty, persona.max_order_qty))

    raw_price = raw_action.get("price")
    price: float | None = None
    if raw_price is not None:
        try:
            price = round(float(raw_price), 2)
        except (TypeError, ValueError):
            price = None

    if kind == "hold":
        return {"action": "hold", "price": None, "qty": 1}, "slm:hold"

    if persona.role == "buyer":
        max_val = float(you.get("max_valuation", 0.0))
        if kind == "market_buy":
            ref = float((book_summary or {}).get("best_ask") or max_val or 1.0)
            max_affordable = int(cash // max(ref * (1.0 + fee_rate), 1e-6))
            clamped_qty = min(qty, max_affordable)
            if clamped_qty <= 0:
                return fallback_action(persona, snapshot, book_summary, fee_rate), "fallback:no_cash"
            return {"action": "market_buy", "price": None, "qty": clamped_qty}, "slm:market_buy"

        if kind == "limit_buy":
            if price is None or price <= 0:
                return fallback_action(persona, snapshot, book_summary, fee_rate), "fallback:bad_price"
            if max_val > 0 and price > max_val:
                price = round(max_val, 2)
            max_affordable = int(cash // max(price * (1.0 + fee_rate), 1e-6))
            clamped_qty = min(qty, max_affordable)
            if clamped_qty <= 0:
                return fallback_action(persona, snapshot, book_summary, fee_rate), "fallback:no_cash"
            return {"action": "limit_buy", "price": price, "qty": clamped_qty}, "slm:limit_buy"

        return fallback_action(persona, snapshot, book_summary, fee_rate), "fallback:wrong_role_action"

    # Seller rules
    unit_cost = float(you.get("unit_cost", 0.0))
    if kind == "restock":
        if unit_cost <= 0:
            return fallback_action(persona, snapshot, book_summary, fee_rate), "fallback:bad_unit_cost"
        max_affordable = int(cash // unit_cost)
        clamped_qty = min(qty, max_affordable)
        if clamped_qty <= 0:
            return fallback_action(persona, snapshot, book_summary, fee_rate), "fallback:no_restock_cash"
        return {"action": "restock", "price": None, "qty": clamped_qty}, "slm:restock"

    if kind == "market_sell":
        clamped_qty = min(qty, inv)
        if clamped_qty <= 0:
            return fallback_action(persona, snapshot, book_summary, fee_rate), "fallback:no_inventory"
        return {"action": "market_sell", "price": None, "qty": clamped_qty}, "slm:market_sell"

    if kind == "limit_sell":
        clamped_qty = min(qty, inv)
        if clamped_qty <= 0:
            return fallback_action(persona, snapshot, book_summary, fee_rate), "fallback:no_inventory"
        if price is None or price <= 0:
            return fallback_action(persona, snapshot, book_summary, fee_rate), "fallback:bad_price"
        floor_price = round(unit_cost * (1.0 + persona.margin_or_discount), 2)
        if price < floor_price:
            price = floor_price
        return {"action": "limit_sell", "price": price, "qty": clamped_qty}, "slm:limit_sell"

    return fallback_action(persona, snapshot, book_summary, fee_rate), "fallback:unknown_action"


class SLMPolicy:
    def __init__(self, config: PolicyConfig | None = None) -> None:
        self.config = config or PolicyConfig()

    def _query_ollama(self, messages: list[dict[str, str]]) -> str:
        url = f"{self.config.base_url.rstrip('/')}/api/chat"
        payload = {
            "model": self.config.model,
            "messages": messages,
            "stream": False,
            "format": ACTION_JSON_SCHEMA,
            "options": {
                "temperature": self.config.temperature,
                "num_predict": self.config.max_tokens,
                "num_ctx": self.config.num_ctx,
            },
        }
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.config.timeout_s) as resp:
                body = json.loads(resp.read().decode("utf-8"))
                return body.get("message", {}).get("content", "")
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError):
            return ""

    def decide(
        self,
        persona: AgentPersona,
        snapshot: dict[str, Any],
        book_summary: dict[str, Any] | None = None,
        fee_rate: float = 0.02,
    ) -> tuple[dict[str, Any], str]:
        messages = build_messages(persona, snapshot, book_summary)
        raw_content = self._query_ollama(messages)
        parsed = extract_json_object(raw_content) if raw_content else None
        return sanitize_action(parsed, persona, snapshot, book_summary, fee_rate)