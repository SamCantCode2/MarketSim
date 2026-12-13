from __future__ import annotations

import csv
import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class AgentTickLog:
    tick: int
    agent_id: str
    role: str
    archetype: str
    source_tag: str
    proposed_action: dict[str, Any]
    final_action: dict[str, Any]
    outcome: str
    cash_after: float
    inventory_after: int


@dataclass
class TickSummary:
    tick: int
    num_trades: int
    volume: int
    vwap: float | None
    last_price: float | None
    best_bid: float | None
    best_ask: float | None
    spread: float | None
    slm_action_rate: float
    fallback_count: int
    treasury: float
    total_agent_cash: float
    total_inventory: int


@dataclass
class TelemetryRecorder:
    tick_logs: list[AgentTickLog] = field(default_factory=list)
    summaries: list[TickSummary] = field(default_factory=list)

    def log_agent_tick(self, record: AgentTickLog) -> None:
        self.tick_logs.append(record)

    def record_tick_summary(
        self,
        tick: int,
        tick_trades: list[dict[str, Any]],
        book_summary: dict[str, Any] | None,
        agents: dict[str, Any],
        treasury: float,
        external_outflows: float = 0.0,
    ) -> TickSummary:
        """Compute per-tick market metrics and store a summary row."""
        agent_rows = [r for r in self.tick_logs if r.tick == tick]
        total_decisions = len(agent_rows)
        fallback_count = sum(1 for r in agent_rows if r.source_tag.startswith("fallback:"))
        slm_count = sum(1 for r in agent_rows if r.source_tag.startswith("slm:"))
        slm_rate = round(slm_count / total_decisions, 4) if total_decisions > 0 else 0.0

        num_trades = len(tick_trades)
        volume = sum(int(t["quantity"]) for t in tick_trades)
        notional = sum(float(t["price"]) * int(t["quantity"]) for t in tick_trades)
        vwap = round(notional / volume, 4) if volume > 0 else None
        last_price = round(float(tick_trades[-1]["price"]), 4) if tick_trades else None

        book = book_summary or {}
        best_bid = book.get("best_bid")
        best_ask = book.get("best_ask")
        spread = book.get("spread")

        total_cash = round(sum(float(a.cash) for a in agents.values()), 4)
        total_inv = sum(int(a.inventory) for a in agents.values())

        summary = TickSummary(
            tick=tick,
            num_trades=num_trades,
            volume=volume,
            vwap=vwap,
            last_price=last_price,
            best_bid=best_bid,
            best_ask=best_ask,
            spread=spread,
            slm_action_rate=slm_rate,
            fallback_count=fallback_count,
            treasury=round(float(treasury), 4),
            total_agent_cash=total_cash,
            total_inventory=total_inv,
        )
        self.summaries.append(summary)
        return summary

def compute_price_volatility(prices: list[float]) -> float | None:
    """Sample standard deviation of log returns across clearing prices."""
    if len(prices) < 2:
        return None
    returns: list[float] = []
    for prev, curr in zip(prices[:-1], prices[1:]):
        if prev > 0 and curr > 0:
            returns.append(math.log(curr / prev))
    if len(returns) < 2:
        return None
    mean = sum(returns) / len(returns)
    variance = sum((r - mean) ** 2 for r in returns) / (len(returns) - 1)
    return round(math.sqrt(variance), 6)


def compute_agent_wealth(
    agents: dict[str, Any],
    mark_price: float,
    initial_cash: dict[str, float] | None = None,
) -> list[dict[str, Any]]:
    """Rank agents by mark-to-market wealth and optional net cash delta."""
    rows: list[dict[str, Any]] = []
    for aid, agent in agents.items():
        cash = float(agent.cash)
        inv = int(agent.inventory)
        mtm_wealth = round(cash + inv * mark_price, 2)
        entry: dict[str, Any] = {
            "agent_id": aid,
            "role": agent.role,
            "cash": round(cash, 2),
            "inventory": inv,
            "mark_price": round(mark_price, 2),
            "mtm_wealth": mtm_wealth,
        }
        if initial_cash and aid in initial_cash:
            entry["cash_change"] = round(cash - initial_cash[aid], 2)
        rows.append(entry)
    rows.sort(key=lambda x: x["mtm_wealth"], reverse=True)
    return rows


def fallback_breakdown(tick_logs: list[AgentTickLog]) -> dict[str, int]:
    """Count every source_tag (e.g., slm:limit_buy vs. fallback:no_cash)."""
    counts: dict[str, int] = {}
    for row in tick_logs:
        counts[row.source_tag] = counts.get(row.source_tag, 0) + 1
    return dict(sorted(counts.items(), key=lambda kv: -kv[1]))

def export_telemetry(recorder: TelemetryRecorder, out_dir: str | Path) -> None:
    """Save tick summaries to CSV and per-agent tick decisions to JSONL."""
    target = Path(out_dir)
    target.mkdir(parents=True, exist_ok=True)

    summaries_path = target / "tick_summaries.csv"
    if recorder.summaries:
        fieldnames = list(asdict(recorder.summaries[0]).keys())
        with summaries_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for s in recorder.summaries:
                writer.writerow(asdict(s))

    logs_path = target / "agent_ticks.jsonl"
    with logs_path.open("w", encoding="utf-8") as f:
        for row in recorder.tick_logs:
            f.write(json.dumps(asdict(row), separators=(",", ":")) + "\n")


def check_closed_cash_conservation(
    initial_total_cash: float,
    current_agent_cash: float,
    treasury: float,
    external_inflows: float = 0.0,
    external_outflows: float = 0.0,
    tol: float = 1e-4,
) -> tuple[bool, float]:
    """Verify initial_cash + inflows - outflows == agent_cash + treasury."""
    expected = initial_total_cash + external_inflows - external_outflows
    actual = current_agent_cash + treasury
    diff = actual - expected
    return abs(diff) <= tol, round(diff, 6)