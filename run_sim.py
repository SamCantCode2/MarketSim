from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from agents.persona import AgentPersona, build_agent_cohort
from agents.policy import PolicyConfig, SLMPolicy, fallback_action
from engine.matching import Order, OrderBook, match_order, settle_fills
from engine.world import AgentState, MarketEvent, MarketplaceWorld
from telemetry.metrics import (
    AgentTickLog,
    TelemetryRecorder,
    check_closed_cash_conservation,
    compute_agent_wealth,
    compute_price_volatility,
    export_telemetry,
    fallback_breakdown,
)


def execute_agent_action(
    world: MarketplaceWorld,
    book: OrderBook,
    agent: AgentState,
    action: dict[str, Any],
    external_outflows: float,
) -> tuple[str, float]:
    """Apply one sanitized action to the world or order book. Returns (outcome, updated_outflows)."""
    kind = action["action"]
    qty = int(action.get("qty", 1))
    price = action.get("price")

    if kind == "hold":
        return "hold", external_outflows

    if kind == "restock" and agent.role == "seller":
        total_cost = qty * agent.unit_cost
        if agent.cash < total_cost:
            return "rejected:insufficient_cash_restock", external_outflows
        agent.cash -= total_cost
        agent.inventory += qty
        external_outflows += total_cost
        return f"restocked:{qty}@{agent.unit_cost:.2f}", external_outflows

    if kind in ("limit_buy", "market_buy") and agent.role == "buyer":
        order_type = "limit" if kind == "limit_buy" else "market"
        est_price = float(price) if price is not None else float(book.best_ask() or agent.max_valuation)
        max_affordable = int(agent.cash // max(est_price * (1.0 + world.fee_rate), 1e-9))
        valid_qty = min(qty, max_affordable)
        if valid_qty <= 0:
            return "rejected:insufficient_cash", external_outflows

        seq = book.next_seq()
        order = Order(
            order_id=f"ord_{world.tick}_{seq}",
            agent_id=agent.agent_id,
            side="buy",
            order_type=order_type,
            quantity=valid_qty,
            price=float(price) if order_type == "limit" else None,
            tick_created=world.tick,
            seq=seq,
        )
        fills = match_order(book, order)
        settle_fills(world, fills)
        filled_qty = sum(f.quantity for f in fills)
        return f"{kind}:filled={filled_qty}/req={valid_qty}", external_outflows

    if kind in ("limit_sell", "market_sell") and agent.role == "seller":
        valid_qty = min(qty, agent.inventory)
        if valid_qty <= 0:
            return "rejected:no_inventory", external_outflows

        order_type = "limit" if kind == "limit_sell" else "market"
        seq = book.next_seq()
        order = Order(
            order_id=f"ord_{world.tick}_{seq}",
            agent_id=agent.agent_id,
            side="sell",
            order_type=order_type,
            quantity=valid_qty,
            price=float(price) if order_type == "limit" else None,
            tick_created=world.tick,
            seq=seq,
        )
        fills = match_order(book, order)
        settle_fills(world, fills)
        filled_qty = sum(f.quantity for f in fills)
        return f"{kind}:filled={filled_qty}/req={valid_qty}", external_outflows

    return "rejected:invalid_action", external_outflows

def apply_scenario_shock(world: MarketplaceWorld, scenario: str) -> None:
    """Inject controlled shocks on specific ticks."""
    if scenario == "supply_shock" and world.tick == 15:
        for agent in world.agents.values():
            if agent.role == "seller":
                agent.unit_cost = round(agent.unit_cost * 1.35, 2)
        world.events.append(
            MarketEvent(tick=world.tick, event_type="supply_shock", description="Seller unit_cost +35%")
        )
    elif scenario == "demand_surge" and world.tick == 15:
        for agent in world.agents.values():
            if agent.role == "buyer":
                agent.cash = round(agent.cash + 60.0, 2)
                agent.max_valuation = round(agent.max_valuation * 1.20, 2)
        world.events.append(
            MarketEvent(tick=world.tick, event_type="demand_surge", description="Buyer cash +60, max_val +20%")
        )


def expire_stale_orders(book: OrderBook, current_tick: int, max_age: int = 3) -> None:
    """Prune resting limit orders older than max_age ticks so stale quotes clear."""
    book.bids = [entry for entry in book.bids if (current_tick - entry[2].tick_created) < max_age and entry[2].quantity > 0]
    book.asks = [entry for entry in book.asks if (current_tick - entry[2].tick_created) < max_age and entry[2].quantity > 0]
    import heapq
    heapq.heapify(book.bids)
    heapq.heapify(book.asks)


def run_simulation(
    ticks: int = 30,
    num_buyers: int = 4,
    num_sellers: int = 4,
    seed: int = 42,
    scenario: str = "baseline",
    model: str = "qwen2.5:3b",
    base_url: str = "http://localhost:11434",
    dry_run: bool = False,
    out_dir: str = "runs/latest",
) -> None:
    world = MarketplaceWorld(fee_rate=0.02)
    book = OrderBook()
    recorder = TelemetryRecorder()

    cohort = build_agent_cohort(num_buyers=num_buyers, num_sellers=num_sellers, seed=seed)
    personas: dict[str, AgentPersona] = {}
    initial_cash_by_agent: dict[str, float] = {}

    for state, persona in cohort:
        world.register_agent(state)
        personas[state.agent_id] = persona
        initial_cash_by_agent[state.agent_id] = state.cash

    initial_total_cash = sum(initial_cash_by_agent.values())
    external_inflows = 0.0
    external_outflows = 0.0

    policy = SLMPolicy(PolicyConfig(base_url=base_url, model=model))

    for _ in range(ticks):
        world.tick += 1
        trade_start_idx = len(world.trades)

        before_cash = sum(a.cash for a in world.agents.values())
        apply_scenario_shock(world, scenario)
        after_cash = sum(a.cash for a in world.agents.values())
        if after_cash > before_cash:
            external_inflows += after_cash - before_cash

        expire_stale_orders(book, world.tick, max_age=3)

        # Rotate turn order each tick to avoid positional bias
        ordered_ids = list(world.agents.keys())
        offset = world.tick % len(ordered_ids)
        ordered_ids = ordered_ids[offset:] + ordered_ids[:offset]

        for aid in ordered_ids:
            agent = world.agents[aid]
            persona = personas[aid]
            snapshot = world.snapshot_for_agent(aid, lookback=4)
            book_summary = book.depth_summary(levels=3)

            if dry_run:
                action = fallback_action(persona, snapshot, book_summary, world.fee_rate)
                source_tag = "dry_run:heuristic"
            else:
                action, source_tag = policy.decide(persona, snapshot, book_summary, world.fee_rate)

            outcome, external_outflows = execute_agent_action(
                world, book, agent, action, external_outflows
            )

            recorder.log_agent_tick(
                AgentTickLog(
                    tick=world.tick,
                    agent_id=aid,
                    role=agent.role,
                    archetype=persona.archetype,
                    source_tag=source_tag,
                    proposed_action=action,
                    final_action=action,
                    outcome=outcome,
                    cash_after=round(agent.cash, 2),
                    inventory_after=agent.inventory,
                )
            )

        tick_trades = world.trades[trade_start_idx:]
        summary = recorder.record_tick_summary(
            tick=world.tick,
            tick_trades=tick_trades,
            book_summary=book.depth_summary(levels=3),
            agents=world.agents,
            treasury=world.treasury,
            external_outflows=external_outflows,
        )

        vwap_str = f"{summary.vwap:.2f}" if summary.vwap is not None else "n/a"
        spread_str = f"{summary.spread:.2f}" if summary.spread is not None else "n/a"
        print(
            f"Tick {summary.tick:02d} | trades={summary.num_trades} vol={summary.volume} "
            f"vwap={vwap_str} spread={spread_str} slm_rate={summary.slm_action_rate:.0%}"
        )

    export_telemetry(recorder, out_dir)

    ok_cash, diff = check_closed_cash_conservation(
        initial_total_cash=initial_total_cash,
        current_agent_cash=sum(a.cash for a in world.agents.values()),
        treasury=world.treasury,
        external_inflows=external_inflows,
        external_outflows=external_outflows,
    )
    mark_price = world.price_history[-1] if world.price_history else 10.0
    leaderboard = compute_agent_wealth(world.agents, mark_price, initial_cash_by_agent)
    vol = compute_price_volatility(world.price_history)

    print("\n--- Run Complete ---")
    print(f"Cash conservation OK: {ok_cash} (diff={diff})")
    print(f"Total trades: {len(world.trades)} | Volatility: {vol}")
    print("Action sources:", fallback_breakdown(recorder.tick_logs))
    print("Top 3 agents by MTM wealth:", leaderboard[:3])
    print(f"Telemetry saved to: {Path(out_dir).resolve()}")

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run SLM marketplace simulation")
    parser.add_argument("--ticks", type=int, default=30)
    parser.add_argument("--buyers", type=int, default=4)
    parser.add_argument("--sellers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--scenario",
        choices=["baseline", "supply_shock", "demand_surge"],
        default="baseline",
    )
    parser.add_argument("--model", type=str, default="qwen2.5:3b")
    parser.add_argument("--base-url", type=str, default="http://localhost:11434")
    parser.add_argument("--dry-run", action="store_true", help="Use deterministic fallback heuristics only")
    parser.add_argument("--out-dir", type=str, default="runs/latest")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_simulation(
        ticks=args.ticks,
        num_buyers=args.buyers,
        num_sellers=args.sellers,
        seed=args.seed,
        scenario=args.scenario,
        model=args.model,
        base_url=args.base_url,
        dry_run=args.dry_run,
        out_dir=args.out_dir,
    )
