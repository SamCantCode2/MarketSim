from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any
import streamlit as st

def load_run_data(run_dir: str | Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Load tick_summaries.csv and agent_ticks.jsonl from a simulation output folder."""
    base = Path(run_dir)
    summaries: list[dict[str, Any]] = []
    agent_ticks: list[dict[str, Any]] = []

    summaries_path = base / "tick_summaries.csv"
    if summaries_path.exists():
        with summaries_path.open("r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                summaries.append(_cast_summary_row(row))

    ticks_path = base / "agent_ticks.jsonl"
    if ticks_path.exists():
        with ticks_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    agent_ticks.append(json.loads(line))

    return summaries, agent_ticks


def _cast_summary_row(row: dict[str, str]) -> dict[str, Any]:
    def to_float(val: str | None) -> float | None:
        if val is None or val == "" or val.lower() == "none":
            return None
        return float(val)

    def to_int(val: str | None, default: int = 0) -> int:
        if val is None or val == "" or val.lower() == "none":
            return default
        return int(float(val))

    return {
        "tick": to_int(row.get("tick")),
        "num_trades": to_int(row.get("num_trades")),
        "volume": to_int(row.get("volume")),
        "vwap": to_float(row.get("vwap")),
        "last_price": to_float(row.get("last_price")),
        "best_bid": to_float(row.get("best_bid")),
        "best_ask": to_float(row.get("best_ask")),
        "spread": to_float(row.get("spread")),
        "slm_action_rate": to_float(row.get("slm_action_rate")) or 0.0,
        "fallback_count": to_int(row.get("fallback_count")),
        "treasury": to_float(row.get("treasury")) or 0.0,
        "total_agent_cash": to_float(row.get("total_agent_cash")) or 0.0,
        "total_inventory": to_int(row.get("total_inventory")),
    }


def summarize_agent_behavior(agent_ticks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Aggregate per-agent decision counts, fallback rates, and final state."""
    by_agent: dict[str, dict[str, Any]] = {}
    for row in agent_ticks:
        aid = row["agent_id"]
        entry = by_agent.setdefault(
            aid,
            {
                "agent_id": aid,
                "role": row.get("role", ""),
                "archetype": row.get("archetype", ""),
                "ticks": 0,
                "slm_decisions": 0,
                "fallbacks": 0,
                "holds": 0,
                "trades_or_restocks": 0,
                "final_cash": row.get("cash_after", 0.0),
                "final_inventory": row.get("inventory_after", 0),
            },
        )
        entry["ticks"] += 1
        src = str(row.get("source_tag", ""))
        outcome = str(row.get("outcome", ""))
        action_type = str((row.get("final_action") or {}).get("action", ""))

        if src.startswith("slm:"):
            entry["slm_decisions"] += 1
        elif src.startswith("fallback:"):
            entry["fallbacks"] += 1

        if action_type == "hold":
            entry["holds"] += 1
        if "filled=" in outcome or outcome.startswith("restocked:"):
            entry["trades_or_restocks"] += 1

        entry["final_cash"] = row.get("cash_after", entry["final_cash"])
        entry["final_inventory"] = row.get("inventory_after", entry["final_inventory"])

    rows = []
    for item in by_agent.values():
        total = max(1, item["ticks"])
        item["slm_rate"] = round(item["slm_decisions"] / total, 2)
        rows.append(item)
    return sorted(rows, key=lambda r: r["agent_id"])

def render_streamlit_app(default_runs_root: str = "runs") -> None:

    st.set_page_config(page_title="SLM Marketplace Telemetry", layout="wide")
    st.title("SLM Marketplace Simulation Dashboard")

    root = Path(default_runs_root)
    run_dirs = sorted([p for p in root.iterdir() if p.is_dir()]) if root.exists() else []
    run_names = [p.name for p in run_dirs]

    if not run_names:
        st.warning(f"No run directories found under `{default_runs_root}`. Run `run_sim.py` first.")
        return

    col_sel1, col_sel2 = st.columns(2)
    primary_name = col_sel1.selectbox("Primary run", run_names, index=0)
    compare_options = ["None"] + run_names
    compare_name = col_sel2.selectbox("Compare against run (optional)", compare_options, index=0)

    summaries, agent_ticks = load_run_data(root / primary_name)
    if not summaries:
        st.error(f"No `tick_summaries.csv` found in `{root / primary_name}`.")
        return

    total_volume = sum(r["volume"] for r in summaries)
    total_trades = sum(r["num_trades"] for r in summaries)
    avg_slm_rate = sum(r["slm_action_rate"] for r in summaries) / len(summaries)
    total_fallbacks = sum(r["fallback_count"] for r in summaries)
    final_vwap = next((r["vwap"] for r in reversed(summaries) if r["vwap"] is not None), None)

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Total Trades", total_trades)
    m2.metric("Total Volume", total_volume)
    m3.metric("Latest VWAP", f"{final_vwap:.2f}" if final_vwap is not None else "n/a")
    m4.metric("Avg SLM Rate", f"{avg_slm_rate:.0%}")
    m5.metric("Fallback Count", total_fallbacks)

    # Price & Spread Charts
    price_series = {
        "vwap": [r["vwap"] for r in summaries],
        "best_bid": [r["best_bid"] for r in summaries],
        "best_ask": [r["best_ask"] for r in summaries],
    }
    if compare_name != "None":
        cmp_summaries, _ = load_run_data(root / compare_name)
        if cmp_summaries:
            price_series[f"{compare_name}_vwap"] = [r["vwap"] for r in cmp_summaries]

    st.subheader("Price Discovery & Top-of-Book Quotes")
    st.line_chart(price_series)

    c_left, c_right = st.columns(2)
    with c_left:
        st.subheader("Volume & Bid-Ask Spread per Tick")
        st.line_chart(
            {
                "volume": [float(r["volume"]) for r in summaries],
                "spread": [r["spread"] for r in summaries],
            }
        )
    with c_right:
        st.subheader("SLM Action Rate & Fallbacks")
        st.line_chart(
            {
                "slm_action_rate": [r["slm_action_rate"] for r in summaries],
                "fallback_count": [float(r["fallback_count"]) for r in summaries],
            }
        )

    st.subheader("Agent Behavior & Final Balances")
    st.dataframe(summarize_agent_behavior(agent_ticks), use_container_width=True)

    if agent_ticks:
        selected_agent = st.selectbox(
            "Inspect single agent decision log",
            sorted({r["agent_id"] for r in agent_ticks}),
        )
        agent_rows = [r for r in agent_ticks if r["agent_id"] == selected_agent]
        st.dataframe(agent_rows, use_container_width=True)


def print_cli_summary(run_dir: str | Path) -> None:
    summaries, agent_ticks = load_run_data(run_dir)
    if not summaries:
        print(f"No telemetry found in {run_dir}")
        return

    print(f"Run: {Path(run_dir).resolve()}")
    print(f"Ticks: {len(summaries)} | Trades: {sum(r['num_trades'] for r in summaries)} | Volume: {sum(r['volume'] for r in summaries)}")
    print(f"Total fallbacks: {sum(r['fallback_count'] for r in summaries)}")
    print("\nAgent Summary:")
    for row in summarize_agent_behavior(agent_ticks):
        print(
            f"  {row['agent_id']:10s} ({row['archetype']:18s}) | "
            f"slm={row['slm_rate']:4.0%} | fallbacks={row['fallbacks']:2d} | "
            f"exec={row['trades_or_restocks']:2d} | cash={row['final_cash']:6.2f} | inv={row['final_inventory']:2d}"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="View marketplace simulation telemetry")
    parser.add_argument("--run-dir", type=str, default="runs/latest")
    parser.add_argument("--runs-root", type=str, default="runs")
    parser.add_argument("--cli", action="store_true", help="Print summary in terminal instead of launching Streamlit")
    args, _ = parser.parse_known_args()

    if args.cli:
        print_cli_summary(args.run_dir)
    else:
        render_streamlit_app(default_runs_root=args.runs_root)
