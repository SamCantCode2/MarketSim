from __future__ import annotations

from dataclasses import dataclass, field
import random
from typing import Literal
from engine.world import AgentState

Role = Literal["buyer", "seller"]
StrategyArchetype = Literal[
    "value_hunter",
    "momentum_chaser",
    "steady_accumulator",
    "margin_defender",
    "volume_undercutter",
    "market_maker",
]


@dataclass(frozen=True)
class AgentPersona:
    name: str
    role: Role
    archetype: StrategyArchetype
    risk_tolerance: float        # 0.0 (conservative) to 1.0 (aggressive)
    patience: float              # 0.0 (uses market orders) to 1.0 (posts passive limits)
    target_inventory: int        # Desired stock level
    margin_or_discount: float    # Sellers: min markup over unit_cost; Buyers: desired discount below max_valuation
    max_order_qty: int = 3
    notes: str = ""

    def to_system_prompt(self) -> str:
        """Compact, deterministic system prompt optimized for 1B-3B SLMs."""
        if self.role == "buyer":
            goal = (
                f"Buy up to target inventory ({self.target_inventory} units) below your max_valuation. "
                f"Aim for at least {self.margin_or_discount:.0%} surplus below max_valuation."
            )
            order_style = (
                "Prefer passive limit bids below best_ask and wait for fills."
                if self.patience >= 0.6
                else "Cross the spread with aggressive limit or market buys when price is attractive."
            )
        else:
            goal = (
                f"Sell inventory for profit while maintaining at least {self.margin_or_discount:.0%} "
                f"markup above unit_cost. Restock when inventory drops below {self.target_inventory}."
            )
            order_style = (
                "Hold firm on margin; avoid aggressive price cuts."
                if self.patience >= 0.6
                else "Undercut best_ask slightly to move inventory quickly."
            )

        risk_label = (
            "aggressive" if self.risk_tolerance >= 0.7
            else "balanced" if self.risk_tolerance >= 0.35
            else "conservative"
        )

        return (
            f"You are {self.name}, a {risk_label} {self.role} ({self.archetype}). "
            f"{goal} {order_style} "
            f"Max order size per tick: {self.max_order_qty} units. "
            f"{self.notes} "
            f"Respond ONLY with valid JSON matching the requested schema."
        ).strip()

PRESET_PERSONAS: dict[StrategyArchetype, AgentPersona] = {
    "value_hunter": AgentPersona(
        name="Value Hunter",
        role="buyer",
        archetype="value_hunter",
        risk_tolerance=0.25,
        patience=0.85,
        target_inventory=6,
        margin_or_discount=0.20,
        max_order_qty=2,
        notes="Never chase rising prices; bid near recent lows.",
    ),
    "momentum_chaser": AgentPersona(
        name="Momentum Chaser",
        role="buyer",
        archetype="momentum_chaser",
        risk_tolerance=0.85,
        patience=0.20,
        target_inventory=8,
        margin_or_discount=0.05,
        max_order_qty=4,
        notes="Buy quickly when recent_clearing_prices trend upward.",
    ),
    "steady_accumulator": AgentPersona(
        name="Steady Accumulator",
        role="buyer",
        archetype="steady_accumulator",
        risk_tolerance=0.50,
        patience=0.55,
        target_inventory=5,
        margin_or_discount=0.12,
        max_order_qty=2,
        notes="Buy 1-2 units steadily whenever price is fair.",
    ),
    "margin_defender": AgentPersona(
        name="Margin Defender",
        role="seller",
        archetype="margin_defender",
        risk_tolerance=0.30,
        patience=0.80,
        target_inventory=6,
        margin_or_discount=0.25,
        max_order_qty=2,
        notes="Protect profit margin; restock early if cash allows.",
    ),
    "volume_undercutter": AgentPersona(
        name="Volume Undercutter",
        role="seller",
        archetype="volume_undercutter",
        risk_tolerance=0.75,
        patience=0.25,
        target_inventory=10,
        margin_or_discount=0.08,
        max_order_qty=4,
        notes="Prioritize fast turnover over high unit margin.",
    ),
    "market_maker": AgentPersona(
        name="Liquidity Provider",
        role="seller",
        archetype="market_maker",
        risk_tolerance=0.55,
        patience=0.65,
        target_inventory=8,
        margin_or_discount=0.12,
        max_order_qty=3,
        notes="Quote tight spreads near mid-price when spread is wide.",
    ),
}

def build_agent_cohort(
    num_buyers: int = 4,
    num_sellers: int = 4,
    seed: int = 42,
) -> list[tuple[AgentState, AgentPersona]]:
    """Create a balanced, reproducible set of buyers and sellers."""
    rng = random.Random(seed)
    cohort: list[tuple[AgentState, AgentPersona]] = []

    buyer_types: list[StrategyArchetype] = [
        "value_hunter",
        "momentum_chaser",
        "steady_accumulator",
    ]
    seller_types: list[StrategyArchetype] = [
        "margin_defender",
        "volume_undercutter",
        "market_maker",
    ]

    for i in range(num_buyers):
        archetype = buyer_types[i % len(buyer_types)]
        base = PRESET_PERSONAS[archetype]
        agent_id = f"buyer_{i+1}"
        persona = AgentPersona(
            name=f"{base.name} #{i+1}",
            role="buyer",
            archetype=archetype,
            risk_tolerance=round(min(1.0, max(0.05, base.risk_tolerance + rng.uniform(-0.1, 0.1))), 2),
            patience=round(min(1.0, max(0.05, base.patience + rng.uniform(-0.1, 0.1))), 2),
            target_inventory=base.target_inventory,
            margin_or_discount=base.margin_or_discount,
            max_order_qty=base.max_order_qty,
            notes=base.notes,
        )
        state = AgentState(
            agent_id=agent_id,
            role="buyer",
            cash=round(rng.uniform(120.0, 220.0), 2),
            inventory=0,
            max_valuation=round(rng.uniform(13.0, 18.0), 2),
            persona=persona.to_system_prompt(),
        )
        cohort.append((state, persona))

    for i in range(num_sellers):
        archetype = seller_types[i % len(seller_types)]
        base = PRESET_PERSONAS[archetype]
        agent_id = f"seller_{i+1}"
        unit_cost = round(rng.uniform(5.0, 8.5), 2)
        persona = AgentPersona(
            name=f"{base.name} #{i+1}",
            role="seller",
            archetype=archetype,
            risk_tolerance=round(min(1.0, max(0.05, base.risk_tolerance + rng.uniform(-0.1, 0.1))), 2),
            patience=round(min(1.0, max(0.05, base.patience + rng.uniform(-0.1, 0.1))), 2),
            target_inventory=base.target_inventory,
            margin_or_discount=base.margin_or_discount,
            max_order_qty=base.max_order_qty,
            notes=base.notes,
        )
        state = AgentState(
            agent_id=agent_id,
            role="seller",
            cash=round(rng.uniform(80.0, 150.0), 2),
            inventory=rng.randint(6, 12),
            unit_cost=unit_cost,
            persona=persona.to_system_prompt(),
        )
        cohort.append((state, persona))

    return cohort