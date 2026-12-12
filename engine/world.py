from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

Role = Literal["buyer", "seller"]
ActionType = Literal["buy", "set_price", "restock", "hold"]

@dataclass
class AgentState:
    agent_id: str
    role: Role
    cash: float
    inventory: int
    unit_cost: float = 0.0      # cost to acquire/produce 1 unit
    max_valuation: float = 0.0  # max willingness to pay per unit
    persona: str = ""

@dataclass
class Listing:
    seller_id: str
    price: float
    quantity: int


@dataclass
class TradeRecord:
    tick: int
    buyer_id: str
    seller_id: str
    price: float
    quantity: int

@dataclass
class MarketEvent:
    tick: int
    event_type: str
    description: str

@dataclass
class MarketplaceWorld:
    tick: int = 0
    fee_rate: float = 0.02  # 2% marketplace fee on trade value
    treasury: float = 0.0
    agents: dict[str, AgentState] = field(default_factory=dict)
    listings: dict[str, Listing] = field(default_factory=dict)  # seller_id, item
    trades: list[TradeRecord] = field(default_factory=list)
    events: list[MarketEvent] = field(default_factory=list)
    price_history: list[float] = field(default_factory=list)

    def register_agent(self, agent: AgentState, initial_price: float = 10.0) -> None:
        self.agents[agent.agent_id] = agent
        if agent.role == "seller":
            self.listings[agent.agent_id] = Listing(
                seller_id=agent.agent_id,
                price=initial_price,
                quantity=agent.inventory,
            )

    def sync_listings(self) -> None:
        """Keep active listings aligned with seller inventory."""
        for agent_id, agent in self.agents.items():
            if agent.role == "seller":
                listing = self.listings.get(agent_id)
                if listing is None:
                    self.listings[agent_id] = Listing(
                        seller_id=agent_id,
                        price=max(agent.unit_cost * 1.2, 1.0),
                        quantity=agent.inventory,
                    )
                else:
                    listing.quantity = max(0, min(listing.quantity, agent.inventory))

    def snapshot_for_agent(self, agent_id: str, lookback: int = 5) -> dict:
        """Compact, token-light view for SLM prompts."""
        agent = self.agents[agent_id]
        recent_prices = self.price_history[-lookback:]
        active_offers = [
            {"seller_id": l.seller_id, "price": round(l.price, 2), "qty": l.quantity}
            for l in self.listings.values()
            if l.quantity > 0
        ]
        return {
            "tick": self.tick,
            "you": {
                "id": agent.agent_id,
                "role": agent.role,
                "cash": round(agent.cash, 2),
                "inventory": agent.inventory,
                "unit_cost": round(agent.unit_cost, 2),
                "max_valuation": round(agent.max_valuation, 2),
            },
            "recent_clearing_prices": [round(p, 2) for p in recent_prices],
            "active_offers": active_offers,
        }

    def apply_action(self, agent_id: str, action: dict) -> tuple[bool, str]:
        """Validate and execute one structured action. Returns (ok, reason)."""
        agent = self.agents.get(agent_id)
        if agent is None:
            return False, "unknown_agent"

        kind = action.get("action")
        if kind == "hold":
            return True, "hold"

        if kind == "set_price" and agent.role == "seller":
            price = float(action.get("price", -1))
            if price <= 0 or price > 1_000_000:
                return False, "invalid_price"
            self.sync_listings()
            self.listings[agent_id].price = price
            return True, f"price_set:{price:.2f}"

        if kind == "restock" and agent.role == "seller":
            qty = int(action.get("qty", 0))
            if qty <= 0:
                return False, "invalid_qty"
            total_cost = qty * agent.unit_cost
            if agent.cash < total_cost:
                return False, "insufficient_cash_for_restock"
            agent.cash -= total_cost
            agent.inventory += qty
            self.sync_listings()
            return True, f"restocked:{qty}"

        if kind == "buy" and agent.role == "buyer":
            seller_id = action.get("seller_id")
            qty = int(action.get("qty", 0))
            listing = self.listings.get(seller_id)
            seller = self.agents.get(seller_id)

            if listing is None or seller is None:
                return False, "unknown_seller"
            if qty <= 0 or qty > listing.quantity or qty > seller.inventory:
                return False, "insufficient_seller_stock"

            gross = qty * listing.price
            fee = gross * self.fee_rate
            total_buyer_cost = gross + fee

            if agent.cash < total_buyer_cost:
                return False, "insufficient_buyer_cash"

            # Atomic settlement
            agent.cash -= total_buyer_cost
            agent.inventory += qty

            seller.inventory -= qty
            seller.cash += gross
            listing.quantity -= qty

            self.treasury += fee
            self.trades.append(
                TradeRecord(
                    tick=self.tick,
                    buyer_id=agent.agent_id,
                    seller_id=seller.agent_id,
                    price=listing.price,
                    quantity=qty,
                )
            )
            self.price_history.append(listing.price)
            return True, f"bought:{qty}@{listing.price:.2f}"

        return False, "disallowed_or_unknown_action"

    def step(self, actions: dict[str, dict], shock_fn=None) -> list[TradeRecord]:
        """Advance one tick: apply shocks, process actions, record tick trades."""
        self.tick += 1
        tick_start_idx = len(self.trades)
        self.sync_listings()

        if shock_fn is not None:
            shock_fn(self)

        # Shuffle or rotate order so early agents don't always get first pick
        agent_ids = list(actions.keys())
        offset = self.tick % max(1, len(agent_ids))
        ordered_ids = agent_ids[offset:] + agent_ids[:offset]

        for aid in ordered_ids:
            self.apply_action(aid, actions[aid])

        self.sync_listings()
        return self.trades[tick_start_idx:]

def supply_shock(world: MarketplaceWorld) -> None:
    if world.tick == 10:
        for agent in world.agents.values():
            if agent.role == "seller":
                agent.unit_cost *= 1.35
        world.events.append(
            MarketEvent(tick=world.tick, event_type="supply_shock", description="Unit costs +35%")
        )


def total_system_cash(world: MarketplaceWorld) -> float:
    """restocking pays outside suppliers, so check invariant on closed loops
    can also track external_inflows / external_outflows explicitly."""
    return sum(a.cash for a in world.agents.values()) + world.treasury


if __name__ == "__main__":
    world = MarketplaceWorld()
    world.register_agent(AgentState("s1", "seller", cash=100.0, inventory=10, unit_cost=5.0), initial_price=9.0)
    world.register_agent(AgentState("b1", "buyer", cash=120.0, inventory=0, max_valuation=14.0))

    for _ in range(5):
        obs_b = world.snapshot_for_agent("b1")
        obs_s = world.snapshot_for_agent("s1")
        demo_actions = {
            "s1": {"action": "set_price", "price": 8.5 if world.tick > 2 else 9.0},
            "b1": {"action": "buy", "seller_id": "s1", "qty": 1} if obs_b["active_offers"] else {"action": "hold"},
        }
        world.step(demo_actions, shock_fn=supply_shock)

    print("Trades:", world.trades)
    print("Treasury:", round(world.treasury, 2))