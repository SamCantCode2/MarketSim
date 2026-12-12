from __future__ import annotations

from dataclasses import dataclass, field
import heapq
from typing import Literal

Side = Literal["buy", "sell"]
OrderType = Literal["limit", "market"]


@dataclass
class Order:
    order_id: str
    agent_id: str
    side: Side
    order_type: OrderType
    quantity: int
    price: float | None = None    # limits orders, None otherwise
    tick_created: int = 0
    seq: int = 0                  # tie-breakers in FIFO, monotonic increase


@dataclass
class Fill:
    buyer_id: str
    seller_id: str
    price: float
    quantity: int
    buy_order_id: str
    sell_order_id: str


@dataclass
class OrderBook:
    """Price-time priority (FIFO at equal price) limit/market order book."""
    _seq: int = 0
    bids: list[tuple[float, int, Order]] = field(default_factory=list)  # (-price, seq, order)
    asks: list[tuple[float, int, Order]] = field(default_factory=list)  # (+price, seq, order)

    def next_seq(self) -> int:
        self._seq += 1
        return self._seq

    def best_bid(self) -> float | None:
        while self.bids and self.bids[0][2].quantity <= 0:
            heapq.heappop(self.bids)
        return -self.bids[0][0] if self.bids else None

    def best_ask(self) -> float | None:
        while self.asks and self.asks[0][2].quantity <= 0:
            heapq.heappop(self.asks)
        return self.asks[0][0] if self.asks else None

    def spread(self) -> float | None:
        bid, ask = self.best_bid(), self.best_ask()
        if bid is None or ask is None:
            return None
        return round(ask - bid, 4)

    def depth_summary(self, levels: int = 3) -> dict:
        """Compact book summary for SLM agent prompts."""
        top_bids = sorted(
            ((o.price, o.quantity) for _, _, o in self.bids if o.quantity > 0 and o.price is not None),
            key=lambda x: -x[0],
        )[:levels]
        top_asks = sorted(
            ((o.price, o.quantity) for _, _, o in self.asks if o.quantity > 0 and o.price is not None),
            key=lambda x: x[0],
        )[:levels]
        return {
            "best_bid": self.best_bid(),
            "best_ask": self.best_ask(),
            "spread": self.spread(),
            "top_bids": [{"price": round(p, 2), "qty": q} for p, q in top_bids],
            "top_asks": [{"price": round(p, 2), "qty": q} for p, q in top_asks],
        }

def match_order(book: OrderBook, incoming: Order) -> list[Fill]:
    """Match an incoming order against the book and return generated fills."""
    fills: list[Fill] = []
    if incoming.quantity <= 0:
        return fills

    if incoming.order_type == "limit" and incoming.price is None:
        raise ValueError("Limit order requires a price")

    if incoming.side == "buy":
        while incoming.quantity > 0 and book.asks:
            neg_ask_price, _, resting = book.asks[0]
            if resting.quantity <= 0:
                heapq.heappop(book.asks)
                continue

            ask_price = -neg_ask_price
            if incoming.order_type == "limit" and incoming.price is not None and ask_price > incoming.price:
                break

            traded_qty = min(incoming.quantity, resting.quantity)
            fills.append(
                Fill(
                    buyer_id=incoming.agent_id,
                    seller_id=resting.agent_id,
                    price=ask_price,
                    quantity=traded_qty,
                    buy_order_id=incoming.order_id,
                    sell_order_id=resting.order_id,
                )
            )
            incoming.quantity -= traded_qty
            resting.quantity -= traded_qty

            if resting.quantity == 0:
                heapq.heappop(book.asks)

        if incoming.quantity > 0 and incoming.order_type == "limit" and incoming.price is not None:
            heapq.heappush(
                book.bids,
                (-incoming.price, incoming.seq, incoming),
            )

    elif incoming.side == "sell":
        while incoming.quantity > 0 and book.bids:
            neg_bid_price, _, resting = book.bids[0]
            if resting.quantity <= 0:
                heapq.heappop(book.bids)
                continue

            bid_price = -neg_bid_price
            if incoming.order_type == "limit" and incoming.price is not None and bid_price < incoming.price:
                break

            traded_qty = min(incoming.quantity, resting.quantity)
            fills.append(
                Fill(
                    buyer_id=resting.agent_id,
                    seller_id=incoming.agent_id,
                    price=bid_price,
                    quantity=traded_qty,
                    buy_order_id=resting.order_id,
                    sell_order_id=incoming.order_id,
                )
            )
            incoming.quantity -= traded_qty
            resting.quantity -= traded_qty

            if resting.quantity == 0:
                heapq.heappop(book.bids)

        if incoming.quantity > 0 and incoming.order_type == "limit" and incoming.price is not None:
            heapq.heappush(
                book.asks,
                (incoming.price, incoming.seq, incoming),
            )

    return fills

def settle_fills(world, fills: list[Fill]) -> None:
    """Apply fills to world cash, inventory, fees, and trade history."""
    for fill in fills:
        buyer = world.agents[fill.buyer_id]
        seller = world.agents[fill.seller_id]

        gross = fill.price * fill.quantity
        fee = gross * world.fee_rate
        total_buyer_cost = gross + fee

        # Guard against stale resting orders if cash or stock changed
        actual_qty = min(
            fill.quantity,
            seller.inventory,
            int(buyer.cash // max(fill.price * (1.0 + world.fee_rate), 1e-9)),
        )
        if actual_qty <= 0:
            continue

        actual_gross = fill.price * actual_qty
        actual_fee = actual_gross * world.fee_rate
        actual_cost = actual_gross + actual_fee

        buyer.cash -= actual_cost
        buyer.inventory += actual_qty

        seller.inventory -= actual_qty
        seller.cash += actual_gross

        world.treasury += actual_fee
        world.price_history.append(fill.price)
        world.trades.append(
            {
                "tick": world.tick,
                "buyer_id": buyer.agent_id,
                "seller_id": seller.agent_id,
                "price": fill.price,
                "quantity": actual_qty,
            }
        )