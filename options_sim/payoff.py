"""Payoff engine: what a position is worth at expiry, for any stock price.

This is the foundation of the whole simulator. Everything else (real prices,
Black-Scholes, charts) plugs into these functions.

Conventions:
- All prices are per share.
- `quantity` is number of contracts for options, number of shares for stock.
- One option contract = `MULTIPLIER` shares (100 in US markets).
- Payoff is total money, in currency, not per share.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Sequence

import numpy as np

MULTIPLIER = 100

Kind = Literal["call", "put", "stock"]
Side = Literal["long", "short"]


@dataclass(frozen=True)
class Leg:
    """One building block of a strategy: an option or a stock holding."""

    kind: Kind
    side: Side
    price: float           # premium paid/received per share, or stock entry price
    strike: float | None = None   # required for options, ignored for stock
    quantity: int = 1

    def __post_init__(self) -> None:
        if self.kind in ("call", "put") and self.strike is None:
            raise ValueError(f"{self.kind} leg needs a strike")
        if self.quantity <= 0:
            raise ValueError("quantity must be positive; use side='short' to sell")
        if self.price < 0:
            raise ValueError("price cannot be negative")

    @property
    def shares(self) -> int:
        """How many shares this leg controls."""
        return self.quantity * (1 if self.kind == "stock" else MULTIPLIER)

    def intrinsic(self, spot: np.ndarray) -> np.ndarray:
        """Value of the leg itself at expiry, per share, ignoring what it cost."""
        if self.kind == "call":
            return np.maximum(spot - self.strike, 0.0)
        if self.kind == "put":
            return np.maximum(self.strike - spot, 0.0)
        return spot  # stock is simply worth its market price

    def payoff(self, spot: np.ndarray | float) -> np.ndarray:
        """Profit/loss of this leg at expiry, total currency."""
        spot = np.asarray(spot, dtype=float)
        per_share = self.intrinsic(spot) - self.price
        if self.side == "short":
            per_share = -per_share
        return per_share * self.shares

    def cost(self) -> float:
        """Cash out at entry. Negative means cash received (credit)."""
        sign = 1 if self.side == "long" else -1
        return sign * self.price * self.shares


@dataclass
class Strategy:
    """A named bundle of legs, e.g. a protective put."""

    name: str
    legs: Sequence[Leg]

    def payoff(self, spot: np.ndarray | float) -> np.ndarray:
        spot = np.asarray(spot, dtype=float)
        return sum(leg.payoff(spot) for leg in self.legs)

    def net_cost(self) -> float:
        return sum(leg.cost() for leg in self.legs)

    def breakevens(self, spot_grid: np.ndarray) -> list[float]:
        """Stock prices where profit crosses zero, found numerically.

        Works for any combination of legs, including ones with no closed-form
        answer. Precision depends on how fine `spot_grid` is.
        """
        pnl = self.payoff(spot_grid)
        crossings: list[float] = []
        for i in range(len(pnl) - 1):
            a, b = pnl[i], pnl[i + 1]
            if a == 0.0:
                crossings.append(float(spot_grid[i]))
            elif a * b < 0:  # sign flip between the two points
                t = a / (a - b)  # linear interpolation
                crossings.append(float(spot_grid[i] + t * (spot_grid[i + 1] - spot_grid[i])))
        return crossings

    def summary(self, spot_grid: np.ndarray) -> dict:
        pnl = self.payoff(spot_grid)
        return {
            "name": self.name,
            "net_cost": self.net_cost(),
            "max_profit": float(pnl.max()),
            "max_loss": float(pnl.min()),
            "breakevens": [round(b, 2) for b in self.breakevens(spot_grid)],
        }


def spot_grid(center: float, span: float = 0.5, points: int = 2001) -> np.ndarray:
    """Price range around `center`, e.g. 50% below to 50% above."""
    return np.linspace(center * (1 - span), center * (1 + span), points)


# --- Ready-made strategies, the ones worth understanding first -----------------

def protective_put(stock_price: float, strike: float, premium: float, contracts: int = 1) -> Strategy:
    """Own the stock, buy a put as insurance. The classic 'insurance' framing."""
    return Strategy(
        name=f"Protective put {strike}",
        legs=[
            Leg("stock", "long", price=stock_price, quantity=contracts * MULTIPLIER),
            Leg("put", "long", price=premium, strike=strike, quantity=contracts),
        ],
    )


def cash_secured_put(strike: float, premium: float, contracts: int = 1) -> Strategy:
    """Sell a put and hold cash to cover assignment. You are the insurer here.

    Max gain is the premium. Max loss is (strike - premium) x shares, if the
    stock goes to zero.
    """
    return Strategy(
        name=f"Cash-secured put {strike}",
        legs=[Leg("put", "short", price=premium, strike=strike, quantity=contracts)],
    )


def covered_call(stock_price: float, strike: float, premium: float, contracts: int = 1) -> Strategy:
    """Own the stock, sell a call. You get paid now, capped upside later."""
    return Strategy(
        name=f"Covered call {strike}",
        legs=[
            Leg("stock", "long", price=stock_price, quantity=contracts * MULTIPLIER),
            Leg("call", "short", price=premium, strike=strike, quantity=contracts),
        ],
    )


def collar(
    stock_price: float,
    put_strike: float,
    put_premium: float,
    call_strike: float,
    call_premium: float,
    contracts: int = 1,
) -> Strategy:
    """Protective put funded by selling a call. Floor and ceiling on the outcome."""
    return Strategy(
        name=f"Collar {put_strike}/{call_strike}",
        legs=[
            Leg("stock", "long", price=stock_price, quantity=contracts * MULTIPLIER),
            Leg("put", "long", price=put_premium, strike=put_strike, quantity=contracts),
            Leg("call", "short", price=call_premium, strike=call_strike, quantity=contracts),
        ],
    )
