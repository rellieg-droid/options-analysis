"""Economics of selling a put: what you actually earn, and what you actually risk.

The payoff engine tells you profit at any stock price. This module answers the
questions that decide whether the trade is worth doing at all:
- What return does the premium represent on the cash it locks up?
- What do commissions eat?
- What happens in the bad scenario, and how bad is bad?
"""

from __future__ import annotations

from dataclasses import dataclass

from .payoff import MULTIPLIER, cash_secured_put


@dataclass
class ShortPutTrade:
    """A single cash-secured put, priced the way it would actually fill."""

    ticker: str
    spot: float               # current stock price
    strike: float
    bid: float                # what you receive when selling, per share
    days_to_expiry: int
    contracts: int = 1
    commission_per_contract: float = 7.5

    @property
    def gross_premium(self) -> float:
        return self.bid * MULTIPLIER * self.contracts

    @property
    def commission(self) -> float:
        return self.commission_per_contract * self.contracts

    @property
    def net_premium(self) -> float:
        """What lands in your account after fees."""
        return self.gross_premium - self.commission

    @property
    def collateral(self) -> float:
        """Cash locked up until expiry, so you can buy if assigned."""
        return self.strike * MULTIPLIER * self.contracts

    @property
    def breakeven(self) -> float:
        """Below this stock price the trade starts losing money."""
        return self.strike - self.bid

    @property
    def max_loss(self) -> float:
        """If the stock goes to zero. The number people forget to look at."""
        return -(self.collateral - self.net_premium)

    @property
    def return_on_collateral(self) -> float:
        return self.net_premium / self.collateral

    @property
    def annualized_return(self) -> float:
        """Assumes you repeat the same trade all year. Compounding ignored."""
        return self.return_on_collateral * (365 / self.days_to_expiry)

    @property
    def cushion(self) -> float:
        """How far the stock can fall before the strike is touched."""
        return (self.spot - self.strike) / self.spot

    def profit_at(self, stock_price: float) -> float:
        """Profit at expiry for a given stock price, commissions included."""
        raw = cash_secured_put(self.strike, self.bid, self.contracts).payoff(stock_price)
        return float(raw) - self.commission

    def risk_reward(self) -> float:
        """How many times bigger the worst case is than the best case."""
        return abs(self.max_loss) / self.net_premium

    def report(self) -> str:
        lines = [
            f"SELL {self.contracts}x {self.ticker} {self.strike} PUT, "
            f"{self.days_to_expiry} days to expiry",
            f"  stock now          {self.spot:>12,.2f}",
            f"  cushion to strike  {self.cushion:>11.1%}",
            "",
            f"  premium received   {self.gross_premium:>12,.2f}",
            f"  commission        -{self.commission:>12,.2f}"
            f"   ({self.commission / self.gross_premium:.1%} of premium)",
            f"  net premium        {self.net_premium:>12,.2f}",
            "",
            f"  collateral locked  {self.collateral:>12,.2f}",
            f"  return on cash     {self.return_on_collateral:>11.2%}  "
            f"over {self.days_to_expiry} days",
            f"  annualized         {self.annualized_return:>11.2%}  if repeated all year",
            "",
            f"  breakeven          {self.breakeven:>12,.2f}",
            f"  max profit         {self.net_premium:>12,.2f}",
            f"  max loss           {self.max_loss:>12,.2f}   (stock to zero)",
            f"  risk / reward      {self.risk_reward():>11,.0f}x",
        ]
        return "\n".join(lines)

    def scenarios(self, prices: list[float]) -> str:
        rows = [f"{'stock at expiry':>16}{'profit':>12}{'on collateral':>16}"]
        rows.append("-" * 44)
        for p in prices:
            profit = self.profit_at(p)
            rows.append(f"{p:>16,.0f}{profit:>12,.0f}{profit / self.collateral:>15.1%}")
        return "\n".join(rows)


def breakeven_win_rate(trade: ShortPutTrade, loss_if_assigned: float) -> float:
    """How often the trade must win to break even, given a typical loss size.

    `loss_if_assigned` is the average loss in the bad scenario, as a positive
    number. Selling far-out-of-the-money puts needs a very high win rate,
    because the wins are tiny and the losses are not.
    """
    if loss_if_assigned <= 0:
        raise ValueError("loss_if_assigned must be positive")
    return loss_if_assigned / (loss_if_assigned + trade.net_premium)
