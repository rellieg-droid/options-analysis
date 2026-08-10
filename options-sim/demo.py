"""Run: python demo.py

Prints the payoff of a protective put next to holding the stock alone,
so the cost and the benefit of the "insurance" are visible side by side.
No UI, no dependencies beyond numpy.
"""

import numpy as np

from options_sim.payoff import Leg, MULTIPLIER, Strategy, protective_put, spot_grid

STOCK_PRICE = 100.0
PUT_STRIKE = 90.0
PUT_PREMIUM = 3.0


def ascii_chart(strategy: Strategy, grid: np.ndarray, width: int = 60, height: int = 15) -> str:
    """Crude but readable payoff curve for the terminal."""
    xs = np.linspace(grid[0], grid[-1], width)
    ys = strategy.payoff(xs)
    lo, hi = ys.min(), ys.max()
    span = hi - lo or 1.0
    rows = []
    for r in range(height, -1, -1):
        level = lo + span * r / height
        line = "".join("#" if y >= level else " " for y in ys)
        marker = "-" if abs(level) < span / (2 * height) else " "
        rows.append(f"{level:9,.0f} |{line.replace(' ', marker) if marker == '-' else line}")
    rows.append(" " * 10 + "+" + "-" * width)
    rows.append(" " * 11 + f"{xs[0]:.0f}".ljust(width // 2) + f"{xs[-1]:.0f}".rjust(width // 2))
    return "\n".join(rows)


def main() -> None:
    grid = spot_grid(STOCK_PRICE, span=0.4)

    stock_only = Strategy(
        "Stock only",
        [Leg("stock", "long", price=STOCK_PRICE, quantity=100)],
    )
    insured = protective_put(STOCK_PRICE, PUT_STRIKE, PUT_PREMIUM)

    print(f"\n{'':<12}{'Stock only':>14}{'Protective put':>18}")
    print("-" * 44)
    for price in [60, 80, 90, 100, 110, 130]:
        print(
            f"stock @ {price:<5}{stock_only.payoff(price):>14,.0f}"
            f"{insured.payoff(price):>18,.0f}"
        )

    for strategy in (stock_only, insured):
        s = strategy.summary(grid)
        print(
            f"\n{s['name']}: "
            f"max loss {s['max_loss']:,.0f} | "
            f"max profit {s['max_profit']:,.0f} | "
            f"breakeven {s['breakevens']}"
        )

    print(f"\nInsurance cost: {PUT_PREMIUM * MULTIPLIER:,.0f} "
          f"({PUT_PREMIUM / STOCK_PRICE:.1%} of position value)")
    print(f"\n{insured.name} payoff:\n")
    print(ascii_chart(insured, grid))


if __name__ == "__main__":
    main()
