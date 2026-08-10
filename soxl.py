"""
soxl.py - selling puts, in one file.

Run it:              python soxl.py
Run the tests:       python soxl.py test

No installs needed. No numpy, no pytest, no folders.
Change the numbers in the TRADE block near the bottom and run again.
"""

MULTIPLIER = 100  # one option contract controls 100 shares


# ---------------------------------------------------------------------------
# The math
# ---------------------------------------------------------------------------

def put_value(stock_price, strike):
    """What a put is worth at expiry, per share. Zero above the strike."""
    return max(strike - stock_price, 0.0)


def call_value(stock_price, strike):
    """What a call is worth at expiry, per share. Zero below the strike."""
    return max(stock_price - strike, 0.0)


class ShortPut:
    """Selling a put and holding cash to cover assignment.

    You are the insurance company: paid up front, on the hook if it falls.
    """

    def __init__(self, ticker, spot, strike, bid, days, contracts=1, commission=7.5):
        self.ticker = ticker
        self.spot = spot            # stock price today
        self.strike = strike        # price you may be forced to buy at
        self.bid = bid              # premium per share you RECEIVE (not last price)
        self.days = days            # days until expiry
        self.contracts = contracts
        self.commission = commission * contracts

    @property
    def shares(self):
        return self.contracts * MULTIPLIER

    @property
    def gross_premium(self):
        return self.bid * self.shares

    @property
    def net_premium(self):
        return self.gross_premium - self.commission

    @property
    def collateral(self):
        """Cash locked until expiry. Strike times shares, NOT premium times shares."""
        return self.strike * self.shares

    @property
    def breakeven(self):
        return self.strike - self.bid

    @property
    def max_loss(self):
        """Stock goes to zero. The number nobody wants to look at."""
        return -(self.collateral - self.net_premium)

    @property
    def cushion(self):
        """How far the stock can fall before the strike is touched."""
        return (self.spot - self.strike) / self.spot

    @property
    def return_on_collateral(self):
        return self.net_premium / self.collateral

    @property
    def annualized(self):
        return self.return_on_collateral * (365 / self.days)

    @property
    def risk_reward(self):
        return abs(self.max_loss) / self.net_premium

    def profit_at(self, stock_price):
        """Profit at expiry for a given stock price, commission included."""
        return self.net_premium - put_value(stock_price, self.strike) * self.shares

    def required_win_rate(self, bad_month_loss):
        """How often you must win just to break even, given a typical bad month."""
        return bad_month_loss / (bad_month_loss + self.net_premium)


# ---------------------------------------------------------------------------
# Printing
# ---------------------------------------------------------------------------

def report(t):
    print()
    print("=" * 54)
    print(f"SELL {t.contracts}x {t.ticker} {t.strike} PUT, {t.days} days to expiry")
    print()
    print(f"  stock now          {t.spot:>12,.2f}")
    print(f"  cushion to strike  {t.cushion:>11.1%}")
    print()
    print(f"  premium received   {t.gross_premium:>12,.2f}")
    print(f"  commission        -{t.commission:>12,.2f}   "
          f"({t.commission / t.gross_premium:.1%} of premium)")
    print(f"  net premium        {t.net_premium:>12,.2f}")
    print()
    print(f"  collateral locked  {t.collateral:>12,.2f}")
    print(f"  return on cash     {t.return_on_collateral:>11.2%}   over {t.days} days")
    print(f"  annualized         {t.annualized:>11.2%}   if repeated all year")
    print()
    print(f"  breakeven          {t.breakeven:>12,.2f}")
    print(f"  max profit         {t.net_premium:>12,.2f}")
    print(f"  max loss           {t.max_loss:>12,.2f}   (stock to zero)")
    print(f"  risk / reward      {t.risk_reward:>11,.0f}x")


def scenarios(t, prices):
    print()
    print("  what happens at expiry:")
    print()
    print(f"  {'stock':>10}{'profit':>12}{'on cash':>12}")
    print("  " + "-" * 34)
    for p in prices:
        profit = t.profit_at(p)
        print(f"  {p:>10,.0f}{profit:>12,.0f}{profit / t.collateral:>11.1%}")


def chart(t, low, high, width=52, height=14):
    """Payoff curve, drawn with hashes. Crude, but you can see the shape."""
    xs = [low + (high - low) * i / (width - 1) for i in range(width)]
    ys = [t.profit_at(x) for x in xs]
    lo, hi = min(ys), max(ys)
    span = (hi - lo) or 1.0
    print()
    print("  payoff curve:")
    print()
    for r in range(height, -1, -1):
        level = lo + span * r / height
        row = "".join("#" if y >= level else " " for y in ys)
        print(f"  {level:>9,.0f} |{row}")
    print("  " + " " * 10 + "+" + "-" * width)
    print("  " + " " * 11 + f"{low:.0f}".ljust(width // 2) + f"{high:.0f}".rjust(width // 2))


def win_rate_table(t):
    print()
    print("  how often you need to be right:")
    print()
    for bad in (500, 1000, 2000, 4000):
        print(f"    a bad month costing {bad:>6,.0f}  ->  "
              f"need to win {t.required_win_rate(bad):.1%} of the time")


# ---------------------------------------------------------------------------
# Tests. Run with: python soxl.py test
# ---------------------------------------------------------------------------

def run_tests():
    checks = 0

    def check(label, got, want, tol=0.01):
        nonlocal checks
        assert abs(got - want) < tol, f"FAIL {label}: got {got}, expected {want}"
        checks += 1

    t = ShortPut("SOXL", spot=135, strike=49, bid=0.80, days=39)

    check("premium is bid x 100", t.gross_premium, 80.0)
    check("commission comes off", t.net_premium, 72.5)
    check("collateral is strike x 100", t.collateral, 4900.0)
    check("breakeven sits below strike", t.breakeven, 48.20)
    check("max loss if stock hits zero", t.max_loss, -4827.5)
    check("risk vs reward", t.risk_reward, 66.59, tol=0.05)
    check("profit capped above strike", t.profit_at(135), 72.5)
    check("profit capped at the strike", t.profit_at(49), 72.5)
    check("assignment hurts", t.profit_at(40), -827.5)
    check("return on cash", t.return_on_collateral, 0.0148, tol=0.0002)
    check("annualized", t.annualized, 0.1385, tol=0.002)
    check("cushion to strike", t.cushion, 0.637, tol=0.001)

    check("put worthless above strike", put_value(60, 49), 0.0)
    check("put has value below strike", put_value(40, 49), 9.0)
    check("call worthless below strike", call_value(40, 49), 0.0)
    check("call has value above strike", call_value(60, 49), 11.0)

    bigger = t.required_win_rate(2000)
    smaller = t.required_win_rate(500)
    assert bigger > smaller, "FAIL: bigger losses must demand a higher win rate"
    checks += 1

    three = ShortPut("SOXL", 135, 49, 0.80, 39, contracts=3)
    check("three contracts, three times the collateral", three.collateral, 14700.0)
    check("three contracts, three times the commission", three.commission, 22.5)

    print(f"\n  {checks} checks passed\n")


# ---------------------------------------------------------------------------
# TRADE - change these numbers and run again
# ---------------------------------------------------------------------------

TRADE = ShortPut(
    ticker="SOXL",
    spot=135.0,      # stock price today
    strike=49.0,     # from SOXL260918P00049000
    bid=0.80,        # the BID, what you receive. not the last price
    days=39,         # 10 Aug to 18 Sep 2026
    contracts=1,
    commission=7.5,  # per contract
)


def main():
    report(TRADE)
    scenarios(TRADE, [135, 80, 60, 49, 45, 40, 30, 20])
    chart(TRADE, low=20, high=80)
    win_rate_table(TRADE)
    print()


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1 and sys.argv[1] == "test":
        run_tests()
    else:
        main()
