"""
backtest.py - did this strategy actually work on SOXL?

Run it:          py backtest.py
Run the tests:   py backtest.py test

The question: you sell a put 64% below the price, 39 days out, over and over.
Yahoo says 95% chance it expires worthless. Is that what really happened?

Method: walk through every trading day of the last 3 years. At each day,
pretend you sold a put with the same cushion and the same premium you are
being offered today. Look at where the stock actually was 39 days later.
Count how often you were fine, and how bad it got when you were not.
"""

from datetime import datetime

# ---- your trade, expressed as ratios so it applies at any price level -------

TICKER = "SOXL"
CUSHION = 0.637          # strike sits 63.7% below the stock price (135 -> 49)
HOLDING_DAYS = 27        # 39 calendar days is about 27 trading days
PREMIUM_PCT = 0.0148     # net premium as a share of collateral: 72.50 / 4,900
YEARS = 7


# ---------------------------------------------------------------------------
# The backtest itself. Pure math, no network, so it can be tested.
# ---------------------------------------------------------------------------

def trade_result(entry_price, exit_price, cushion, premium_pct):
    """Return for one trade, as a fraction of the collateral.

    Above the strike you keep the premium and nothing more.
    Below it, every dollar the stock is under the strike comes out of you.
    """
    strike = entry_price * (1 - cushion)
    if exit_price >= strike:
        return premium_pct, strike, False
    shortfall = (strike - exit_price) / strike
    return premium_pct - shortfall, strike, True


def backtest(closes, dates, cushion, holding_days, premium_pct):
    """Every possible entry day, held to expiry. Windows overlap on purpose:
    we want the frequency of bad outcomes, not one particular sequence.
    """
    results = []
    for i in range(len(closes) - holding_days):
        entry, exit_ = closes[i], closes[i + holding_days]
        ret, strike, assigned = trade_result(entry, exit_, cushion, premium_pct)
        results.append({
            "date": dates[i],
            "entry": entry,
            "strike": strike,
            "exit": exit_,
            "return": ret,
            "assigned": assigned,
            "drawdown": (exit_ - entry) / entry,
        })
    return results


def summarize(results):
    n = len(results)
    if n == 0:
        return None
    losses = [r for r in results if r["assigned"]]
    returns = [r["return"] for r in results]
    worst_move = min(r["drawdown"] for r in results)
    return {
        "trades": n,
        "assigned": len(losses),
        "win_rate": (n - len(losses)) / n,
        "avg_return": sum(returns) / n,
        "worst_trade": min(returns),
        "worst_move": worst_move,
        "worst_cases": sorted(losses, key=lambda r: r["return"])[:5],
    }


def sequential_equity(results, holding_days):
    """One trade at a time, no overlap, profits compounding.

    Closer to what you would actually experience over three years.
    """
    equity = 1.0
    i = 0
    path = []
    while i < len(results):
        equity *= (1 + results[i]["return"])
        path.append((results[i]["date"], equity))
        i += holding_days
    return equity, path


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def load_closes(ticker, years):
    """Daily closing prices from Yahoo. Returns (dates, closes)."""
    import yfinance as yf

    hist = yf.Ticker(ticker).history(period=f"{years}y")
    if hist is None or len(hist) == 0:
        raise RuntimeError(
            f"No data came back for {ticker}. Check the ticker and your connection."
        )
    dates = [d.strftime("%Y-%m-%d") for d in hist.index]
    closes = [float(c) for c in hist["Close"]]
    return dates, closes


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------

def report(s, closes, dates):
    theoretical = 0.95
    print()
    print("=" * 60)
    print(f"{TICKER}, last {YEARS} years")
    print(f"  {len(closes)} trading days, {dates[0]} to {dates[-1]}")
    print(f"  price range      {min(closes):>8,.2f}  to  {max(closes):>8,.2f}")
    print()
    print(f"STRATEGY: sell a put {CUSHION:.1%} below the price, "
          f"hold {HOLDING_DAYS} trading days")
    print(f"  premium kept     {PREMIUM_PCT:>8.2%} of collateral per trade")
    print()
    print(f"  trades tested    {s['trades']:>8,}")
    print(f"  assigned         {s['assigned']:>8,}   "
          f"({s['assigned'] / s['trades']:.1%} of the time)")
    print(f"  win rate         {s['win_rate']:>8.1%}   "
          f"vs {theoretical:.0%} implied by the option chain")
    print()
    print(f"  average trade    {s['avg_return']:>8.2%} of collateral")
    print(f"  worst trade      {s['worst_trade']:>8.2%} of collateral")
    print(f"  worst 39-day move{s['worst_move']:>8.1%} in the stock")

    if s["worst_cases"]:
        print()
        print("  the trades that hurt:")
        print()
        print(f"  {'entered':>12}{'price':>9}{'strike':>9}{'ended at':>10}{'result':>10}")
        print("  " + "-" * 50)
        for r in s["worst_cases"]:
            print(f"  {r['date']:>12}{r['entry']:>9,.1f}{r['strike']:>9,.1f}"
                  f"{r['exit']:>10,.1f}{r['return']:>10.1%}")
    else:
        print()
        print("  no trade was ever assigned in this period")


def verdict(s, equity, years):
    print()
    print("=" * 60)
    print("WHAT THIS MEANS")
    print()
    annual = equity ** (1 / years) - 1
    print(f"  rolling one trade at a time for {years} years turned "
          f"1.00 into {equity:.2f}")
    print(f"  that is {annual:.1%} a year, before tax")
    print()
    if s["assigned"] == 0:
        print("  the strategy was never assigned in this window.")
        print("  that is not proof it is safe. it means the crash that would")
        print("  break it did not happen in these three years. look at the")
        print("  worst 39-day move above and ask what a worse one would cost.")
    else:
        print(f"  it broke {s['assigned']} times out of {s['trades']}.")
        print(f"  the worst single trade lost {abs(s['worst_trade']):.1%} of the")
        print(f"  collateral, which is {abs(s['worst_trade']) / PREMIUM_PCT:.0f} "
              f"good trades wiped out by one bad one.")
    print()


# ---------------------------------------------------------------------------
# Tests, so the math is checked before any real data touches it
# ---------------------------------------------------------------------------

def run_tests():
    checks = 0

    def check(label, got, want, tol=1e-6):
        nonlocal checks
        assert abs(got - want) < tol, f"FAIL {label}: got {got}, expected {want}"
        checks += 1

    # flat stock: you keep the premium
    ret, strike, assigned = trade_result(100, 100, 0.5, 0.02)
    check("strike sits below the price", strike, 50.0)
    check("untouched trade keeps the premium", ret, 0.02)
    assert not assigned
    checks += 1

    # stock falls, but not to the strike: still fine
    ret, _, assigned = trade_result(100, 60, 0.5, 0.02)
    check("a fall that stops above the strike is harmless", ret, 0.02)
    assert not assigned
    checks += 1

    # stock falls through the strike
    ret, _, assigned = trade_result(100, 40, 0.5, 0.02)
    check("through the strike, you eat the difference", ret, 0.02 - 10 / 50)
    assert assigned
    checks += 1

    # stock to zero: you lose the whole collateral minus the premium
    ret, _, _ = trade_result(100, 0, 0.5, 0.02)
    check("stock to zero", ret, 0.02 - 1.0)

    # a synthetic series: flat, then a crash deep enough to hit the strike
    dates = [f"day{i}" for i in range(20)]
    closes = [100.0] * 10 + [30.0] * 10
    results = backtest(closes, dates, cushion=0.5, holding_days=5, premium_pct=0.02)
    check("one window per entry day", len(results), 15)
    s = summarize(results)
    assert s["assigned"] > 0, "FAIL: the crash should have triggered assignments"
    checks += 1
    assert s["win_rate"] < 1.0
    checks += 1

    # a series that never falls: nothing is ever assigned
    calm = [100.0 + i for i in range(40)]
    s2 = summarize(backtest(calm, [f"d{i}" for i in range(40)], 0.5, 5, 0.02))
    check("a rising stock never gets assigned", s2["assigned"], 0)
    check("and every trade earns the premium", s2["avg_return"], 0.02)

    equity, path = sequential_equity(
        backtest(calm, [f"d{i}" for i in range(40)], 0.5, 5, 0.02), 5
    )
    check("compounding seven clean trades", equity, 1.02 ** len(path))

    print(f"\n  {checks} checks passed\n")


# ---------------------------------------------------------------------------

def main():
    print(f"\n  fetching {YEARS} years of {TICKER}...")
    try:
        dates, closes = load_closes(TICKER, YEARS)
    except Exception as e:
        print(f"\n  could not fetch data: {e}")
        print("  yfinance breaks from time to time. try again in a minute,")
        print("  or check that you are online.\n")
        return

    results = backtest(closes, dates, CUSHION, HOLDING_DAYS, PREMIUM_PCT)
    s = summarize(results)
    equity, _ = sequential_equity(results, HOLDING_DAYS)

    report(s, closes, dates)
    verdict(s, equity, YEARS)

    print("  try changing CUSHION at the top of this file:")
    print("  0.30 or 0.20 means a strike much closer to the price.")
    print("  more premium in real life, and far more assignments here.\n")


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1 and sys.argv[1] == "test":
        run_tests()
    else:
        main()
