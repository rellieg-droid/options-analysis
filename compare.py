"""
compare.py - which cushion is worth it, without the start-date lottery.

Run it:          py compare.py
Run the tests:   py compare.py test

The problem this version fixes:

The previous run started on day one and jumped 27 days at a time. That is one
arbitrary calendar. Shift the start by a week and you land on completely
different entry days. March 2020 fell between two entries and vanished, which
is why that run reported zero assignments on a strategy we already knew had a
40% loss inside it.

The fix: run all 27 possible starting offsets and look at the spread. The
median is the typical outcome. The worst offset is the one that caught the
crash, and it is the one you should plan around.

Still assumed here: a flat 180% implied volatility across every strike. Real
markets charge more for far-out strikes, so the premiums shown for the 20%
and 30% cushions are too generous. Treat the return column as a ranking, not
a forecast.
"""

import math

TICKER = "SOXL"
YEARS = 7
HOLDING_DAYS = 27
CUSHIONS = [0.20, 0.30, 0.40, 0.50, 0.637]
IMPLIED_VOL = 1.80
RATE = 0.04
COMMISSION = 7.5


# ---------------------------------------------------------------------------
# Black-Scholes, the minimum needed to price a put
# ---------------------------------------------------------------------------

def norm_cdf(x):
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def put_price(spot, strike, years, rate, vol):
    d1 = (math.log(spot / strike) + (rate + 0.5 * vol * vol) * years) / (vol * math.sqrt(years))
    d2 = d1 - vol * math.sqrt(years)
    return strike * math.exp(-rate * years) * norm_cdf(-d2) - spot * norm_cdf(-d1)


def prob_assigned(spot, strike, years, rate, vol):
    d1 = (math.log(spot / strike) + (rate + 0.5 * vol * vol) * years) / (vol * math.sqrt(years))
    return norm_cdf(-(d1 - vol * math.sqrt(years)))


# ---------------------------------------------------------------------------
# One trade, one run, then every run
# ---------------------------------------------------------------------------

def one_trade(entry, exit_, cushion, years, rate, vol, commission):
    strike = entry * (1 - cushion)
    collateral = strike * 100
    premium = put_price(entry, strike, years, rate, vol) * 100 - commission
    if exit_ >= strike:
        return premium / collateral, False
    return (premium - (strike - exit_) * 100) / collateral, True


def run_from(closes, start, cushion, holding_days, rate, vol, commission):
    """One calendar: enter on `start`, then every `holding_days` after it."""
    years = holding_days / 252
    equity, trades, assigned, worst = 1.0, 0, 0, 0.0
    i = start
    while i + holding_days < len(closes):
        ret, hit = one_trade(closes[i], closes[i + holding_days],
                             cushion, years, rate, vol, commission)
        equity *= (1 + ret)
        trades += 1
        assigned += 1 if hit else 0
        worst = min(worst, ret)
        i += holding_days
    return {"equity": equity, "trades": trades, "assigned": assigned, "worst": worst}


def all_offsets(closes, cushion, holding_days, rate, vol, commission):
    """Every possible starting day. No single calendar gets to decide."""
    return [run_from(closes, s, cushion, holding_days, rate, vol, commission)
            for s in range(holding_days)]


def median(values):
    s = sorted(values)
    n = len(s)
    return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2


def aggregate(runs, years):
    equities = [r["equity"] for r in runs]
    total_trades = sum(r["trades"] for r in runs)
    total_assigned = sum(r["assigned"] for r in runs)
    hit_offsets = sum(1 for r in runs if r["assigned"] > 0)
    return {
        "median_cagr": cagr(median(equities), years),
        "worst_cagr": cagr(min(equities), years),
        "best_cagr": cagr(max(equities), years),
        "actual_odds": total_assigned / total_trades if total_trades else 0.0,
        "worst_trade": min(r["worst"] for r in runs),
        "offsets_hit": hit_offsets / len(runs),
        "trades_each": runs[0]["trades"],
    }


def buy_and_hold(closes):
    peak, max_dd = closes[0], 0.0
    for c in closes:
        peak = max(peak, c)
        max_dd = min(max_dd, (c - peak) / peak)
    return {"equity": closes[-1] / closes[0], "max_drawdown": max_dd}


def cagr(equity, years):
    return equity ** (1 / years) - 1 if equity > 0 else -1.0


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def load_closes(ticker, years):
    import yfinance as yf

    hist = yf.Ticker(ticker).history(period=f"{years}y")
    if hist is None or len(hist) == 0:
        raise RuntimeError(f"no data for {ticker}")
    return [float(c) for c in hist["Close"]]


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------

def report(closes, years):
    bh = buy_and_hold(closes)
    print()
    print("=" * 76)
    print(f"{TICKER}, {years} years, {len(closes)} trading days")
    print(f"  price {closes[0]:,.2f} -> {closes[-1]:,.2f}, "
          f"low {min(closes):,.2f}, high {max(closes):,.2f}")
    print()
    print("BENCHMARKS")
    print(f"  own the stock          {cagr(bh['equity'], years):>7.1%} a year, "
          f"deepest fall {bh['max_drawdown']:.1%}")
    print(f"  risk free bond         {RATE:>7.1%} a year")
    print()
    print(f"SELLING PUTS every {HOLDING_DAYS} trading days, "
          f"averaged over all {HOLDING_DAYS} start dates")
    print()
    print(f"  {'strike':>7}{'model':>8}{'actual':>8}{'median':>9}{'worst':>9}"
          f"{'worst':>8}{'starts':>8}")
    print(f"  {'below':>7}{'odds':>8}{'odds':>8}{'a year':>9}{'start':>9}"
          f"{'trade':>8}{'hit':>8}")
    print("  " + "-" * 60)

    t_years = HOLDING_DAYS / 252
    rows = []
    for cushion in CUSHIONS:
        runs = all_offsets(closes, cushion, HOLDING_DAYS, RATE, IMPLIED_VOL, COMMISSION)
        a = aggregate(runs, years)
        strike = 100 * (1 - cushion)
        model = prob_assigned(100, strike, t_years, RATE, IMPLIED_VOL)
        rows.append((cushion, model, a))
        print(f"  {cushion:>7.0%}{model:>8.1%}{a['actual_odds']:>8.1%}"
              f"{a['median_cagr']:>9.1%}{a['worst_cagr']:>9.1%}"
              f"{a['worst_trade']:>8.1%}{a['offsets_hit']:>8.0%}")

    print()
    print(f"  {rows[0][2]['trades_each']} trades per calendar, "
          f"{HOLDING_DAYS} calendars tested")
    return bh, rows


def verdict(bh, rows, years):
    print()
    print("=" * 76)
    print("READING THIS TABLE")
    print()
    print("  starts hit    share of calendars that suffered at least one")
    print("                assignment. 0% means no start date caught it.")
    print("                anything above 0% means the risk is real and the")
    print("                clean calendars were lucky, not safe.")
    print()
    print("  worst start   the calendar that caught the crash. plan around")
    print("                this number, not the median.")
    print()
    for cushion, model, a in rows:
        gap = a["median_cagr"] - a["worst_cagr"]
        print(f"  {cushion:.0%} cushion: median {a['median_cagr']:.1%}, "
              f"worst start {a['worst_cagr']:.1%}, "
              f"spread {gap:.1%}")
    print()
    print("  a wide spread between median and worst start means the result")
    print("  depends mostly on when you happened to begin. that is luck")
    print("  wearing the costume of a strategy.")
    print()
    print(f"  owning the stock returned {cagr(bh['equity'], years):.1%} a year")
    print(f"  and fell {bh['max_drawdown']:.1%} on the way")
    print()


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def run_tests():
    checks = 0

    def check(label, got, want, tol=1e-4):
        nonlocal checks
        assert abs(got - want) < tol, f"FAIL {label}: got {got}, expected {want}"
        checks += 1

    check("normal cdf centred", norm_cdf(0), 0.5)
    check("textbook put", put_price(100, 100, 1, 0.05, 0.2), 5.5735, tol=0.001)

    assert put_price(100, 90, 0.1, 0.04, 0.8) > put_price(100, 50, 0.1, 0.04, 0.8)
    checks += 1
    assert prob_assigned(100, 90, 0.1, 0.04, 0.8) > prob_assigned(100, 50, 0.1, 0.04, 0.8)
    checks += 1

    ret, hit = one_trade(100, 100, 0.3, 0.107, 0.04, 0.8, 7.5)
    assert ret > 0 and not hit
    checks += 1
    ret, hit = one_trade(100, 20, 0.3, 0.107, 0.04, 0.8, 7.5)
    assert ret < 0 and hit
    checks += 1
    assert one_trade(100, 100, 0.64, 0.107, 0.04, 0.8, 7.5)[0] < 0, \
        "FAIL: fees should swallow a tiny premium"
    checks += 1

    check("median of an odd list", median([3, 1, 2]), 2)
    check("median of an even list", median([4, 1, 2, 3]), 2.5)

    # the whole point: a crash hidden between entries must still be found
    closes = [100.0] * 60 + [20.0] + [100.0] * 60
    runs = all_offsets(closes, 0.3, 10, 0.04, 0.8, 7.5)
    hit = sum(1 for r in runs if r["assigned"] > 0)
    assert 0 < hit < len(runs), \
        "FAIL: a one-day crash should hit some calendars and miss others"
    checks += 1

    # and a single calendar can miss it entirely, which is the bias we removed
    missed = [r for r in runs if r["assigned"] == 0]
    assert missed, "FAIL: at least one calendar should step over the crash"
    checks += 1

    # every offset is tested
    check("one run per offset", len(all_offsets([100.0] * 50, 0.3, 10, 0.04, 0.8, 7.5)), 10)

    # a calm stock is never assigned, on any calendar
    calm = all_offsets([100.0] * 200, 0.3, 10, 0.04, 0.8, 7.5)
    check("no assignments on a flat stock", sum(r["assigned"] for r in calm), 0)

    bh = buy_and_hold([100.0, 200.0, 50.0, 150.0])
    check("final equity", bh["equity"], 1.5)
    check("deepest fall", bh["max_drawdown"], -0.75)
    check("cagr of a doubling over 2 years", cagr(2.0, 2), math.sqrt(2) - 1)
    check("total wipeout", cagr(0.0, 5), -1.0)

    print(f"\n  {checks} checks passed\n")


def main():
    print(f"\n  fetching {YEARS} years of {TICKER}...")
    try:
        closes = load_closes(TICKER, YEARS)
    except Exception as e:
        print(f"\n  could not fetch: {e}\n")
        return
    bh, rows = report(closes, YEARS)
    verdict(bh, rows, YEARS)


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1 and sys.argv[1] == "test":
        run_tests()
    else:
        main()
