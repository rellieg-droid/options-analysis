"""
app.py - put selling, checked against reality, for any ticker.

Run it:          py -m streamlit run app.py
Run the tests:   py app.py test

What it does: you type a ticker, it pulls the price history, and for a range
of strikes it shows what the model predicts, what actually happened, and what
you would have earned simply owning the stock instead.

What it deliberately does not do: tell you whether to place the trade. Every
number here rests on a small sample and a simplified volatility assumption.
A green light built on that would be more confident than the data allows.
"""

import math

# ---------------------------------------------------------------------------
# Engine. Pure functions, no streamlit, so they can be tested on their own.
# ---------------------------------------------------------------------------

def norm_cdf(x):
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def put_price(spot, strike, years, rate, vol):
    d1 = (math.log(spot / strike) + (rate + 0.5 * vol * vol) * years) / (vol * math.sqrt(years))
    d2 = d1 - vol * math.sqrt(years)
    return strike * math.exp(-rate * years) * norm_cdf(-d2) - spot * norm_cdf(-d1)


def prob_assigned(spot, strike, years, rate, vol):
    """N(-d2): chance of closing below the strike on expiry day."""
    d1 = (math.log(spot / strike) + (rate + 0.5 * vol * vol) * years) / (vol * math.sqrt(years))
    return norm_cdf(-(d1 - vol * math.sqrt(years)))


def implied_vol(market_price, spot, strike, years, rate, lo=0.01, hi=6.0):
    """What volatility makes the model agree with a price you saw quoted."""
    for _ in range(200):
        mid = (lo + hi) / 2
        if put_price(spot, strike, years, rate, mid) < market_price:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def realized_vol(closes, window=252):
    """Annualised volatility from the price history itself.

    A sanity check against whatever the option chain is implying.
    """
    tail = closes[-window:] if len(closes) > window else closes
    rets = [math.log(tail[i] / tail[i - 1]) for i in range(1, len(tail))]
    if len(rets) < 2:
        return 0.0
    mean = sum(rets) / len(rets)
    var = sum((r - mean) ** 2 for r in rets) / (len(rets) - 1)
    return math.sqrt(var * 252)


def one_trade(entry, exit_, cushion, years, rate, vol, commission):
    strike = entry * (1 - cushion)
    collateral = strike * 100
    premium = put_price(entry, strike, years, rate, vol) * 100 - commission
    if exit_ >= strike:
        return premium / collateral, False
    return (premium - (strike - exit_) * 100) / collateral, True


def run_from(closes, start, cushion, hold, rate, vol, commission):
    years = hold / 252
    equity, trades, assigned, worst = 1.0, 0, 0, 0.0
    i = start
    while i + hold < len(closes):
        ret, hit = one_trade(closes[i], closes[i + hold], cushion, years, rate, vol, commission)
        equity *= (1 + ret)
        trades += 1
        assigned += 1 if hit else 0
        worst = min(worst, ret)
        i += hold
    return {"equity": equity, "trades": trades, "assigned": assigned, "worst": worst}


def all_offsets(closes, cushion, hold, rate, vol, commission):
    """Every possible start date, so no single calendar decides the answer."""
    return [run_from(closes, s, cushion, hold, rate, vol, commission) for s in range(hold)]


def median(values):
    s = sorted(values)
    n = len(s)
    return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2


def cagr(equity, years):
    return equity ** (1 / years) - 1 if equity > 0 else -1.0


def max_drawdown(closes):
    peak, worst = closes[0], 0.0
    for c in closes:
        peak = max(peak, c)
        worst = min(worst, (c - peak) / peak)
    return worst


def analyse(closes, cushion, hold, rate, vol, commission, years):
    runs = all_offsets(closes, cushion, hold, rate, vol, commission)
    equities = [r["equity"] for r in runs]
    total_trades = sum(r["trades"] for r in runs)
    total_assigned = sum(r["assigned"] for r in runs)
    t_years = hold / 252
    strike = 100 * (1 - cushion)
    return {
        "cushion": cushion,
        "model_odds": prob_assigned(100, strike, t_years, rate, vol),
        "actual_odds": total_assigned / total_trades if total_trades else 0.0,
        "premium_pct": (put_price(100, strike, t_years, rate, vol) * 100 - commission)
                       / (strike * 100),
        "median_cagr": cagr(median(equities), years),
        "worst_cagr": cagr(min(equities), years),
        "worst_trade": min(r["worst"] for r in runs),
        "starts_hit": sum(1 for r in runs if r["assigned"] > 0) / len(runs),
        "trades": runs[0]["trades"],
    }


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
    check("implied vol round trip",
          implied_vol(put_price(135, 49, 39 / 365, 0.04, 0.85), 135, 49, 39 / 365, 0.04),
          0.85, tol=0.001)

    assert put_price(100, 90, 0.1, 0.04, 0.8) > put_price(100, 50, 0.1, 0.04, 0.8)
    checks += 1
    assert prob_assigned(100, 90, 0.1, 0.04, 0.8) > prob_assigned(100, 50, 0.1, 0.04, 0.8)
    checks += 1

    # realized vol of a perfectly steady series is zero
    check("no movement means no volatility", realized_vol([100.0] * 300), 0.0)
    # and a jumpy series has some
    assert realized_vol([100 * (1.02 if i % 2 else 0.98) ** i for i in range(300)]) > 0
    checks += 1

    ret, hit = one_trade(100, 100, 0.3, 0.107, 0.04, 0.8, 7.5)
    assert ret > 0 and not hit
    checks += 1
    ret, hit = one_trade(100, 20, 0.3, 0.107, 0.04, 0.8, 7.5)
    assert ret < 0 and hit
    checks += 1

    check("median odd", median([3, 1, 2]), 2)
    check("median even", median([4, 1, 2, 3]), 2.5)
    check("cagr of a doubling over 2 years", cagr(2.0, 2), math.sqrt(2) - 1)
    check("wipeout", cagr(0.0, 5), -1.0)
    check("deepest fall", max_drawdown([100.0, 200.0, 50.0, 150.0]), -0.75)

    # a crash hidden between entries must still show up on some calendars
    closes = [100.0] * 60 + [20.0] + [100.0] * 60
    runs = all_offsets(closes, 0.3, 10, 0.04, 0.8, 7.5)
    hit_count = sum(1 for r in runs if r["assigned"] > 0)
    assert 0 < hit_count < len(runs), "FAIL: some calendars should catch it, some miss"
    checks += 1

    a = analyse([100.0] * 400, 0.3, 20, 0.04, 0.8, 7.5, 2)
    check("a flat stock is never assigned", a["actual_odds"], 0.0)
    check("and no calendar is hit", a["starts_hit"], 0.0)

    print(f"\n  {checks} checks passed\n")


# ---------------------------------------------------------------------------
# The app
# ---------------------------------------------------------------------------

def build_app():
    import pandas as pd
    import streamlit as st
    import yfinance as yf

    st.set_page_config(page_title="Put selling reality check", layout="wide")

    @st.cache_data(ttl=3600, show_spinner=False)
    def load_history(ticker, years):
        hist = yf.Ticker(ticker).history(period=f"{years}y")
        if hist is None or len(hist) == 0:
            return None
        return [float(c) for c in hist["Close"]]

    st.title("Put selling, checked against reality")
    st.caption(
        "You sell a put, collect a premium, and take on the obligation to buy. "
        "This compares what the model predicts with what actually happened, "
        "and with simply owning the stock."
    )

    with st.sidebar:
        st.header("Trade")
        ticker = st.text_input("Ticker", value="SOXL").strip().upper()
        hold = st.number_input("Trading days held", 5, 120, 27,
                               help="27 trading days is about 39 calendar days")
        years = st.slider("Years of history", 2, 15, 7,
                          help="Longer windows include more crashes")

        st.header("Pricing")
        vol_source = st.radio(
            "Volatility", ["From a quote I saw", "Set it myself", "From price history"]
        )
        if vol_source == "From a quote I saw":
            q_strike = st.number_input("Strike", 0.5, 10000.0, 49.0)
            q_price = st.number_input("Premium per share (the bid)", 0.01, 1000.0, 0.80)
            q_days = st.number_input("Calendar days to expiry", 1, 730, 39)
        elif vol_source == "Set it myself":
            manual_vol = st.slider("Implied volatility", 0.10, 4.00, 1.80, 0.05)

        st.header("Costs")
        rate = st.slider("Risk free rate", 0.0, 0.10, 0.04, 0.005)
        commission = st.number_input("Commission per contract", 0.0, 100.0, 7.5)

        cushions = st.multiselect(
            "Strikes to test, as % below the price",
            [0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.637, 0.70],
            default=[0.20, 0.30, 0.40, 0.50, 0.637],
            format_func=lambda c: f"{c:.1%}",
        )

    if not ticker:
        st.info("Type a ticker in the sidebar to begin.")
        return

    with st.spinner(f"Fetching {years} years of {ticker}..."):
        closes = load_history(ticker, years)

    if not closes:
        st.error(
            f"No data came back for {ticker}. Check the symbol, or try again: "
            "the data source is unreliable and sometimes returns nothing."
        )
        return
    if len(closes) < hold * 3:
        st.error("Not enough history for this holding period. Try fewer years held.")
        return

    spot = closes[-1]
    rv = realized_vol(closes)

    if vol_source == "From a quote I saw":
        if q_strike >= spot:
            st.warning("That strike is at or above the current price. "
                       "Selling a put there means expecting assignment.")
        vol = implied_vol(q_price, spot, min(q_strike, spot * 0.999), q_days / 365, rate)
    elif vol_source == "Set it myself":
        vol = manual_vol
    else:
        vol = rv

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Price now", f"{spot:,.2f}")
    c2.metric("Own the stock", f"{cagr(closes[-1] / closes[0], years):.1%} a year")
    c3.metric("Deepest fall", f"{max_drawdown(closes):.1%}")
    c4.metric("Volatility used", f"{vol:.0%}", f"history says {rv:.0%}")

    if vol > rv * 1.4:
        st.info(
            f"The volatility being priced in ({vol:.0%}) is well above what this "
            f"stock has actually done ({rv:.0%}). Options look expensive, which "
            "favours the seller. It can also mean the market expects something "
            "the past does not show."
        )
    elif vol < rv * 0.7:
        st.warning(
            f"The volatility being priced in ({vol:.0%}) is below the stock's own "
            f"history ({rv:.0%}). You would be underpaid for the risk."
        )

    if not cushions:
        st.info("Pick at least one strike in the sidebar.")
        return

    rows = [analyse(closes, c, int(hold), rate, vol, commission, years)
            for c in sorted(cushions)]

    st.subheader("Every strike, against what really happened")
    table = pd.DataFrame([{
        "Strike below": f"{r['cushion']:.1%}",
        "Strike": f"{spot * (1 - r['cushion']):,.2f}",
        "Premium per trade": f"{r['premium_pct']:.2%}",
        "Model odds": f"{r['model_odds']:.1%}",
        "Actual odds": f"{r['actual_odds']:.1%}",
        "Median a year": f"{r['median_cagr']:.1%}",
        "Worst start": f"{r['worst_cagr']:.1%}",
        "Worst trade": f"{r['worst_trade']:.1%}",
        "Calendars hit": f"{r['starts_hit']:.0%}",
    } for r in rows])
    st.dataframe(table, hide_index=True, width="stretch")

    st.caption(
        f"{rows[0]['trades']} trades per calendar, {int(hold)} calendars tested. "
        "Every possible start date is run, so the answer does not depend on "
        "which day the backtest happened to begin."
    )

    st.subheader("What the columns mean")
    left, right = st.columns(2)
    with left:
        st.markdown(
            "**Model odds** what Black-Scholes says about being assigned.\n\n"
            "**Actual odds** how often it actually happened in this history.\n\n"
            "**Calendars hit** share of start dates that suffered at least one "
            "assignment. Zero does not mean safe, it means no start date caught "
            "the crash."
        )
    with right:
        st.markdown(
            "**Worst start** the calendar that did catch it. Plan around this, "
            "not the median.\n\n"
            "**Worst trade** the single worst outcome, as a share of the cash "
            "locked up.\n\n"
            "**Premium** is priced at one flat volatility across every strike. "
            "Real markets charge more for far strikes, so near-strike premiums "
            "here are too generous."
        )

    st.warning(
        "Read the ranking, not the absolute returns. Every number rests on a "
        "few dozen non-overlapping trades and one volatility assumption. That "
        "is enough to compare strikes against each other, and not enough to "
        "predict what the next year will pay."
    )


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1 and sys.argv[1] == "test":
        run_tests()
    else:
        build_app()
