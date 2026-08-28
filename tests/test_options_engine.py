"""
test_options_engine.py
======================
הרצה:  pytest test_options_engine.py -v

הבדיקות מחולקות לפי מה שהן מוכיחות:
  A. Black-Scholes מול ערכים ידועים מספרות
  B. היפוך דלתא (הבאג שהיה בפרוטוטייפ)
  C. עקומת תשלום והפסד מקסימלי
  D. מנוע הסיכון (הבאג max_contracts = 1)
  E. תרחישי קצה
"""

import math
import pytest

from options_engine import (
    Greeks, Leg, Position, RiskVerdict,
    bs_greeks, strike_from_delta,
    protective_put, collar, solve_zero_cost_collar, iron_condor, entry_order,
    norm_cdf, implied_vol, realized_vol, iv_rv_ratio,
    size_position, portfolio_floor, pop_iron_condor,
)


# =============================================================================
# A. BLACK-SCHOLES
# =============================================================================

def test_bs_matches_textbook_values():
    """S=100 K=100 T=1 r=5% sigma=20%: call 10.4506, put 5.5735"""
    c = bs_greeks("call", S=100, K=100, T=1.0, sigma=0.20, r=0.05, q=0.0)
    p = bs_greeks("put", S=100, K=100, T=1.0, sigma=0.20, r=0.05, q=0.0)
    assert c.price == pytest.approx(10.4506, abs=1e-4)
    assert p.price == pytest.approx(5.5735, abs=1e-4)


def test_put_call_parity():
    """C - P = S*e^-qT - K*e^-rT"""
    S, K, T, r, q, sig = 130.0, 125.0, 45 / 365, 0.045, 0.01, 0.54
    c = bs_greeks("call", S, K, T, sig, r, q)
    p = bs_greeks("put", S, K, T, sig, r, q)
    assert c.price - p.price == pytest.approx(
        S * math.exp(-q * T) - K * math.exp(-r * T), abs=1e-9
    )


def test_delta_bounds_and_sign():
    for S in (80, 100, 130):
        c = bs_greeks("call", S, 100, 0.25, 0.4)
        p = bs_greeks("put", S, 100, 0.25, 0.4)
        assert 0 < c.delta < 1
        assert -1 < p.delta < 0


def test_atm_delta_is_near_half():
    c = bs_greeks("call", 100, 100, 30 / 365, 0.25, r=0.0, q=0.0)
    assert c.delta == pytest.approx(0.5, abs=0.03)


def test_theta_is_negative_for_long_options():
    """לונג נשחק עם הזמן, בשני הסוגים."""
    assert bs_greeks("call", 100, 100, 0.25, 0.3).theta < 0
    assert bs_greeks("put", 100, 100, 0.25, 0.3).theta < 0


def test_vega_and_gamma_positive_and_shared():
    c = bs_greeks("call", 100, 100, 0.25, 0.3)
    p = bs_greeks("put", 100, 100, 0.25, 0.3)
    assert c.vega > 0 and c.gamma > 0
    assert c.vega == pytest.approx(p.vega, abs=1e-12)   # זהה לקול ולפוט
    assert c.gamma == pytest.approx(p.gamma, abs=1e-12)


def test_prob_otm_complementary():
    c = bs_greeks("call", 130, 145, 45 / 365, 0.54)
    p = bs_greeks("put", 130, 145, 45 / 365, 0.54)
    assert c.prob_otm + p.prob_otm == pytest.approx(1.0, abs=1e-12)


def test_rejects_bad_input():
    with pytest.raises(ValueError):
        bs_greeks("call", S=0, K=100, T=1, sigma=0.2)
    with pytest.raises(ValueError):
        bs_greeks("call", S=100, K=100, T=0, sigma=0.2)
    with pytest.raises(ValueError):
        bs_greeks("banana", S=100, K=100, T=1, sigma=0.2)


# =============================================================================
# A2. תנודתיות גלומה מול ממומשת
# =============================================================================

def test_norm_cdf_centred():
    assert norm_cdf(0.0) == pytest.approx(0.5)


@pytest.mark.parametrize("kind", ["call", "put"])
@pytest.mark.parametrize("true_vol", [0.15, 0.54, 0.85, 1.80])
def test_implied_vol_roundtrip(kind, true_vol):
    """מחיר מהמודל חייב להחזיר בדיוק את התנודתיות שיצרה אותו."""
    S, K, T, r = 135.0, 120.0, 39 / 365, 0.04
    px = bs_greeks(kind, S, K, T, true_vol, r).price
    assert implied_vol(kind, px, S, K, T, r) == pytest.approx(true_vol, abs=1e-6)


def test_implied_vol_rejects_impossible_quote():
    with pytest.raises(ValueError):
        implied_vol("put", 0.0, 100, 100, 0.25, 0.04)
    with pytest.raises(ValueError):
        implied_vol("put", 1e9, 100, 100, 0.25, 0.04)   # מעל תקרת המודל


def test_realized_vol_flat_series_is_zero():
    assert realized_vol([100.0] * 300) == pytest.approx(0.0)


def test_realized_vol_scales_with_movement():
    calm = [100 * (1.002 if i % 2 else 0.998) for i in range(300)]
    wild = [100 * (1.05 if i % 2 else 0.95) for i in range(300)]
    assert 0 < realized_vol(calm) < realized_vol(wild)


def test_realized_vol_window_and_guards():
    assert realized_vol([100.0, 101.0]) == 0.0           # מדגם קטן מדי
    with pytest.raises(ValueError):
        realized_vol([100.0, 0.0, 100.0, 101.0])


def test_iv_rv_ratio_drives_the_entry_condition():
    """IV > RV הוא תנאי הכניסה למכירת תנודתיות."""
    assert iv_rv_ratio(0.88, 0.55) > 1.0
    assert iv_rv_ratio(0.15, 0.22) < 1.0
    assert iv_rv_ratio(0.30, 0.0) == float("inf")


# =============================================================================
# B. היפוך דלתא -- הבאג של הפרוטוטייפ
# =============================================================================

@pytest.mark.parametrize("kind", ["call", "put"])
@pytest.mark.parametrize("target", [0.05, 0.15, 0.25, 0.35, 0.50])
def test_strike_from_delta_roundtrip(kind, target):
    """הסטרייק שמוחזר חייב לייצר בחזרה בדיוק את הדלתא המבוקשת."""
    S, T, sig, r, q = 130.0, 45 / 365, 0.54, 0.045, 0.01
    K = strike_from_delta(kind, target, S, T, sig, r, q)
    back = bs_greeks(kind, S, K, T, sig, r, q).delta
    assert abs(back) == pytest.approx(target, abs=1e-9)


def test_delta_strike_depends_on_iv():
    """
    זה הבאג המקורי: current_price * (1 - delta) התעלם מ-IV.
    באותה דלתא, נכס תנודתי חייב סטרייק רחוק יותר.
    """
    T = 30 / 365
    k_spy = strike_from_delta("put", 0.15, S=100, T=T, sigma=0.15)
    k_soxl = strike_from_delta("put", 0.15, S=100, T=T, sigma=0.88)
    assert k_soxl < k_spy
    naive = 100 * (1 - 0.15)          # 85, מה שהפרוטוטייפ החזיר
    assert k_spy > naive + 5          # ב-SPY הנוסחה הישנה רחוקה מדי בהרבה


def test_put_strike_below_call_strike():
    S, T, sig = 420.0, 30 / 365, 0.22
    assert strike_from_delta("put", 0.25, S, T, sig) < S
    assert strike_from_delta("call", 0.25, S, T, sig) > S


def test_strike_rounding_to_grid():
    K = strike_from_delta("put", 0.25, S=420, T=30 / 365, sigma=0.22, round_to=5.0)
    assert K % 5 == 0


def test_strike_from_delta_rejects_out_of_range():
    for bad in (0.0, 1.0, 1.5, -1.0):
        with pytest.raises(ValueError):
            strike_from_delta("put", bad, S=100, T=0.25, sigma=0.3)


def test_negative_delta_accepted_for_put():
    """פוט מצוטט כ-0.25-. שני הסימנים חייבים להחזיר אותו סטרייק."""
    a = strike_from_delta("put", -0.25, S=420, T=30 / 365, sigma=0.22)
    b = strike_from_delta("put", 0.25, S=420, T=30 / 365, sigma=0.22)
    assert a == pytest.approx(b)


# =============================================================================
# C. עקומת תשלום
# =============================================================================

def test_leg_validation():
    with pytest.raises(ValueError):
        Leg("call", direction=0, qty=1, entry=5, strike=100)
    with pytest.raises(ValueError):
        Leg("call", 1, qty=-1, entry=5, strike=100)
    with pytest.raises(ValueError):
        Leg("call", 1, 1, 5, strike=None)       # אופציה בלי סטרייק
    with pytest.raises(ValueError):
        Leg("stock", 1, 100, 400, strike=380)   # מניה עם סטרייק


def test_long_call_payoff():
    pos = Position(legs=[Leg("call", +1, 1, entry=5.0, strike=100)])
    assert pos.payoff_at(100) == pytest.approx(-500)   # פוקע חסר ערך
    assert pos.payoff_at(105) == pytest.approx(0)      # נקודת איזון
    assert pos.payoff_at(120) == pytest.approx(1500)
    assert pos.max_loss() == pytest.approx(500)
    assert pos.max_profit() == float("inf")


def test_naked_short_call_is_unbounded():
    pos = Position(legs=[Leg("call", -1, 1, entry=5.0, strike=100)])
    assert pos.max_loss() == float("inf")


def test_covered_call_is_bounded():
    """אותו שורט קול, אבל עם 100 מניות מתחתיו: הסיכון נסגר."""
    pos = Position(legs=[
        Leg("stock", +1, 100, entry=100),
        Leg("call", -1, 1, entry=5.0, strike=110),
    ])
    assert pos.max_loss() == pytest.approx(9500)   # המניה ל-0, מינוס הפרמיה
    assert pos.max_profit() == pytest.approx(1500)


def test_protective_put_max_loss():
    """MSFT 400, פוט 380 ב-$8, 100 מניות -> הפסד מקסימלי $2,800."""
    pos = protective_put(shares=100, stock_entry=400, put_strike=380, put_premium=8.0)
    assert pos.max_loss() == pytest.approx(2800)
    assert pos.payoff_at(0) == pytest.approx(-2800)
    assert pos.max_profit() == float("inf")
    assert pos.net_cash == pytest.approx(-40800)   # שילמתי על המניות ועל הפוט


def test_protective_put_beats_naked_stock_in_crash():
    hedged = protective_put(100, 400, 380, 8.0)
    naked = Position(legs=[Leg("stock", +1, 100, 400)])
    crash = 400 * 0.75
    assert hedged.payoff_at(crash) > naked.payoff_at(crash)
    assert naked.payoff_at(crash) == pytest.approx(-10000)
    assert hedged.payoff_at(crash) == pytest.approx(-2800)


def test_zero_cost_collar_cash_flow():
    """פוט 380 ב-$8, קול 420 ב-$8: עלות ההגנה נטו אפס."""
    pos = collar(100, 400, put_strike=380, put_premium=8.0,
                 call_strike=420, call_premium=8.0)
    option_cash = sum(l.cash_flow for l in pos.legs if l.kind != "stock")
    assert option_cash == pytest.approx(0.0)
    assert pos.max_loss() == pytest.approx(2000)
    assert pos.max_profit() == pytest.approx(2000)
    assert pos.breakevens() == pytest.approx([400.0])


def test_iron_condor_max_loss_formula():
    """כנף $5, קרדיט $1.50 -> הפסד מקסימלי $350 לחוזה, לא $500."""
    pos = iron_condor(
        contracts=1,
        long_put=115, long_put_prem=0.60, short_put=120, short_put_prem=1.50,
        short_call=145, short_call_prem=1.20, long_call=150, long_call_prem=0.60,
    )
    credit = 1.50 + 1.20 - 0.60 - 0.60          # 1.50 למניה
    assert pos.net_cash == pytest.approx(credit * 100)
    assert pos.max_profit() == pytest.approx(150)
    assert pos.max_loss() == pytest.approx(5 * 100 - credit * 100)
    assert pos.max_loss() == pytest.approx(350)


def test_iron_condor_only_one_side_loses():
    pos = iron_condor(1, 120, 1.50, 115, 0.60, 145, 1.20, 150, 0.60)
    assert pos.payoff_at(0) == pytest.approx(-350)     # קריסה
    assert pos.payoff_at(500) == pytest.approx(-350)   # זינוק
    assert pos.payoff_at(130) == pytest.approx(150)    # באמצע


def test_iron_condor_rejects_bad_strike_order():
    with pytest.raises(ValueError):
        iron_condor(1, short_put=120, short_put_prem=1.5, long_put=125, long_put_prem=0.6,
                    short_call=145, short_call_prem=1.2, long_call=150, long_call_prem=0.6)


def test_payoff_curve_includes_kinks():
    pos = iron_condor(1, 120, 1.50, 115, 0.60, 145, 1.20, 150, 0.60)
    spots, _ = pos.payoff_curve(100, 170, points=50)
    for k in (115, 120, 145, 150):
        assert any(abs(s - k) < 1e-9 for s in spots)


def test_entry_order_longs_before_shorts():
    pos = iron_condor(2, 120, 1.50, 115, 0.60, 145, 1.20, 150, 0.60)
    ordered = entry_order(pos)
    first_short = next(i for i, l in enumerate(ordered) if l.direction == -1)
    last_long = max(i for i, l in enumerate(ordered) if l.direction == +1)
    assert last_long < first_short


def test_entry_order_stock_first_in_collar():
    ordered = entry_order(collar(100, 400, 380, 8.0, 420, 8.0))
    assert ordered[0].kind == "stock"
    assert ordered[-1].direction == -1


# =============================================================================
# D. מנוע הסיכון -- הבאג max_contracts = 1
# =============================================================================

def test_small_portfolio_is_blocked_not_rounded_up():
    """
    ערכי הדיפולט של הפרוטוטייפ: 100,000 ש"ח = $27,397.
    תקציב 1% = $274. חוזה בקונדור $5 עולה $350. התשובה חייבת להיות אפס.
    """
    pos = iron_condor(1, 120, 1.50, 115, 0.60, 145, 1.20, 150, 0.60)
    v = size_position(pos, portfolio_usd=100_000 / 3.65)
    assert v.approved is False
    assert v.contracts == 0
    assert "תקציב" in v.reason


def test_correct_sizing_on_100k_usd():
    """תיק $100,000, תקציב $1,000, סיכון $350 לחוזה -> 2 חוזים."""
    pos = iron_condor(1, 120, 1.50, 115, 0.60, 145, 1.20, 150, 0.60)
    v = size_position(pos, portfolio_usd=100_000)
    assert v.approved is True
    assert v.contracts == 2
    assert v.risk_usd == pytest.approx(700)
    assert v.risk_pct == pytest.approx(0.007)


def test_approved_size_never_exceeds_budget():
    pos = iron_condor(1, 120, 1.50, 115, 0.60, 145, 1.20, 150, 0.60)
    for portfolio in (25_000, 50_000, 100_000, 137_000, 250_000, 1_000_000):
        v = size_position(pos, portfolio_usd=portfolio)
        assert v.risk_usd <= v.budget_usd + 1e-9
        assert v.risk_pct <= 0.01 + 1e-9


def test_concurrent_position_cap():
    pos = iron_condor(1, 120, 1.50, 115, 0.60, 145, 1.20, 150, 0.60)
    assert size_position(pos, 100_000, open_positions=4).approved is True
    v = size_position(pos, 100_000, open_positions=5)
    assert v.approved is False and v.contracts == 0


def test_undefined_risk_is_rejected():
    naked = Position(legs=[Leg("call", -1, 1, 5.0, 100)])
    v = size_position(naked, 1_000_000)
    assert v.approved is False
    assert v.contracts == 0


def test_sizing_uses_per_contract_risk_from_multi_contract_template():
    pos = iron_condor(4, 120, 1.50, 115, 0.60, 145, 1.20, 150, 0.60)
    v = size_position(pos, 100_000, template_contracts=4)
    assert v.contracts == 2


def test_pop_iron_condor_is_not_85_percent():
    """דלתא 0.15 בשני הצדדים נותנת כ-70%, לא 85%."""
    assert pop_iron_condor(0.15, 0.15) == pytest.approx(0.70)
    assert pop_iron_condor(0.15, 0.15) < 0.85


def test_portfolio_floor_improves_with_hedging():
    """
    הדלי השני: יותר ביטוח = רצפה גבוהה יותר.
    ההפך המוחלט מהשומר של חוק ה-1%.
    """
    hedged = portfolio_floor([(protective_put(100, 400, 380, 8.0), 400.0)])
    assert hedged == pytest.approx(40_000 - 2_800)      # 37,200

    higher_strike = portfolio_floor([(protective_put(100, 400, 395, 14.0), 400.0)])
    assert higher_strike > hedged                        # הגנה קרובה = רצפה גבוהה

    unhedged = portfolio_floor([], unhedged_value=40_000)
    assert unhedged == pytest.approx(32_000)             # תרחיש 20%-
    assert hedged > unhedged


def test_hedge_is_flagged_separately_from_speculation():
    assert protective_put(100, 400, 380, 8.0).is_hedge is True
    assert collar(100, 400, 380, 8.0, 420, 8.0).is_hedge is True
    assert iron_condor(1, 120, 1.5, 115, 0.6, 145, 1.2, 150, 0.6).is_hedge is False


# =============================================================================
# E. אינטגרציה מקצה לקצה
# =============================================================================

def test_full_flow_nvda_condor():
    """מ-IV ודלתא ועד אישור סיכון, בלי מספר קשיח אחד באמצע."""
    S, iv, T, r = 130.0, 0.54, 45 / 365, 0.045

    sp = strike_from_delta("put", 0.15, S, T, iv, r, round_to=1.0)
    sc = strike_from_delta("call", 0.15, S, T, iv, r, round_to=1.0)
    lp, lc = sp - 5, sc + 5

    prem = {k: bs_greeks(kind, S, k, T, iv, r).price
            for kind, k in (("put", sp), ("put", lp), ("call", sc), ("call", lc))}

    pos = iron_condor(1, short_put=sp, short_put_prem=prem[sp],
                      long_put=lp, long_put_prem=prem[lp],
                      short_call=sc, short_call_prem=prem[sc],
                      long_call=lc, long_call_prem=prem[lc])

    assert lp < sp < S < sc < lc
    assert pos.net_cash > 0                       # עסקת קרדיט
    assert 0 < pos.max_loss() < 500               # מוגדר, מתחת לרוחב הכנף
    assert len(pos.breakevens()) == 2

    v = size_position(pos, portfolio_usd=100_000)
    assert v.approved and v.risk_pct <= 0.01


def test_full_flow_msft_zero_cost_collar():
    """סולבר הצווארון: בוחרים פוט, המערכת מוצאת את הקול שמממן אותו."""
    S, iv, T, r = 420.0, 0.22, 60 / 365, 0.045

    pos = solve_zero_cost_collar(100, S, S, T, iv, put_delta=0.25, r=r)

    net = sum(l.cash_flow for l in pos.legs if l.kind != "stock")
    assert net >= -1e-9                          # לא משלמים נטו על ההגנה
    assert pos.max_profit() < float("inf")       # התקרה היא המחיר של ההגנה
    assert pos.max_loss() > 0

    call_k = next(l.strike for l in pos.legs if l.kind == "call")
    put_k = next(l.strike for l in pos.legs if l.kind == "put")
    assert put_k < S < call_k


def test_collar_solver_picks_highest_covering_strike():
    """סטרייק אחד מעל התוצאה כבר לא מכסה את הפוט. זו התקרה המרבית."""
    S, iv, T, r = 420.0, 0.22, 60 / 365, 0.045
    pos = solve_zero_cost_collar(100, S, S, T, iv, put_delta=0.25, r=r)
    call_k = next(l.strike for l in pos.legs if l.kind == "call")
    put_prem = next(l.entry for l in pos.legs if l.kind == "put")
    assert bs_greeks("call", S, call_k, T, iv, r).price >= put_prem
    assert bs_greeks("call", S, call_k + 5, T, iv, r).price < put_prem


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
