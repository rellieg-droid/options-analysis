import numpy as np
import pytest

from options_sim.payoff import (
    Leg,
    MULTIPLIER,
    Strategy,
    collar,
    covered_call,
    protective_put,
    spot_grid,
)


def test_long_call_loses_only_the_premium_below_strike():
    leg = Leg("call", "long", price=5, strike=100)
    assert leg.payoff(80) == pytest.approx(-5 * MULTIPLIER)
    assert leg.payoff(100) == pytest.approx(-5 * MULTIPLIER)


def test_long_call_breaks_even_at_strike_plus_premium():
    leg = Leg("call", "long", price=5, strike=100)
    assert leg.payoff(105) == pytest.approx(0)
    assert leg.payoff(120) == pytest.approx(15 * MULTIPLIER)


def test_long_put_is_worth_more_as_stock_falls():
    leg = Leg("put", "long", price=4, strike=100)
    assert leg.payoff(100) == pytest.approx(-4 * MULTIPLIER)
    assert leg.payoff(96) == pytest.approx(0)
    assert leg.payoff(60) == pytest.approx(36 * MULTIPLIER)


def test_short_is_the_mirror_of_long():
    long_put = Leg("put", "long", price=4, strike=100)
    short_put = Leg("put", "short", price=4, strike=100)
    prices = np.array([50.0, 90.0, 100.0, 130.0])
    assert np.allclose(long_put.payoff(prices), -short_put.payoff(prices))


def test_stock_leg_tracks_price_one_to_one():
    leg = Leg("stock", "long", price=100, quantity=100)
    assert leg.payoff(110) == pytest.approx(1000)
    assert leg.payoff(90) == pytest.approx(-1000)


def test_option_leg_requires_a_strike():
    with pytest.raises(ValueError):
        Leg("call", "long", price=5)


def test_short_position_is_expressed_with_side_not_negative_quantity():
    with pytest.raises(ValueError):
        Leg("call", "long", price=5, strike=100, quantity=-1)


def test_protective_put_caps_the_loss():
    """This is the whole point of the insurance framing."""
    s = protective_put(stock_price=100, strike=90, premium=3)
    grid = spot_grid(100)
    worst = s.payoff(grid).min()
    # floor = (strike - stock price - premium) * shares
    assert worst == pytest.approx((90 - 100 - 3) * MULTIPLIER)
    # and the upside is still open
    assert s.payoff(150) == pytest.approx((50 - 3) * MULTIPLIER)


def test_covered_call_caps_the_gain():
    s = covered_call(stock_price=100, strike=110, premium=4)
    assert s.payoff(150) == pytest.approx((10 + 4) * MULTIPLIER)
    assert s.payoff(110) == pytest.approx((10 + 4) * MULTIPLIER)
    assert s.payoff(80) == pytest.approx((-20 + 4) * MULTIPLIER)


def test_collar_has_both_a_floor_and_a_ceiling():
    s = collar(100, put_strike=90, put_premium=3, call_strike=115, call_premium=3)
    pnl = s.payoff(spot_grid(100))
    assert pnl.min() == pytest.approx(-10 * MULTIPLIER)
    assert pnl.max() == pytest.approx(15 * MULTIPLIER)


def test_breakeven_of_protective_put_is_stock_price_plus_premium():
    s = protective_put(stock_price=100, strike=90, premium=3)
    points = s.breakevens(spot_grid(100))
    assert len(points) == 1
    assert points[0] == pytest.approx(103, abs=0.1)


def test_net_cost_is_negative_when_the_strategy_pays_you_upfront():
    credit = Strategy("naked put", [Leg("put", "short", price=4, strike=100)])
    assert credit.net_cost() == pytest.approx(-4 * MULTIPLIER)
