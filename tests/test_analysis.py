import pytest

from options_sim.analysis import ShortPutTrade, breakeven_win_rate
from options_sim.payoff import MULTIPLIER, cash_secured_put


@pytest.fixture
def soxl():
    """The real chain row: SOXL260918P00049000, bid 0.80, spot 135."""
    return ShortPutTrade(
        ticker="SOXL",
        spot=135.0,
        strike=49.0,
        bid=0.80,
        days_to_expiry=39,
        contracts=1,
    )


def test_premium_is_bid_times_one_hundred(soxl):
    assert soxl.gross_premium == pytest.approx(80.0)


def test_commission_is_subtracted_from_premium(soxl):
    assert soxl.net_premium == pytest.approx(72.5)


def test_collateral_is_strike_times_one_hundred_not_premium_times_one_hundred(soxl):
    """The mixup worth catching: 4,900 locked up, not 8,000."""
    assert soxl.collateral == pytest.approx(4900.0)


def test_breakeven_sits_just_below_the_strike(soxl):
    assert soxl.breakeven == pytest.approx(48.20)


def test_max_loss_assumes_the_stock_goes_to_zero(soxl):
    assert soxl.max_loss == pytest.approx(-4827.5)


def test_worst_case_dwarfs_the_premium(soxl):
    assert soxl.risk_reward() == pytest.approx(66.6, abs=0.1)


def test_profit_is_capped_at_the_premium_above_the_strike(soxl):
    assert soxl.profit_at(135) == pytest.approx(72.5)
    assert soxl.profit_at(49) == pytest.approx(72.5)
    assert soxl.profit_at(200) == pytest.approx(72.5)


def test_assignment_turns_a_small_win_into_a_large_loss(soxl):
    # stock at 40 means buying at 49 something worth 40
    assert soxl.profit_at(40) == pytest.approx((40 - 49) * MULTIPLIER + 72.5)


def test_return_on_collateral_is_small_per_trade(soxl):
    assert soxl.return_on_collateral == pytest.approx(0.0148, abs=0.0002)


def test_annualized_return_scales_by_days_to_expiry(soxl):
    assert soxl.annualized_return == pytest.approx(0.1385, abs=0.002)


def test_cushion_measures_distance_to_the_strike(soxl):
    assert soxl.cushion == pytest.approx(0.637, abs=0.001)


def test_required_win_rate_rises_with_the_size_of_the_bad_month(soxl):
    small = breakeven_win_rate(soxl, loss_if_assigned=500)
    large = breakeven_win_rate(soxl, loss_if_assigned=2000)
    assert small < large
    assert large == pytest.approx(0.965, abs=0.001)


def test_analysis_agrees_with_the_payoff_engine(soxl):
    engine = cash_secured_put(strike=49, premium=0.80)
    assert float(engine.payoff(30)) - soxl.commission == pytest.approx(soxl.profit_at(30))
