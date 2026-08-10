"""Run: python soxl_trade.py

Your actual trade, from the chain row SOXL260918P00049000.
Change the numbers at the top and re-run to test a different strike or size.
"""

from options_sim.analysis import ShortPutTrade, breakeven_win_rate

trade = ShortPutTrade(
    ticker="SOXL",
    spot=135.0,
    strike=49.0,
    bid=0.80,            # what you receive when selling. NOT the last price
    days_to_expiry=39,   # 10 Aug to 18 Sep 2026
    contracts=1,
    commission_per_contract=7.5,
)

three = ShortPutTrade(**{**trade.__dict__, "contracts": 3})


def main() -> None:
    print("\n" + "=" * 52)
    print(trade.report())

    print("\n  what happens at expiry:\n")
    print(trade.scenarios([135, 80, 60, 49, 45, 40, 30, 20]))

    print("\n" + "=" * 52)
    print("SAME TRADE, 3 CONTRACTS\n")
    print(f"  net premium        {three.net_premium:>12,.2f}")
    print(f"  collateral locked  {three.collateral:>12,.2f}")
    print(f"  max loss           {three.max_loss:>12,.2f}")

    print("\n" + "=" * 52)
    print("HOW OFTEN YOU NEED TO BE RIGHT\n")
    for bad_month in (500, 1000, 2000, 4000):
        rate = breakeven_win_rate(trade, bad_month)
        print(f"  if a bad month costs {bad_month:>6,.0f}, "
              f"you need to win {rate:.1%} of the time just to break even")


if __name__ == "__main__":
    main()
