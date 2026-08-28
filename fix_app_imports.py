"""
fix_app_imports.py
==================
מאחד את המתמטיקה: app.py מפסיק להגדיר Black-Scholes משלו ומייבא מהמנוע.

הרצה יבשה (ברירת מחדל, לא כותב כלום):
    python fix_app_imports.py

כתיבה בפועל, אחרי שאישרת את ה-diff:
    python fix_app_imports.py --apply

נוצר גיבוי app.py.bak. כל שמות הפונקציות והחתימות ב-app.py נשארים זהים,
כדי שאף אתר קריאה לא ישתנה. זה רפקטור בלבד, אפס שינוי התנהגות.
"""

import argparse
import difflib
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
APP = ROOT / "app.py"

# ---------------------------------------------------------------------------
# הבלוק הישן, בדיוק כפי שהוא מופיע בקובץ
# ---------------------------------------------------------------------------

OLD = '''import math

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
'''

NEW = '''import math

from options_engine import (
    bs_greeks,
    norm_cdf,
    realized_vol,
    implied_vol as _engine_implied_vol,
)

# ---------------------------------------------------------------------------
# Engine. The maths now lives in options_engine.py, which is covered by
# tests/test_options_engine.py. The wrappers below keep this file's original
# names and argument order, so nothing downstream had to change.
# ---------------------------------------------------------------------------

def put_price(spot, strike, years, rate, vol):
    return bs_greeks("put", spot, strike, years, vol, rate).price


def prob_assigned(spot, strike, years, rate, vol):
    """N(-d2): chance of closing below the strike on expiry day."""
    return 1.0 - bs_greeks("put", spot, strike, years, vol, rate).prob_otm


def implied_vol(market_price, spot, strike, years, rate, lo=0.01, hi=6.0):
    """What volatility makes the model agree with a price you saw quoted."""
    return _engine_implied_vol("put", market_price, spot, strike, years, rate,
                               lo=lo, hi=hi)
'''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true", help="write the change to disk")
    args = ap.parse_args()

    if not APP.exists():
        sys.exit(f"ERROR: {APP} not found. Run this from the project root.")
    if not (ROOT / "options_engine.py").exists():
        sys.exit(f"ERROR: options_engine.py not found in {ROOT}.")

    text = APP.read_text(encoding="utf-8")

    if "from options_engine import" in text:
        sys.exit("Nothing to do: app.py already imports from options_engine.")
    if OLD not in text:
        sys.exit(
            "ERROR: the block to replace was not found byte-for-byte.\n"
            "app.py has been edited since this script was written. "
            "Do not force it -- send me the current file instead."
        )

    patched = text.replace(OLD, NEW, 1)

    diff = difflib.unified_diff(
        text.splitlines(keepends=True),
        patched.splitlines(keepends=True),
        fromfile="app.py (current)",
        tofile="app.py (patched)",
        n=2,
    )
    sys.stdout.writelines(diff)

    removed = len(text.splitlines()) - len(patched.splitlines())
    print(f"\n  net change: {removed} lines removed")

    if not args.apply:
        print("\n  DRY RUN. Nothing was written.")
        print("  To apply:  python fix_app_imports.py --apply")
        return

    shutil.copy2(APP, APP.with_suffix(".py.bak"))
    APP.write_text(patched, encoding="utf-8")
    print(f"\n  WRITTEN. Backup at {APP.with_suffix('.py.bak').name}")
    print("  Now verify:  python app.py test")


if __name__ == "__main__":
    main()
