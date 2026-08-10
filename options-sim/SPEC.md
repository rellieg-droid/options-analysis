# Spec: Options Insurance Simulator

## Objective
A Python tool for **understanding** how PUT and CALL options behave, by running
scenarios and reading the numbers. Not a trading tool, not a UI product.

Success = being able to answer, without looking anything up:
- What does a put actually protect against, and what does the protection cost?
- Where does a position break even, and why?
- What changes when volatility or time to expiry changes?

## Assumptions
1. European-style exercise, payoff evaluated at expiry only (no early exercise).
2. US contract size: 1 contract = 100 shares.
3. No commissions, no dividends, no taxes, no margin requirements.
4. Single underlying at a time.
5. Output is terminal text plus optional matplotlib charts. No web UI.

## Tech Stack
- Python 3.11+
- numpy (payoff math), pytest (tests)
- Phase 2: yfinance or a similar free source for prices and option chains
- Phase 3: matplotlib for payoff charts

## Commands
```
Test:  python -m pytest -q
Demo:  python demo.py
```

## Project Structure
```
options_sim/payoff.py    → Leg, Strategy, ready-made strategies (DONE)
options_sim/pricing.py   → Black-Scholes + greeks (TODO)
options_sim/market.py    → live prices + option chain fetch (TODO)
tests/                   → pytest, one file per module
demo.py                  → terminal scenario runner
```

## Testing Strategy
Every payoff and pricing function gets tests with hand-checked numbers.
Known-answer checks: a long call at strike + premium must be exactly zero;
a protective put's max loss must equal (strike - entry - premium) x shares.
No mocking of math. Network code gets a cached fixture, never a live call in tests.

## Boundaries
- Always: hand-verify expected values before writing a test, run tests before committing
- Ask first: adding a dependency, switching data provider
- Never: hardcode API keys, present simulated results as trading advice

## Success Criteria
- [x] Payoff engine handles long/short call, put, and stock in any combination
- [x] Breakevens, max profit, max loss computed for arbitrary strategies
- [ ] Black-Scholes premium + delta/gamma/theta/vega
- [ ] Real prices pulled for a chosen ticker
- [ ] Scenario runner: same strategy across a range of volatilities and expiries

## Open Questions
1. Data source: yfinance is free but its option chains are unreliable and
   frequently break. Alternatives: Polygon.io free tier, Alpha Vantage, Finnhub.
   Decision needed before market.py.
2. Where do premiums come from in learning scenarios: real chain data, or
   Black-Scholes with a volatility you set by hand? The second teaches more.

## Next Tasks
- [ ] pricing.py: Black-Scholes call/put + greeks
  - Acceptance: put-call parity holds; ATM call delta lands near 0.5
  - Verify: `pytest tests/test_pricing.py`
- [ ] scenarios.py: same strategy, varying vol and days to expiry, printed as a table
  - Acceptance: shows how premium decays as expiry approaches
- [ ] market.py: fetch spot price for a ticker, cache to disk
  - Acceptance: works offline from cache, never called during tests
