# SciQuant MRM: Hybrid Model Risk & Dynamic Hedging Engine

Institutional-grade quantitative finance portfolio project combining exact
financial mathematics (stochastic calculus, Black-Scholes, Greeks) with numerical
methods and ML/RL under realistic constraints (transaction costs, heavy tails,
regime changes). No black boxes.

## Status

| Module | File | Status |
|---|---|---|
| 1. Pricing & Greeks | `src/pricing/gbm_pricer.py` | Done |
| 2. Model risk & stress testing | `src/risk/stress_testing.py` | Planned |
| 3. SciAI hedging | `src/hedging/sciai_hedger.py` | Planned |

## Quick start

```bash
pip install -r requirements.txt
pytest
```