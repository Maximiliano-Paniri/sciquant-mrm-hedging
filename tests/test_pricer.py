"""Unit tests for ``src.pricing.gbm_pricer``."""

from __future__ import annotations

import numpy as np
import pytest

from src.pricing.gbm_pricer import (
    BlackScholesPricer,
    FiniteDifferenceGreeks,
    MarketParams,
    MonteCarloGBMPricer,
    OptionContract,
    OptionType,
    PricingError,
    black_scholes_price,
)

S0, K, T, R, SIGMA, Q = 100.0, 100.0, 1.0, 0.05, 0.20, 0.0


def _bs(option_type: OptionType, q: float = Q) -> BlackScholesPricer:
    return BlackScholesPricer(
        MarketParams(rate=R, sigma=SIGMA, dividend_yield=q),
        OptionContract(strike=K, maturity=T, option_type=option_type),
    )


# --------------------------------------------------------------------------- #
# Black-Scholes closed form
# --------------------------------------------------------------------------- #
def test_bs_reference_prices() -> None:
    """Textbook values: S=K=100, T=1, r=5%, sigma=20% -> call 10.4506, put 5.5735."""
    assert float(_bs(OptionType.CALL).price(S0)) == pytest.approx(10.450584, abs=1e-5)
    assert float(_bs(OptionType.PUT).price(S0)) == pytest.approx(5.573526, abs=1e-5)


def test_put_call_parity_with_dividends() -> None:
    q = 0.02
    spots = np.linspace(60.0, 140.0, 41)
    call = _bs(OptionType.CALL, q).price(spots)
    put = _bs(OptionType.PUT, q).price(spots)
    parity = spots * np.exp(-q * T) - K * np.exp(-R * T)
    np.testing.assert_allclose(call - put, parity, atol=1e-10)


def test_reference_greeks_call() -> None:
    g = _bs(OptionType.CALL).greeks(S0)
    assert float(g.delta) == pytest.approx(0.636831, abs=1e-5)
    assert float(g.gamma) == pytest.approx(0.018762, abs=1e-5)
    assert float(g.vega) == pytest.approx(37.5240, abs=1e-3)
    assert float(g.theta) == pytest.approx(-6.4140, abs=1e-3)
    assert float(g.rho) == pytest.approx(53.2325, abs=1e-3)


def test_delta_parity_and_gamma_vega_symmetry() -> None:
    q = 0.03
    spots = np.linspace(70.0, 130.0, 25)
    gc = _bs(OptionType.CALL, q).greeks(spots)
    gp = _bs(OptionType.PUT, q).greeks(spots)
    np.testing.assert_allclose(gc.delta - gp.delta, np.exp(-q * T), atol=1e-12)
    np.testing.assert_allclose(gc.gamma, gp.gamma, atol=1e-12)
    np.testing.assert_allclose(gc.vega, gp.vega, atol=1e-10)


def test_analytical_greeks_match_finite_differences() -> None:
    """Independent replication: analytical vs bump-and-revalue (BS as pricing engine)."""
    for opt in (OptionType.CALL, OptionType.PUT):
        pricer = _bs(opt, q=0.01)
        spots = np.array([80.0, 95.0, 100.0, 110.0, 125.0])
        fd = FiniteDifferenceGreeks(pricer.price_state, spot_bump=1e-3)
        num = fd.compute(spots, SIGMA, R, T)
        ana = pricer.greeks(spots)
        np.testing.assert_allclose(num.delta, ana.delta, atol=1e-5)  # O(h^2) truncation
        np.testing.assert_allclose(num.gamma, ana.gamma, atol=1e-5)
        np.testing.assert_allclose(num.vega, ana.vega, atol=1e-3)
        np.testing.assert_allclose(num.theta, ana.theta, atol=1e-3)
        np.testing.assert_allclose(num.rho, ana.rho, atol=1e-3)


def test_expiry_behaviour() -> None:
    call = _bs(OptionType.CALL)
    spots = np.array([90.0, 100.0, 110.0])
    np.testing.assert_allclose(call.price(spots, tau=0.0), [0.0, 0.0, 10.0])
    g = call.greeks(spots, tau=0.0)
    np.testing.assert_allclose(g.delta, [0.0, 0.0, 1.0])
    np.testing.assert_allclose(g.gamma, 0.0)
    assert np.all(np.isfinite(g.theta))


def test_vectorization_shapes_and_tau_broadcast() -> None:
    spots = np.linspace(80.0, 120.0, 7)
    taus = np.linspace(0.1, 1.0, 7)
    prices = black_scholes_price(spots, K, taus, R, SIGMA, 0.0, OptionType.CALL)
    assert prices.shape == (7,)
    grid = black_scholes_price(spots[:, None], K, taus[None, :], R, SIGMA)
    assert grid.shape == (7, 7)
    assert float(_bs(OptionType.CALL).price(100.0)) == pytest.approx(10.450584, abs=1e-5)
    assert _bs(OptionType.CALL).price(spots).shape == spots.shape


def test_price_is_monotone_in_spot() -> None:
    spots = np.linspace(50.0, 150.0, 200)
    assert np.all(np.diff(_bs(OptionType.CALL).price(spots)) > 0.0)
    assert np.all(np.diff(_bs(OptionType.PUT).price(spots)) < 0.0)


# --------------------------------------------------------------------------- #
# Input validation
# --------------------------------------------------------------------------- #
def test_invalid_inputs_raise() -> None:
    with pytest.raises(PricingError):
        MarketParams(rate=R, sigma=0.0)
    with pytest.raises(PricingError):
        MarketParams(rate=float("nan"), sigma=SIGMA)
    with pytest.raises(PricingError):
        OptionContract(strike=-1.0, maturity=T)
    with pytest.raises(PricingError):
        OptionContract(strike=K, maturity=-0.1)
    with pytest.raises(PricingError):
        _bs(OptionType.CALL).price(-5.0)
    with pytest.raises(PricingError):
        _bs(OptionType.CALL).price(S0, tau=-1.0)
    with pytest.raises(PricingError):
        FiniteDifferenceGreeks(lambda s, v, r, t: s, spot_bump=0.0)
    with pytest.raises(PricingError):
        FiniteDifferenceGreeks(lambda s, v, r, t: s).compute(S0, SIGMA, R, 0.0)


def test_monte_carlo_constructor_validation() -> None:
    mkt, con = MarketParams(R, SIGMA), OptionContract(K, T)
    with pytest.raises(PricingError):
        MonteCarloGBMPricer(mkt, con, n_paths=1)
    with pytest.raises(PricingError):
        MonteCarloGBMPricer(mkt, con, n_paths=1001, antithetic=True)
    MonteCarloGBMPricer(mkt, con, n_paths=1001, antithetic=False)  # odd is fine


# --------------------------------------------------------------------------- #
# Monte Carlo
# --------------------------------------------------------------------------- #
def test_mc_price_consistent_with_black_scholes() -> None:
    """MC estimate must fall within 4 standard errors of the closed form."""
    for opt in (OptionType.CALL, OptionType.PUT):
        mc = MonteCarloGBMPricer(
            MarketParams(R, SIGMA, 0.01),
            OptionContract(K, T, opt),
            n_paths=400_000,
            seed=42,
        )
        spots = np.array([90.0, 100.0, 110.0])
        res = mc.price(spots)
        ref = _bs(opt, q=0.01).price(spots)
        assert res.price.shape == spots.shape
        assert np.all(np.abs(res.price - ref) < 4.0 * res.std_error)
        lo, hi = res.confidence_interval(0.99)
        assert np.all((lo <= ref) & (ref <= hi))


def test_mc_is_reproducible_with_seed() -> None:
    mkt, con = MarketParams(R, SIGMA), OptionContract(K, T)
    a = MonteCarloGBMPricer(mkt, con, n_paths=10_000, seed=7).price(S0).price
    b = MonteCarloGBMPricer(mkt, con, n_paths=10_000, seed=7).price(S0).price
    np.testing.assert_array_equal(a, b)


def test_antithetic_reduces_standard_error() -> None:
    mkt, con = MarketParams(R, SIGMA), OptionContract(K, T)
    n = 200_000
    se_anti = MonteCarloGBMPricer(mkt, con, n, antithetic=True, seed=1).price(S0).std_error
    se_plain = MonteCarloGBMPricer(mkt, con, n, antithetic=False, seed=1).price(S0).std_error
    assert float(se_anti) < float(se_plain)


def test_simulated_paths_shape_and_martingale_property() -> None:
    q = 0.02
    mc = MonteCarloGBMPricer(
        MarketParams(R, SIGMA, q), OptionContract(K, T), n_paths=200_000, seed=3
    )
    paths = mc.simulate_paths(S0, n_steps=52)
    assert paths.shape == (200_000, 53)
    np.testing.assert_array_equal(paths[:, 0], S0)
    assert np.all(paths > 0.0)
    # Risk-neutral: E[exp(-(r-q)T) S_T] = S_0
    disc = np.exp(-(R - q) * T) * paths[:, -1]
    se = disc.std(ddof=1) / np.sqrt(disc.size)
    assert abs(disc.mean() - S0) < 4.0 * se
    # Log-returns have the theoretical variance sigma^2 T
    log_ret = np.log(paths[:, -1] / S0)
    assert log_ret.var() == pytest.approx(SIGMA**2 * T, rel=0.02)


def test_mc_crn_greeks_close_to_analytical() -> None:
    mc = MonteCarloGBMPricer(
        MarketParams(R, SIGMA), OptionContract(K, T, OptionType.CALL), n_paths=400_000, seed=11
    )
    g_mc = mc.greeks_fd(S0)
    g_an = _bs(OptionType.CALL).greeks(S0)
    assert float(g_mc.delta) == pytest.approx(float(g_an.delta), abs=0.01)
    assert float(g_mc.vega) == pytest.approx(float(g_an.vega), rel=0.03)
    assert float(g_mc.rho) == pytest.approx(float(g_an.rho), rel=0.03)
    assert float(g_mc.gamma) == pytest.approx(float(g_an.gamma), abs=0.003)


def test_path_simulation_validation() -> None:
    mc = MonteCarloGBMPricer(MarketParams(R, SIGMA), OptionContract(K, T), n_paths=1000, seed=0)
    with pytest.raises(PricingError):
        mc.simulate_paths(-1.0, 10)
    with pytest.raises(PricingError):
        mc.simulate_paths(S0, 0)