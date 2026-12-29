"""Module 1 - Valuation under Geometric Brownian Motion (GBM).

This module provides three tightly coupled building blocks:

* :func:`black_scholes_price` / :class:`BlackScholesPricer` - closed-form
  Black-Scholes-Merton valuation and analytical Greeks (continuous dividend
  yield ``q``).
* :class:`MonteCarloGBMPricer` - fully vectorized Monte Carlo valuation using the
  *exact* log-normal solution of the GBM SDE, with antithetic variates,
  standard errors and confidence intervals.
* :class:`FiniteDifferenceGreeks` - model-agnostic bump-and-revalue Greeks.
  Used with Common Random Numbers (CRN) it gives a numerical Greek estimator
  that can be benchmarked against the analytical ones (a core Model Risk
  Management validation technique: independent replication of a model output).

The GBM dynamics under the risk-neutral measure are::

    dS_t = (r - q) S_t dt + sigma S_t dW_t

whose exact solution is::

    S_T = S_0 * exp((r - q - sigma^2 / 2) T + sigma sqrt(T) Z),   Z ~ N(0, 1)

Conventions
-----------
* ``vega`` is the derivative with respect to ``sigma`` (per 1.00 of vol, *not*
  per 1%).
* ``theta`` is the derivative with respect to calendar time (per year), i.e.
  ``-dV/dtau``.
* ``rho`` is the derivative with respect to the risk-free rate (per 1.00).
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Callable, Optional, Tuple

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.stats import norm

FloatArray = NDArray[np.float64]

#: Signature of a pricing function usable by :class:`FiniteDifferenceGreeks`:
#: ``f(spot, sigma, rate, tau) -> price`` (``spot`` is an array, rest scalars).
PriceFunction = Callable[[FloatArray, float, float, float], FloatArray]


# --------------------------------------------------------------------------- #
# Errors, enums and parameter containers
# --------------------------------------------------------------------------- #
class PricingError(ValueError):
    """Raised when pricing inputs are invalid or numerically inconsistent."""


class OptionType(str, Enum):
    """European vanilla option type."""

    CALL = "call"
    PUT = "put"

    @property
    def sign(self) -> float:
        """Return ``+1.0`` for calls and ``-1.0`` for puts (payoff multiplier)."""
        return 1.0 if self is OptionType.CALL else -1.0


@dataclass(frozen=True)
class MarketParams:
    """Risk-neutral GBM market parameters.

    Attributes:
        rate: Continuously compounded risk-free rate ``r``.
        sigma: Constant volatility ``sigma`` (must be strictly positive).
        dividend_yield: Continuous dividend yield ``q``.
    """

    rate: float
    sigma: float
    dividend_yield: float = 0.0

    def __post_init__(self) -> None:
        for name in ("rate", "sigma", "dividend_yield"):
            if not np.isfinite(getattr(self, name)):
                raise PricingError(f"'{name}' must be finite, got {getattr(self, name)!r}.")
        if self.sigma <= 0.0:
            raise PricingError(f"'sigma' must be strictly positive, got {self.sigma}.")


@dataclass(frozen=True)
class OptionContract:
    """European vanilla option contract.

    Attributes:
        strike: Strike price ``K`` (strictly positive).
        maturity: Time to maturity ``T`` in years (non-negative).
        option_type: :class:`OptionType.CALL` or :class:`OptionType.PUT`.
    """

    strike: float
    maturity: float
    option_type: OptionType = OptionType.CALL

    def __post_init__(self) -> None:
        if not np.isfinite(self.strike) or self.strike <= 0.0:
            raise PricingError(f"'strike' must be strictly positive, got {self.strike}.")
        if not np.isfinite(self.maturity) or self.maturity < 0.0:
            raise PricingError(f"'maturity' must be non-negative, got {self.maturity}.")
        if not isinstance(self.option_type, OptionType):
            raise PricingError("'option_type' must be an OptionType instance.")


@dataclass(frozen=True)
class Greeks:
    """First- and second-order sensitivities (arrays share the spot's shape)."""

    delta: FloatArray
    gamma: FloatArray
    vega: FloatArray
    theta: FloatArray
    rho: FloatArray


@dataclass(frozen=True)
class MonteCarloResult:
    """Monte Carlo price estimate with sampling-error diagnostics."""

    price: FloatArray
    std_error: FloatArray
    n_paths: int

    def confidence_interval(self, level: float = 0.95) -> Tuple[FloatArray, FloatArray]:
        """Return the two-sided normal confidence interval at ``level``."""
        if not 0.0 < level < 1.0:
            raise PricingError(f"'level' must lie in (0, 1), got {level}.")
        z = norm.ppf(0.5 + 0.5 * level)
        return self.price - z * self.std_error, self.price + z * self.std_error


# --------------------------------------------------------------------------- #
# Input helpers
# --------------------------------------------------------------------------- #
def _as_positive_spot(spot: ArrayLike) -> FloatArray:
    """Convert ``spot`` to a float array and validate that it is positive/finite."""
    arr = np.asarray(spot, dtype=np.float64)
    if not np.all(np.isfinite(arr)) or np.any(arr <= 0.0):
        raise PricingError("'spot' must contain only finite, strictly positive values.")
    return arr


def _as_tau(tau: ArrayLike) -> FloatArray:
    """Convert time-to-maturity to a float array and validate that it is >= 0."""
    arr = np.asarray(tau, dtype=np.float64)
    if not np.all(np.isfinite(arr)) or np.any(arr < 0.0):
        raise PricingError("'tau' must contain only finite, non-negative values.")
    return arr


# --------------------------------------------------------------------------- #
# Black-Scholes-Merton (closed form)
# --------------------------------------------------------------------------- #
def _bs_d1_d2(
    spot: FloatArray, strike: float, tau: FloatArray, rate: float, sigma: float, q: float
) -> Tuple[FloatArray, FloatArray, FloatArray]:
    """Return ``(d1, d2, sqrt_tau)`` with a safe placeholder where ``tau == 0``."""
    tau_safe = np.where(tau > 0.0, tau, 1.0)
    sqrt_tau = np.sqrt(tau_safe)
    d1 = (np.log(spot / strike) + (rate - q + 0.5 * sigma**2) * tau_safe) / (sigma * sqrt_tau)
    return d1, d1 - sigma * sqrt_tau, sqrt_tau


def black_scholes_price(
    spot: ArrayLike,
    strike: float,
    tau: ArrayLike,
    rate: float,
    sigma: float,
    dividend_yield: float = 0.0,
    option_type: OptionType = OptionType.CALL,
) -> FloatArray:
    """Black-Scholes-Merton price of a European option (vectorized).

    ``spot`` and ``tau`` broadcast against each other. At ``tau == 0`` the
    intrinsic value is returned.

    Args:
        spot: Underlying price(s) ``S``.
        strike: Strike ``K``.
        tau: Time(s) to maturity in years.
        rate: Risk-free rate ``r``.
        sigma: Volatility ``sigma``.
        dividend_yield: Continuous dividend yield ``q``.
        option_type: Call or put.

    Returns:
        Array of option prices with the broadcast shape of ``spot`` and ``tau``.

    Raises:
        PricingError: On invalid inputs.
    """
    s, t = np.broadcast_arrays(_as_positive_spot(spot), _as_tau(tau))
    MarketParams(rate=rate, sigma=sigma, dividend_yield=dividend_yield)  # validation
    OptionContract(strike=strike, maturity=0.0, option_type=option_type)  # validation

    phi = option_type.sign
    d1, d2, _ = _bs_d1_d2(s, strike, t, rate, sigma, dividend_yield)
    disc_s = s * np.exp(-dividend_yield * t)
    disc_k = strike * np.exp(-rate * t)
    live = phi * (disc_s * norm.cdf(phi * d1) - disc_k * norm.cdf(phi * d2))
    intrinsic = np.maximum(phi * (s - strike), 0.0)
    return np.where(t > 0.0, live, intrinsic)


class BlackScholesPricer:
    """Closed-form pricer and analytical Greeks for a European option.

    Args:
        market: Risk-neutral market parameters.
        contract: Option contract specification.
    """

    def __init__(self, market: MarketParams, contract: OptionContract) -> None:
        self.market = market
        self.contract = contract

    def _tau(self, spot: FloatArray, tau: Optional[ArrayLike]) -> FloatArray:
        t = self.contract.maturity if tau is None else tau
        return np.broadcast_to(_as_tau(t), spot.shape).astype(np.float64)

    def price(self, spot: ArrayLike, tau: Optional[ArrayLike] = None) -> FloatArray:
        """Option price. ``tau`` defaults to the contract maturity."""
        s = _as_positive_spot(spot)
        return black_scholes_price(
            s,
            self.contract.strike,
            self._tau(s, tau),
            self.market.rate,
            self.market.sigma,
            self.market.dividend_yield,
            self.contract.option_type,
        )

    def greeks(self, spot: ArrayLike, tau: Optional[ArrayLike] = None) -> Greeks:
        """Analytical Greeks (vectorized over ``spot`` and ``tau``).

        At ``tau == 0``: delta is the payoff indicator and all other Greeks are 0.
        """
        s = _as_positive_spot(spot)
        t = self._tau(s, tau)
        k, r, vol, q = (
            self.contract.strike,
            self.market.rate,
            self.market.sigma,
            self.market.dividend_yield,
        )
        phi = self.contract.option_type.sign
        d1, d2, sqrt_t = _bs_d1_d2(s, k, t, r, vol, q)

        disc_q = np.exp(-q * t)
        disc_r = np.exp(-r * t)
        pdf_d1 = norm.pdf(d1)

        delta = phi * disc_q * norm.cdf(phi * d1)
        gamma = disc_q * pdf_d1 / (s * vol * sqrt_t)
        vega = s * disc_q * pdf_d1 * sqrt_t
        theta = (
            -s * disc_q * pdf_d1 * vol / (2.0 * sqrt_t)
            - phi * r * k * disc_r * norm.cdf(phi * d2)
            + phi * q * s * disc_q * norm.cdf(phi * d1)
        )
        rho = phi * k * t * disc_r * norm.cdf(phi * d2)

        live = t > 0.0
        expiry_delta = np.where(phi * (s - k) > 0.0, phi, 0.0)
        zeros = np.zeros_like(s)
        return Greeks(
            delta=np.where(live, delta, expiry_delta),
            gamma=np.where(live, gamma, zeros),
            vega=np.where(live, vega, zeros),
            theta=np.where(live, theta, zeros),
            rho=np.where(live, rho, zeros),
        )

    def price_state(self, spot: FloatArray, sigma: float, rate: float, tau: float) -> FloatArray:
        """Price under overridden ``(sigma, rate, tau)``; used for finite differences."""
        return black_scholes_price(
            spot,
            self.contract.strike,
            tau,
            rate,
            sigma,
            self.market.dividend_yield,
            self.contract.option_type,
        )


# --------------------------------------------------------------------------- #
# Finite-difference Greeks (model-agnostic)
# --------------------------------------------------------------------------- #
class FiniteDifferenceGreeks:
    """Central-difference (bump-and-revalue) Greeks for any pricing function.

    For Monte Carlo pricers the supplied ``price_fn`` **must** reuse the same
    random draws across calls (Common Random Numbers); otherwise the difference
    quotients are dominated by sampling noise.

    Args:
        price_fn: Callable ``f(spot, sigma, rate, tau) -> price``.
        spot_bump: Relative spot bump ``h_S / S``.
        vol_bump: Absolute volatility bump.
        rate_bump: Absolute rate bump.
        time_bump: Absolute time bump in years (clipped to ``tau / 2``).
    """

    def __init__(
        self,
        price_fn: PriceFunction,
        spot_bump: float = 1e-2,
        vol_bump: float = 1e-3,
        rate_bump: float = 1e-4,
        time_bump: float = 1.0 / 365.0,
    ) -> None:
        for name, value in (
            ("spot_bump", spot_bump),
            ("vol_bump", vol_bump),
            ("rate_bump", rate_bump),
            ("time_bump", time_bump),
        ):
            if not np.isfinite(value) or value <= 0.0:
                raise PricingError(f"'{name}' must be strictly positive, got {value}.")
        self.price_fn = price_fn
        self.spot_bump = spot_bump
        self.vol_bump = vol_bump
        self.rate_bump = rate_bump
        self.time_bump = time_bump

    def compute(self, spot: ArrayLike, sigma: float, rate: float, tau: float) -> Greeks:
        """Estimate all Greeks at ``(spot, sigma, rate, tau)``.

        Raises:
            PricingError: If ``tau <= 0`` (finite differences in time are undefined).
        """
        s = _as_positive_spot(spot)
        if tau <= 0.0:
            raise PricingError("Finite-difference Greeks require tau > 0.")
        f = self.price_fn

        hs = self.spot_bump * s
        hv, hr = self.vol_bump, self.rate_bump
        ht = min(self.time_bump, 0.5 * tau)

        base = f(s, sigma, rate, tau)
        up, dn = f(s + hs, sigma, rate, tau), f(s - hs, sigma, rate, tau)

        delta = (up - dn) / (2.0 * hs)
        gamma = (up - 2.0 * base + dn) / hs**2
        vega = (f(s, sigma + hv, rate, tau) - f(s, sigma - hv, rate, tau)) / (2.0 * hv)
        rho = (f(s, sigma, rate + hr, tau) - f(s, sigma, rate - hr, tau)) / (2.0 * hr)
        theta = -(f(s, sigma, rate, tau + ht) - f(s, sigma, rate, tau - ht)) / (2.0 * ht)
        return Greeks(delta=delta, gamma=gamma, vega=vega, theta=theta, rho=rho)


# --------------------------------------------------------------------------- #
# Monte Carlo under exact GBM
# --------------------------------------------------------------------------- #
class MonteCarloGBMPricer:
    """Vectorized Monte Carlo pricer for European options under GBM.

    Terminal prices are sampled from the exact log-normal solution (no time
    discretization bias). Antithetic variates halve the number of independent
    draws and reduce variance for monotone payoffs.

    Args:
        market: Risk-neutral market parameters.
        contract: Option contract specification.
        n_paths: Number of simulated paths (must be even if ``antithetic``).
        antithetic: Whether to use antithetic variates.
        seed: Seed for the ``numpy.random.Generator`` (reproducibility).
    """

    def __init__(
        self,
        market: MarketParams,
        contract: OptionContract,
        n_paths: int = 200_000,
        antithetic: bool = True,
        seed: Optional[int] = None,
    ) -> None:
        if not isinstance(n_paths, (int, np.integer)) or n_paths < 2:
            raise PricingError(f"'n_paths' must be an integer >= 2, got {n_paths!r}.")
        if antithetic and n_paths % 2 != 0:
            raise PricingError("'n_paths' must be even when antithetic variates are used.")
        self.market = market
        self.contract = contract
        self.n_paths = int(n_paths)
        self.antithetic = antithetic
        self._rng = np.random.default_rng(seed)

    # -- random numbers ----------------------------------------------------- #
    def draw_normals(self, shape_tail: Tuple[int, ...] = ()) -> FloatArray:
        """Draw standard normals of shape ``(n_paths, *shape_tail)``.

        With antithetic variates the second half of the first axis is the exact
        negation of the first half.
        """
        if self.antithetic:
            half = self.rng_draw((self.n_paths // 2, *shape_tail))
            return np.concatenate([half, -half], axis=0)
        return self.rng_draw((self.n_paths, *shape_tail))

    def rng_draw(self, shape: Tuple[int, ...]) -> FloatArray:
        """Draw i.i.d. standard normals of the given shape."""
        return self._rng.standard_normal(shape)

    # -- simulation --------------------------------------------------------- #
    @staticmethod
    def terminal_prices(
        spot: FloatArray, sigma: float, rate: float, q: float, tau: float, z: FloatArray
    ) -> FloatArray:
        """Exact GBM terminal prices, shape ``(n_paths, n_spots)``.

        Args:
            spot: 1-D array of initial prices.
            z: Standard normal draws of shape ``(n_paths,)``.
        """
        drift = (rate - q - 0.5 * sigma**2) * tau
        diffusion = sigma * np.sqrt(tau) * z
        return spot[None, :] * np.exp(drift + diffusion)[:, None]

    def simulate_paths(
        self, spot: float, n_steps: int, horizon: Optional[float] = None
    ) -> FloatArray:
        """Simulate full GBM paths with the exact one-step transition.

        Args:
            spot: Initial price ``S_0``.
            n_steps: Number of time steps.
            horizon: Simulation horizon in years (defaults to contract maturity).

        Returns:
            Array of shape ``(n_paths, n_steps + 1)`` with ``S_0`` in column 0.
        """
        if spot <= 0.0 or not np.isfinite(spot):
            raise PricingError("'spot' must be finite and strictly positive.")
        if n_steps < 1:
            raise PricingError("'n_steps' must be >= 1.")
        t_end = self.contract.maturity if horizon is None else horizon
        if t_end <= 0.0:
            raise PricingError("Path simulation requires a strictly positive horizon.")

        dt = t_end / n_steps
        r, q, vol = self.market.rate, self.market.dividend_yield, self.market.sigma
        z = self.draw_normals((n_steps,))
        log_increments = (r - q - 0.5 * vol**2) * dt + vol * np.sqrt(dt) * z
        log_paths = np.cumsum(log_increments, axis=1)
        paths = spot * np.exp(log_paths)
        return np.concatenate([np.full((self.n_paths, 1), spot), paths], axis=1)

    # -- pricing ------------------------------------------------------------ #
    def _payoff_mean_and_se(self, payoff: FloatArray) -> Tuple[FloatArray, FloatArray]:
        """Mean and standard error of a ``(n_paths, n_spots)`` payoff matrix."""
        if self.antithetic:
            half = self.n_paths // 2
            pair_means = 0.5 * (payoff[:half] + payoff[half:])
            return pair_means.mean(axis=0), pair_means.std(axis=0, ddof=1) / np.sqrt(half)
        return payoff.mean(axis=0), payoff.std(axis=0, ddof=1) / np.sqrt(self.n_paths)

    def price_with_draws(
        self, spot: FloatArray, sigma: float, rate: float, tau: float, z: FloatArray
    ) -> MonteCarloResult:
        """Price using externally supplied draws ``z`` (enables CRN)."""
        s = _as_positive_spot(spot)
        flat = s.reshape(-1)
        st = self.terminal_prices(flat, sigma, rate, self.market.dividend_yield, tau, z)
        payoff = np.maximum(self.contract.option_type.sign * (st - self.contract.strike), 0.0)
        mean, se = self._payoff_mean_and_se(payoff)
        disc = np.exp(-rate * tau)
        return MonteCarloResult(
            price=(disc * mean).reshape(s.shape),
            std_error=(disc * se).reshape(s.shape),
            n_paths=self.n_paths,
        )

    def price(self, spot: ArrayLike, tau: Optional[float] = None) -> MonteCarloResult:
        """Monte Carlo price (vectorized over ``spot``) with standard error."""
        t = self.contract.maturity if tau is None else float(tau)
        if t < 0.0:
            raise PricingError("'tau' must be non-negative.")
        z = self.draw_normals()
        return self.price_with_draws(
            _as_positive_spot(spot), self.market.sigma, self.market.rate, t, z
        )

    def greeks_fd(
        self, spot: ArrayLike, tau: Optional[float] = None, **bump_kwargs: float
    ) -> Greeks:
        """Finite-difference Greeks using Common Random Numbers.

        One set of draws is generated and reused for every bumped revaluation.
        Note: bump-and-revalue on a kinked payoff yields noisy gamma; prefer the
        default (1%) spot bump over smaller values.
        """
        t = self.contract.maturity if tau is None else float(tau)
        z = self.draw_normals()

        def crn_price(s: FloatArray, sigma: float, rate: float, tau_: float) -> FloatArray:
            return self.price_with_draws(s, sigma, rate, tau_, z).price

        fd = FiniteDifferenceGreeks(crn_price, **bump_kwargs)
        return fd.compute(spot, self.market.sigma, self.market.rate, t)