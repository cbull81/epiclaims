"""SIR transmission model fit by maximum likelihood to one epidemic wave.

Model
-----
Latent dynamics (deterministic, fractions of a closed population of size ``N``)::

    ds/dt = -beta * s * i
    di/dt =  beta * s * i - gamma * i
    dc/dt =  beta * s * i            (cumulative infections)

with ``gamma = 1 / infectious_period_days`` and ``R0 = beta / gamma``. The
initial state is ``s(0) = susceptible_fraction * (1 - i0)``, ``i(0) = i0``.
The ODE is integrated with a daily fourth-order Runge-Kutta step.

Observation model: each bin ``t`` (week, day or month) covers days
``[a_t, b_t)``, and the case count is::

    y_t ~ NegativeBinomial(mean = rho * N * (c(b_t) - c(a_t)), size = k)

``rho`` is the **ascertainment fraction**: the share of infections that become
a case in the claims data (seek care, are coded, and so on). ``k`` absorbs
over-dispersion relative to Poisson. If the data show no over-dispersion, the
estimate of ``k`` runs to its upper bound (``K_MAX``). The fit then switches to
the Poisson limit (``k = inf``) and reports uncertainty for the other three
parameters, rather than returning a degenerate Hessian.

Estimated: ``R0``, ``rho``, ``i0`` and ``k``, by maximizing the likelihood on
unconstrained scales (log / logit) with L-BFGS-B from several starting
points. Standard errors come from the inverse numerical Hessian on those
scales; confidence intervals are built there and back-transformed.

Fixed by the user, with no defaults:

* ``population`` – ``N``, the population the cases arise from (e.g.
  enrollees in the stratum). Like rates, this is a denominator you supply.
* ``infectious_period_days`` – ``1/gamma``. It is not identifiable from case
  counts alone (only the growth rate is), so it must come from the
  literature, like the reinfection window in a case definition. Cite your
  source.

Interpretation caveats
----------------------
* **One wave.** The model has no waning immunity or seasonal forcing. Fit it
  to a single epidemic wave, e.g. one season (:func:`season_window`).
* **Open population.** Medicare beneficiaries are infected by, and infect,
  people outside the claims population. ``R0`` here summarizes the shape of
  the observed epidemic curve in that population. It is not an estimate of
  the population-wide basic reproduction number.
* **Weak identification.** ``rho`` and ``susceptible_fraction`` trade off
  almost perfectly (both scale the final size), so ``susceptible_fraction``
  is fixed (default 1, a fully susceptible population). ``rho`` should be
  read *conditional on* that choice. Check the confidence intervals; very wide
  ones mean the data do not pin a parameter down.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ._series import bin_lengths_days, future_index

_PARAM_NAMES = ("R0", "rho", "i0", "k")
#: Upper bound on the negative-binomial size; at the bound the fit uses Poisson.
K_MAX = 1e4
#: Box constraints on (log R0, logit rho, logit i0, log k).
_BOUNDS = [(np.log(0.2), np.log(30.0)), (-15.0, 15.0), (-25.0, -0.5), (np.log(0.05), np.log(K_MAX))]


def _expit(x):
    from scipy.special import expit

    return expit(x)


def _logit(p):
    return np.log(p / (1.0 - p))


def _to_natural(theta: np.ndarray) -> dict[str, float]:
    return {
        "R0": float(np.exp(theta[0])),
        "rho": float(_expit(theta[1])),
        "i0": float(_expit(theta[2])),
        "k": float(np.exp(theta[3])) if len(theta) > 3 else float("inf"),
    }


def _to_theta(R0, rho, i0, k) -> np.ndarray:
    return np.array([np.log(R0), _logit(rho), _logit(i0), np.log(k)])


def sir_cumulative_infections(
    R0: float, gamma: float, i0: float, susceptible_fraction: float, n_days: int
) -> np.ndarray:
    """Cumulative infections ``c(t)`` (fraction of N) at days ``0..n_days``."""
    beta = R0 * gamma
    s = susceptible_fraction * (1.0 - i0)
    i = i0
    c = np.empty(n_days + 1)
    c[0] = 0.0
    cum = 0.0

    def f(s, i):
        inf = beta * s * i
        return -inf, inf - gamma * i, inf

    for d in range(n_days):
        k1 = f(s, i)
        k2 = f(s + 0.5 * k1[0], i + 0.5 * k1[1])
        k3 = f(s + 0.5 * k2[0], i + 0.5 * k2[1])
        k4 = f(s + k3[0], i + k3[1])
        s += (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0]) / 6
        i += (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1]) / 6
        cum += (k1[2] + 2 * k2[2] + 2 * k3[2] + k4[2]) / 6
        s, i = max(s, 0.0), max(i, 0.0)
        c[d + 1] = cum
    return c


def _expected_counts(params, gamma, s0, population, lengths) -> np.ndarray:
    edges = np.concatenate([[0], np.cumsum(lengths)])
    c = sir_cumulative_infections(params["R0"], gamma, params["i0"], s0, int(edges[-1]))
    return params["rho"] * population * np.diff(c[edges])


def _nb_logpmf(y, mu, k):
    from scipy.special import gammaln

    mu = np.maximum(mu, 1e-10)
    if not np.isfinite(k):  # Poisson limit
        return y * np.log(mu) - mu - gammaln(y + 1)
    return (
        gammaln(y + k) - gammaln(k) - gammaln(y + 1)
        + k * np.log(k / (k + mu)) + y * np.log(mu / (k + mu))
    )


@dataclass
class SIRFit:
    """A fitted SIR model. See the module docstring for the model and caveats."""

    series: pd.Series
    population: float
    infectious_period_days: float
    susceptible_fraction: float
    params: dict[str, float]
    theta: np.ndarray = field(repr=False)
    cov: np.ndarray | None = field(repr=False)
    loglik: float = float("nan")
    converged: bool = True

    @property
    def gamma(self) -> float:
        return 1.0 / self.infectious_period_days

    @property
    def observation(self) -> str:
        """``"negbin"`` or ``"poisson"`` (when over-dispersion was not detected)."""
        return "poisson" if len(self.theta) == 3 else "negbin"

    @property
    def aic(self) -> float:
        return 2 * len(self.theta) - 2 * self.loglik

    @property
    def _lengths(self) -> np.ndarray:
        return bin_lengths_days(self.series.index, self.series.attrs["freq"])

    def expected(self, steps_ahead: int = 0, params: dict | None = None) -> np.ndarray:
        lengths = self._lengths
        if steps_ahead:
            fut = future_index(self.series.index, self.series.attrs["freq"], steps_ahead)
            lengths = np.concatenate([lengths, bin_lengths_days(fut, self.series.attrs["freq"])])
        return _expected_counts(params or self.params, self.gamma, self.susceptible_fraction, self.population, lengths)

    def conf_int(self, level: float = 0.95) -> pd.DataFrame:
        """Wald intervals on the log/logit scale, back-transformed."""
        from scipy.stats import norm

        z = norm.ppf(0.5 + level / 2)
        m = len(self.theta)
        se = np.sqrt(np.diag(self.cov)) if self.cov is not None else np.full(m, np.nan)
        lo, hi = _to_natural(self.theta - z * se), _to_natural(self.theta + z * se)
        if m == 3:
            se = np.append(se, np.nan)
        return pd.DataFrame(
            {
                "estimate": [self.params[n] for n in _PARAM_NAMES],
                "lower": [lo[n] for n in _PARAM_NAMES],
                "upper": [hi[n] for n in _PARAM_NAMES],
                "se_transformed": se,
            },
            index=pd.Index(_PARAM_NAMES, name="parameter"),
        )

    def summary(self) -> pd.Series:
        """Derived epidemic quantities on the fitted (deterministic) curve."""
        mu = self.expected()
        days = int(self._lengths.sum())
        c = sir_cumulative_infections(self.params["R0"], self.gamma, self.params["i0"], self.susceptible_fraction, 3 * days)
        return pd.Series(
            {
                "R0": self.params["R0"],
                "ascertainment_rho": self.params["rho"],
                "peak_period": self.series.index[int(np.argmax(mu))],
                "infection_attack_rate_in_window": c[days],
                "final_infection_attack_rate": c[-1],
                "expected_cases_in_window": mu.sum(),
                "observed_cases_in_window": int(self.series.sum()),
                "observation_model": self.observation,
                "loglik": self.loglik,
                "aic": self.aic,
            }
        )

    def _draw(self, steps_ahead: int, n_draws: int, level: float, seed) -> tuple[np.ndarray, np.ndarray]:
        rng = np.random.default_rng(seed)
        if self.cov is not None:
            thetas = rng.multivariate_normal(self.theta, self.cov, size=n_draws)
            # keep draws inside the parameter space the fit was constrained to
            b = np.array(_BOUNDS[: len(self.theta)])
            thetas = np.clip(thetas, b[:, 0], b[:, 1])
        else:
            thetas = np.repeat(self.theta[None, :], n_draws, axis=0)
        sims = []
        for th in thetas:
            p = _to_natural(th)
            mu = np.maximum(self.expected(steps_ahead, p), 1e-10)
            if np.isfinite(p["k"]):
                sims.append(rng.negative_binomial(p["k"], p["k"] / (p["k"] + mu)))
            else:
                sims.append(rng.poisson(mu))
        sims = np.asarray(sims)
        a = (1 - level) / 2
        return np.quantile(sims, a, axis=0), np.quantile(sims, 1 - a, axis=0)

    def fitted(self, level: float = 0.9, n_draws: int = 500, seed: int | None = 0) -> pd.DataFrame:
        """Observed vs expected counts in the fit window, with a predictive
        interval (parameter uncertainty + negative-binomial noise)."""
        lo, hi = self._draw(0, n_draws, level, seed)
        return pd.DataFrame(
            {
                "period_start": self.series.index,
                "observed": self.series.to_numpy(),
                "expected": self.expected(),
                "lower": lo,
                "upper": hi,
            }
        )

    def forecast(self, steps: int, level: float = 0.9, n_draws: int = 500, seed: int | None = 0) -> pd.DataFrame:
        """Project the fitted epidemic ``steps`` bins past the fit window."""
        n = len(self.series)
        mu = self.expected(steps)[n:]
        lo, hi = self._draw(steps, n_draws, level, seed)
        return pd.DataFrame(
            {
                "period_start": future_index(self.series.index, self.series.attrs["freq"], steps),
                "median": mu,  # deterministic curve; NB median ~ mean for moderate counts
                "lower": lo[n:],
                "upper": hi[n:],
                "level": level,
            }
        )


def fit_sir(
    series: pd.Series,
    population: float,
    infectious_period_days: float,
    *,
    start: str | pd.Timestamp | None = None,
    end: str | pd.Timestamp | None = None,
    susceptible_fraction: float = 1.0,
    starts: int = 12,
    seed: int | None = 0,
) -> SIRFit:
    """Fit an SIR model to one epidemic wave of a count series.

    Parameters
    ----------
    series
        Regular count series (:func:`epiclaims.models.to_series`).
    population
        Population size ``N`` the cases arise from. Required.
    infectious_period_days
        Mean infectious period, ``1/gamma``, from the literature. Required.
    start, end
        Fit window (one wave), e.g. from :func:`season_window`.
    susceptible_fraction
        Fraction susceptible at ``start`` (fixed, default 1). See the module
        caveats on identifiability.
    starts
        Number of random multi-start initializations (plus one heuristic start).

    Returns
    -------
    SIRFit
    """
    from scipy.optimize import minimize
    from statsmodels.tools.numdiff import approx_hess

    if population <= 0 or infectious_period_days <= 0:
        raise ValueError("population and infectious_period_days must be positive")
    if not 0 < susceptible_fraction <= 1:
        raise ValueError("susceptible_fraction must be in (0, 1]")
    s = series.loc[start:end] if (start is not None or end is not None) else series
    s = s.copy()
    s.attrs = dict(series.attrs)
    if len(s) < 6:
        raise ValueError("need at least 6 bins in the fit window")
    y = s.to_numpy(dtype=float)
    if y.sum() == 0:
        raise ValueError("no cases in the fit window")
    gamma = 1.0 / infectious_period_days
    lengths = bin_lengths_days(s.index, s.attrs["freq"])

    def make_nll(poisson: bool):
        def nll(theta):
            th = theta if not poisson else np.append(theta, np.inf)
            p = _to_natural(th) if not poisson else {**_to_natural(theta), "k": float("inf")}
            mu = _expected_counts(p, gamma, susceptible_fraction, population, lengths)
            val = -_nb_logpmf(y, mu, p["k"]).sum()
            return val if np.isfinite(val) else 1e12
        return nll

    # heuristic start: ascertained attack rate ~ observed total / N
    rng = np.random.default_rng(seed)
    total_rate = y.sum() / population
    inits = [_to_theta(1.5, min(0.5, max(total_rate * 2, 1e-4)), min(0.1, max(y[0], 1) / (population * 0.1)), 5.0)]
    for _ in range(starts):
        R0 = rng.uniform(1.05, 4.0)
        rho = float(np.clip(total_rate / rng.uniform(0.05, 0.8), 1e-5, 0.99))
        i0 = float(np.clip(10 ** rng.uniform(-7, -3), 1e-9, 0.1))
        inits.append(_to_theta(R0, rho, i0, 10 ** rng.uniform(-0.5, 1.5)))
    inits = [np.clip(th, [b[0] for b in _BOUNDS], [b[1] for b in _BOUNDS]) for th in inits]

    nb_nll = make_nll(False)
    best = None
    for th0 in inits:
        res = minimize(nb_nll, th0, method="L-BFGS-B", bounds=_BOUNDS)
        if best is None or res.fun < best.fun:
            best = res
    theta, nll, bounds = best.x, nb_nll, _BOUNDS
    if theta[3] >= _BOUNDS[3][1] - 1e-3:
        # no detectable over-dispersion: refit in the Poisson limit
        nll, bounds = make_nll(True), _BOUNDS[:3]
        best = minimize(nll, theta[:3], method="L-BFGS-B", bounds=bounds)
        theta = best.x

    cov = None
    at_bound = [i for i, (lo, hi) in enumerate(bounds) if theta[i] <= lo + 1e-3 or theta[i] >= hi - 1e-3]
    if at_bound:
        names = [_PARAM_NAMES[i] for i in at_bound]
        warnings.warn(f"estimate at a boundary for {names}: no standard errors (check the fit window and inputs)")
    else:
        try:
            cov = np.linalg.inv(approx_hess(theta, nll))
            if not np.all(np.isfinite(cov)) or np.any(np.diag(cov) <= 0):
                raise np.linalg.LinAlgError
        except np.linalg.LinAlgError:
            warnings.warn("Hessian not positive definite: parameters poorly identified; no standard errors")
            cov = None
    return SIRFit(
        series=s, population=population, infectious_period_days=infectious_period_days,
        susceptible_fraction=susceptible_fraction, params=_to_natural(theta), theta=theta,
        cov=cov, loglik=-best.fun, converged=bool(best.success),
    )


def simulate_sir(
    population: float,
    R0: float,
    infectious_period_days: float,
    rho: float,
    i0: float,
    k: float = 20.0,
    *,
    start: str = "2022-10-02",
    periods: int = 33,
    freq: str = "week",
    susceptible_fraction: float = 1.0,
    seed: int | None = 0,
) -> pd.Series:
    """Simulate SYNTHETIC case counts from the SIR observation model.

    For testing parameter recovery and teaching. **Output is synthetic.**
    """
    from ._series import _PANDAS_FREQ

    index = pd.date_range(pd.Timestamp(start), periods=periods, freq=_PANDAS_FREQ[freq])
    mu = _expected_counts(
        {"R0": R0, "rho": rho, "i0": i0}, 1.0 / infectious_period_days, susceptible_fraction,
        population, bin_lengths_days(index, freq),
    )
    rng = np.random.default_rng(seed)
    y = rng.negative_binomial(k, k / (k + np.maximum(mu, 1e-10)))
    s = pd.Series(y.astype("int64"), index=index, name="count")
    s.index.name = "period_start"
    s.attrs.update(freq=freq, synthetic=True)
    return s
