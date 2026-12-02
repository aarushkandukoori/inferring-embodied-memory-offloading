'''Maximum-likelihood and grid-posterior fitting of theta for the toy model.

Reference implementation of a research PROPOSAL, intended for SYNTHETIC data
generated from known parameters (parameter-recovery checks). Stdlib only: a
small Nelder-Mead optimiser over log-parameters is included.
'''
from __future__ import annotations

import itertools
import math
import random
from typing import Callable

from src.toy_model.analytic import PARAM_NAMES, ToyParams, error_variance, p_embodied

EPS = 1e-9
LOG_BOUND = 20.0


def neg_log_lik(params: ToyParams, trials: list[dict], use_errors: bool = True) -> float:
    '''Negative log-likelihood of strategy choices (+ Gaussian report errors if use_errors).'''
    total = 0.0
    for tr in trials:
        T = tr['delay']
        pe = min(max(p_embodied(T, params), EPS), 1.0 - EPS)
        total -= math.log(pe) if tr['strategy'] == 'embodied' else math.log(1.0 - pe)
        if use_errors:
            var = error_variance(tr['strategy'], T, params)
            if not math.isfinite(var) or var <= 0:
                return math.inf
            total += 0.5 * (math.log(2.0 * math.pi * var) + tr['report_error'] ** 2 / var)
    return total


def nelder_mead(
    f: Callable[[list[float]], float], x0: list[float], step: float = 0.5,
    max_iter: int = 2000, tol: float = 1e-10,
) -> tuple[list[float], float]:
    '''Minimal Nelder-Mead simplex minimiser (stdlib only).'''
    n = len(x0)
    simplex = [list(x0)] + [[x0[j] + (step if j == i else 0.0) for j in range(n)] for i in range(n)]
    vals = [f(x) for x in simplex]
    for _ in range(max_iter):
        order = sorted(range(n + 1), key=lambda k: vals[k])
        simplex = [simplex[k] for k in order]
        vals = [vals[k] for k in order]
        if abs(vals[-1] - vals[0]) <= tol * (1.0 + abs(vals[0])):
            break
        c = [sum(x[j] for x in simplex[:-1]) / n for j in range(n)]
        worst = simplex[-1]
        xr = [c[j] + (c[j] - worst[j]) for j in range(n)]
        fr = f(xr)
        if fr < vals[0]:
            xe = [c[j] + 2.0 * (xr[j] - c[j]) for j in range(n)]
            fe = f(xe)
            simplex[-1], vals[-1] = (xe, fe) if fe < fr else (xr, fr)
        elif fr < vals[-2]:
            simplex[-1], vals[-1] = xr, fr
        else:
            xc = [c[j] + 0.5 * (worst[j] - c[j]) for j in range(n)]
            fc = f(xc)
            if fc < vals[-1]:
                simplex[-1], vals[-1] = xc, fc
            else:
                best = simplex[0]
                simplex = [best] + [[best[j] + 0.5 * (x[j] - best[j]) for j in range(n)] for x in simplex[1:]]
                vals = [vals[0]] + [f(x) for x in simplex[1:]]
    k = min(range(n + 1), key=lambda i: vals[i])
    return simplex[k], vals[k]


def moment_init(trials: list[dict]) -> ToyParams:
    '''Rough starting point from the identifiability argument (error regressions).

    Internal trials: regress squared error on delay (intercept ~ sigma0^2, slope ~ sqrt(kappa)).
    Embodied trials: mean squared error minus sigma0^2 ~ sigma_p^2.
    '''
    internal = [(t['delay'], t['report_error'] ** 2) for t in trials if t['strategy'] == 'internal']
    embodied = [t['report_error'] ** 2 for t in trials if t['strategy'] == 'embodied']
    sigma0_sq, sqrt_kappa = 1.0, 0.5
    if len({d for d, _ in internal}) >= 2:
        mx = sum(d for d, _ in internal) / len(internal)
        my = sum(e for _, e in internal) / len(internal)
        sxx = sum((d - mx) ** 2 for d, _ in internal)
        slope = sum((d - mx) * (e - my) for d, e in internal) / sxx
        sigma0_sq = max(my - slope * mx, 1e-2)
        sqrt_kappa = max(slope, 1e-2)
    sigma_p_sq = max(sum(embodied) / len(embodied) - sigma0_sq, 1e-2) if embodied else 1.0
    return ToyParams(sigma0_sq, sqrt_kappa ** 2, sigma_p_sq, sqrt_kappa, 1.0)


def _build(log_x: list[float], free: list[str], fixed: dict[str, float]) -> ToyParams:
    vals = dict(fixed)
    for name, lx in zip(free, log_x):
        vals[name] = math.exp(min(max(lx, -LOG_BOUND), LOG_BOUND))
    return ToyParams(**vals)


def fit_mle(
    trials: list[dict], use_errors: bool = True, init: ToyParams | None = None,
    fixed: dict[str, float] | None = None, n_restarts: int = 2, seed: int = 0,
) -> dict:
    '''Fit theta by maximum likelihood (log-parameterised, all params > 0).

    fixed pins parameters by name. Returns {'params': ToyParams, 'nll': float}.
    With use_errors=False, sigma0_sq does not enter the likelihood and its
    estimate is arbitrary (see identifiability.py).
    '''
    fixed = dict(fixed or {})
    init = init or moment_init(trials)
    free = [n for n in PARAM_NAMES if n not in fixed]
    x0 = [math.log(getattr(init, n)) for n in free]
    rng = random.Random(seed)

    def objective(log_x: list[float]) -> float:
        return neg_log_lik(_build(log_x, free, fixed), trials, use_errors)

    best_x, best_f = nelder_mead(objective, x0)
    for _ in range(n_restarts):
        start = [x + rng.gauss(0.0, 0.5) for x in best_x]
        x, fx = nelder_mead(objective, start)
        if fx < best_f:
            best_x, best_f = x, fx
    return {'params': _build(best_x, free, fixed), 'nll': best_f}


def grid_posterior(
    trials: list[dict], grid: dict[str, list[float]], base: ToyParams, use_errors: bool = True
) -> list[tuple[dict[str, float], float]]:
    '''Posterior over a parameter grid (flat prior); other params taken from base.'''
    names = list(grid)
    points, logps = [], []
    for combo in itertools.product(*(grid[n] for n in names)):
        vals = base.as_dict()
        vals.update(dict(zip(names, combo)))
        points.append(dict(zip(names, combo)))
        logps.append(-neg_log_lik(ToyParams(**vals), trials, use_errors))
    m = max(logps)
    weights = [math.exp(lp - m) for lp in logps]
    z = sum(weights)
    return [(pt, w / z) for pt, w in zip(points, weights)]
