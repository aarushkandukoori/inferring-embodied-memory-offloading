'''Closed-form linear-Gaussian delayed-report model (toy model, Phase 1).

Reference implementation of a research PROPOSAL ('When Should a Mind Lean on
Its Body?'). Nothing here is an empirical result. The formulas follow the
proposal's derivation and are checked numerically by the unit tests.

Internal storage, chosen per-step diffusion variance sigma_d^2, cost kappa/sigma_d^2:
    L_int(sigma_d^2) = sigma0^2 + T*sigma_d^2 + T*kappa/sigma_d^2
    optimum sigma_d^2* = sqrt(kappa),  L_int* = sigma0^2 + 2*T*sqrt(kappa)
Embodied storage, pointing noise sigma_p^2, holding cost c_e per step:
    L_emb = sigma0^2 + sigma_p^2 + T*c_e
Critical delay (embodied preferred for T > T*):
    T* = sigma_p^2 / (2*sqrt(kappa) - c_e)   if c_e < 2*sqrt(kappa), else inf
'''
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

PARAM_NAMES = ('sigma0_sq', 'kappa', 'sigma_p_sq', 'c_e', 'beta')
STRATEGIES = ('internal', 'embodied')


@dataclass(frozen=True)
class ToyParams:
    '''theta = (sigma0^2, kappa, sigma_p^2, c_e, beta).

    Defaults are arbitrary illustrative values for SYNTHETIC simulations only.
    With these defaults T* = 2.0 / (1.0 - 0.5) = 4.
    '''

    sigma0_sq: float = 1.0
    kappa: float = 0.25
    sigma_p_sq: float = 2.0
    c_e: float = 0.5
    beta: float = 2.0

    def as_dict(self) -> dict[str, float]:
        return asdict(self)


def optimal_sigma_d_sq(kappa: float) -> float:
    '''Optimal internal diffusion variance sigma_d^2* = sqrt(kappa).'''
    if kappa <= 0:
        raise ValueError('kappa must be > 0')
    return math.sqrt(kappa)


def loss_internal(sigma_d_sq: float, T: float, sigma0_sq: float, kappa: float) -> float:
    '''Expected loss of internal storage for a given (not necessarily optimal) sigma_d^2.'''
    if sigma_d_sq <= 0:
        raise ValueError('sigma_d_sq must be > 0')
    return sigma0_sq + T * sigma_d_sq + T * kappa / sigma_d_sq


def loss_internal_opt(T: float, sigma0_sq: float, kappa: float) -> float:
    '''L_int* = sigma0^2 + 2 T sqrt(kappa). Returns inf if kappa is inf (embodied-only).'''
    if math.isinf(kappa):
        return math.inf
    return sigma0_sq + 2.0 * T * math.sqrt(kappa)


def loss_embodied(T: float, sigma0_sq: float, sigma_p_sq: float, c_e: float) -> float:
    '''L_emb = sigma0^2 + sigma_p^2 + T c_e. Returns inf if c_e is inf (internal-only).'''
    if math.isinf(c_e):
        return math.inf
    return sigma0_sq + sigma_p_sq + T * c_e


def critical_delay(kappa: float, sigma_p_sq: float, c_e: float) -> float:
    '''T* beyond which embodied storage has lower expected loss (inf if never).'''
    margin = 2.0 * math.sqrt(kappa) - c_e
    if margin <= 0:
        return math.inf
    return sigma_p_sq / margin


def c_e_from_switch(kappa: float, sigma_p_sq: float, t_star: float) -> float:
    '''Invert T*: c_e = 2 sqrt(kappa) - sigma_p^2 / T* (identifiability argument).'''
    return 2.0 * math.sqrt(kappa) - sigma_p_sq / t_star


def logistic(z: float) -> float:
    '''Numerically stable logistic function (handles +-inf).'''
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


def p_embodied(T: float, p: ToyParams) -> float:
    '''Softmax choice probability P(embodied | T) at inverse temperature beta.'''
    l_int = loss_internal_opt(T, p.sigma0_sq, p.kappa)
    l_emb = loss_embodied(T, p.sigma0_sq, p.sigma_p_sq, p.c_e)
    if math.isinf(l_int) and math.isinf(l_emb):
        raise ValueError('both strategies have infinite cost')
    if math.isinf(l_int):
        return 1.0
    if math.isinf(l_emb):
        return 0.0
    return logistic(p.beta * (l_int - l_emb))


def error_variance(strategy: str, T: float, p: ToyParams) -> float:
    '''Report-error variance under the chosen strategy.

    internal: sigma0^2 + T sqrt(kappa)  (the cost term is paid but not seen in errors)
    embodied: sigma0^2 + sigma_p^2      (flat in T)
    '''
    if strategy == 'internal':
        return p.sigma0_sq + T * optimal_sigma_d_sq(p.kappa)
    if strategy == 'embodied':
        return p.sigma0_sq + p.sigma_p_sq
    raise ValueError(f'unknown strategy {strategy!r}')


def grid_argmin_sigma_d_sq(
    T: float, sigma0_sq: float, kappa: float, lo: float = 1e-3, hi: float = 10.0, n: int = 20001
) -> float:
    '''Brute-force minimiser of L_int over sigma_d^2, used to check the closed form.'''
    step = (hi - lo) / (n - 1)
    best_x, best_l = lo, math.inf
    for i in range(n):
        x = lo + i * step
        val = loss_internal(x, T, sigma0_sq, kappa)
        if val < best_l:
            best_x, best_l = x, val
    return best_x
