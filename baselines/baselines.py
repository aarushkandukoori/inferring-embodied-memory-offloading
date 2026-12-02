'''Planned baselines for strategy prediction (reference implementation of a PROPOSAL).

Each is scored by held-out negative log-likelihood of strategy choices on
SYNTHETIC trials. No benchmark numbers are claimed anywhere.
  * internal-only resource-rational model (c_e = inf)
  * embodied-only resource-rational model (kappa = inf)
  * descriptive logistic regression of strategy on delay
  * random-strategy lower bound (p = 0.5)
'''
from __future__ import annotations

import math
from dataclasses import replace

from src.toy_model.analytic import ToyParams, logistic, p_embodied
from src.toy_model.fit import EPS, fit_mle, moment_init


def choice_nll(probs_embodied: list[float], trials: list[dict]) -> float:
    total = 0.0
    for p, tr in zip(probs_embodied, trials):
        p = min(max(p, EPS), 1.0 - EPS)
        total -= math.log(p) if tr['strategy'] == 'embodied' else math.log(1.0 - p)
    return total


def model_choice_nll(params: ToyParams, trials: list[dict]) -> float:
    return choice_nll([p_embodied(t['delay'], params) for t in trials], trials)


def fit_internal_only(train: list[dict]) -> ToyParams:
    '''Embodiment disabled (c_e = inf): always predicts internal storage.

    Choice predictions are constant, so only the error parameters are set (moment estimates).
    '''
    return replace(moment_init(train), c_e=math.inf)


def fit_embodied_only(train: list[dict]) -> ToyParams:
    '''Internal memory disabled (kappa = inf): always predicts embodied storage.'''
    return replace(moment_init(train), kappa=math.inf)


class LogisticRegressionBaseline:
    '''P(embodied | T) = logistic(a + b*T), fit by Newton's method. No cost model.'''

    def __init__(self) -> None:
        self.a, self.b = 0.0, 0.0

    def fit(self, trials: list[dict], n_iter: int = 50, ridge: float = 1e-6) -> 'LogisticRegressionBaseline':
        for _ in range(n_iter):
            ga = gb = haa = hab = hbb = 0.0
            for t in trials:
                x, y = t['delay'], 1.0 if t['strategy'] == 'embodied' else 0.0
                p = logistic(self.a + self.b * x)
                w = p * (1.0 - p)
                ga += p - y
                gb += (p - y) * x
                haa += w
                hab += w * x
                hbb += w * x * x
            haa += ridge
            hbb += ridge
            det = haa * hbb - hab * hab
            if det <= 0:
                break
            da = (hbb * ga - hab * gb) / det
            db = (haa * gb - hab * ga) / det
            self.a -= da
            self.b -= db
            if abs(da) + abs(db) < 1e-10:
                break
        return self

    def predict_proba(self, trials: list[dict]) -> list[float]:
        return [logistic(self.a + self.b * t['delay']) for t in trials]


def random_baseline_nll(trials: list[dict]) -> float:
    '''Lower bound: p(embodied) = 0.5 on every trial.'''
    return len(trials) * math.log(2.0)


def compare_baselines(train: list[dict], test: list[dict]) -> dict[str, float]:
    '''Held-out choice NLL for the full model and each baseline (SYNTHETIC data only).'''
    full = fit_mle(train, n_restarts=1)['params']
    return {
        'resource_rational_full': model_choice_nll(full, test),
        'internal_only': model_choice_nll(fit_internal_only(train), test),
        'embodied_only': model_choice_nll(fit_embodied_only(train), test),
        'logistic_regression': choice_nll(LogisticRegressionBaseline().fit(train).predict_proba(test), test),
        'random': random_baseline_nll(test),
    }
