'''Inverse fit: recover resource-rational costs from agent behavior only.

Reference implementation of a research PROPOSAL, run on SYNTHETIC rollouts.
Strategy labels come from gaze behavior (classify_strategy), never from the
agent's ground-truth label. Recovered costs are compared with the
experimenter-set costs by Spearman rank correlation.
'''
from __future__ import annotations

from src.analysis.strategy_readout import classify_strategy
from src.toy_model.fit import fit_mle


def rollouts_to_trials(rollouts: list[dict]) -> list[dict]:
    '''Convert SYNTHETIC rollouts into toy-model trials using behavior-only labels.'''
    return [
        {'delay': float(r['delay']), 'strategy': classify_strategy(r),
         'report_error': r['report_error'], 'synthetic': True}
        for r in rollouts
    ]


def fit_agent(rollouts: list[dict], use_errors: bool = True, seed: int = 0) -> dict:
    '''Fit theta to one agent's SYNTHETIC rollouts.'''
    return fit_mle(rollouts_to_trials(rollouts), use_errors=use_errors, n_restarts=1, seed=seed)


def _ranks(xs: list[float]) -> list[float]:
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    ranks = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        for k in range(i, j + 1):
            ranks[order[k]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return ranks


def spearman(x: list[float], y: list[float]) -> float:
    '''Spearman rank correlation (average ranks for ties).'''
    rx, ry = _ranks(x), _ranks(y)
    n = len(x)
    mx, my = sum(rx) / n, sum(ry) / n
    cov = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    vx = sum((a - mx) ** 2 for a in rx)
    vy = sum((b - my) ** 2 for b in ry)
    return cov / (vx * vy) ** 0.5 if vx > 0 and vy > 0 else float('nan')
