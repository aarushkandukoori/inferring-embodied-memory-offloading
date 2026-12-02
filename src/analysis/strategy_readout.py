'''Behavioral and hidden-state readouts of storage strategy (SYNTHETIC rollouts).

Reference implementation of a research PROPOSAL. Two measures:
  * gaze-holding: fraction of delay steps with gaze near the true goal,
  * linear decoding of the goal (cos, sin of goal angle) from hidden states.
Caveat from the proposal: decodable information is present, not necessarily used.
'''
from __future__ import annotations

import math

from src.envs.memory_gaze_env import circ_diff


def gaze_hold_fraction(rollout: dict, radius: float = 3.0) -> float:
    '''Fraction of delay steps with |gaze - goal| <= radius.'''
    g = rollout['gaze_during_delay']
    if not g:
        return 0.0
    n = rollout['n_positions']
    return sum(abs(circ_diff(x, rollout['goal'], n)) <= radius for x in g) / len(g)


def classify_strategy(rollout: dict, threshold: float = 0.5, radius: float = 3.0) -> str:
    '''embodied if the gaze stays near the goal for most of the delay, else internal.'''
    return 'embodied' if gaze_hold_fraction(rollout, radius) > threshold else 'internal'


def _solve(a: list[list[float]], b: list[float]) -> list[float]:
    '''Gaussian elimination with partial pivoting (small dense systems).'''
    n = len(b)
    m = [row[:] + [b[i]] for i, row in enumerate(a)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(m[r][col]))
        m[col], m[piv] = m[piv], m[col]
        for r in range(col + 1, n):
            f = m[r][col] / m[col][col]
            for c in range(col, n + 1):
                m[r][c] -= f * m[col][c]
    x = [0.0] * n
    for r in range(n - 1, -1, -1):
        x[r] = (m[r][n] - sum(m[r][c] * x[c] for c in range(r + 1, n))) / m[r][r]
    return x


def fit_linear_decoder(h: list[list[float]], y: list[float], ridge: float = 1e-3) -> list[float]:
    '''Ridge regression y ~ w . [h, 1]. Returns weights (last entry = bias).'''
    xs = [row + [1.0] for row in h]
    d = len(xs[0])
    xtx = [[sum(x[i] * x[j] for x in xs) + (ridge if i == j else 0.0) for j in range(d)] for i in range(d)]
    xty = [sum(x[i] * t for x, t in zip(xs, y)) for i in range(d)]
    return _solve(xtx, xty)


def r_squared(w: list[float], h: list[list[float]], y: list[float]) -> float:
    pred = [sum(wi * xi for wi, xi in zip(w, row + [1.0])) for row in h]
    mean = sum(y) / len(y)
    ss_tot = sum((t - mean) ** 2 for t in y)
    ss_res = sum((t - p) ** 2 for t, p in zip(y, pred))
    return 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0


def goal_decodability(rollouts: list[dict]) -> float:
    '''Held-out R^2 (mean over cos/sin targets) of decoding the goal from delay hidden states.

    Deterministic split: samples with index % 10 < 7 train, the rest test.
    '''
    h, ys = [], []
    for r in rollouts:
        a = 2.0 * math.pi * r['goal'] / r['n_positions']
        for hid in r['hidden_during_delay']:
            h.append(list(hid))
            ys.append((math.cos(a), math.sin(a)))
    if len(h) < 10:
        return float('nan')
    tr = [i for i in range(len(h)) if i % 10 < 7]
    te = [i for i in range(len(h)) if i % 10 >= 7]
    scores = []
    for k in range(2):
        w = fit_linear_decoder([h[i] for i in tr], [ys[i][k] for i in tr])
        scores.append(r_squared(w, [h[i] for i in te], [ys[i][k] for i in te]))
    return sum(scores) / 2.0
