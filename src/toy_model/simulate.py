'''SYNTHETIC trial generator for the toy delayed-report model.

Reference implementation of a research PROPOSAL. Every trial produced here is
simulated from known parameters and carries synthetic=True. Files written by
this module must contain 'SYNTHETIC' in their name; the loader refuses others.
'''
from __future__ import annotations

import csv
import math
import random
from pathlib import Path
from typing import Iterable

from src.toy_model.analytic import ToyParams, error_variance, p_embodied

SYNTHETIC_LABEL = 'SYNTHETIC'
FIELDS = ['delay', 'strategy', 'report_error', 'synthetic']


def simulate_trials(
    params: ToyParams, delays: Iterable[float], n_per_delay: int, seed: int = 0
) -> list[dict]:
    '''Draw SYNTHETIC trials: softmax strategy choice, then Gaussian report error.'''
    rng = random.Random(seed)
    trials: list[dict] = []
    for T in delays:
        for _ in range(n_per_delay):
            strategy = 'embodied' if rng.random() < p_embodied(T, params) else 'internal'
            sd = math.sqrt(error_variance(strategy, T, params))
            trials.append({
                'delay': float(T),
                'strategy': strategy,
                'report_error': rng.gauss(0.0, sd),
                'synthetic': True,
            })
    return trials


def split_trials(trials: list[dict], train_frac: float = 0.7, seed: int = 0) -> tuple[list, list]:
    '''Random train / held-out split of SYNTHETIC trials.'''
    idx = list(range(len(trials)))
    random.Random(seed).shuffle(idx)
    cut = int(train_frac * len(idx))
    return [trials[i] for i in idx[:cut]], [trials[i] for i in idx[cut:]]


def save_trials_csv(trials: list[dict], path: str | Path) -> Path:
    '''Write SYNTHETIC trials to CSV. The file name must contain SYNTHETIC.'''
    path = Path(path)
    if SYNTHETIC_LABEL not in path.name:
        raise ValueError(f'synthetic data files must have {SYNTHETIC_LABEL!r} in the name')
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        for tr in trials:
            if not tr.get('synthetic', False):
                raise ValueError('refusing to write a trial not labeled synthetic')
            writer.writerow({k: tr[k] for k in FIELDS})
    return path


def load_synthetic_trials_csv(path: str | Path) -> list[dict]:
    '''Load SYNTHETIC trials. Rejects files or rows not labeled synthetic.'''
    path = Path(path)
    if SYNTHETIC_LABEL not in path.name:
        raise ValueError('this loader only reads files labeled SYNTHETIC')
    trials = []
    with path.open(newline='') as f:
        for row in csv.DictReader(f):
            if row['synthetic'] != 'True':
                raise ValueError('row not labeled synthetic')
            trials.append({
                'delay': float(row['delay']),
                'strategy': row['strategy'],
                'report_error': float(row['report_error']),
                'synthetic': True,
            })
    return trials
