'''Parameter-recovery sweeps and likelihood surfaces (choices-only vs choices+errors).

Reference implementation of a research PROPOSAL; operates only on SYNTHETIC
data. With softmax choices, the choice likelihood depends on theta only through
beta*(2*sqrt(kappa) - c_e) and beta*sigma_p^2, so two parameter sets sharing
those numbers are exactly indistinguishable from choices alone (sigma0^2 does
not enter at all). equivalent_choice_params builds such pairs; report errors
break the tie.
'''
from __future__ import annotations

import csv
import math
import statistics
from pathlib import Path

from src.toy_model.analytic import PARAM_NAMES, ToyParams
from src.toy_model.fit import fit_mle, neg_log_lik
from src.toy_model.simulate import SYNTHETIC_LABEL, simulate_trials


def equivalent_choice_params(p: ToyParams, new_kappa: float) -> ToyParams:
    '''Params with a different kappa but identical choice probabilities at every delay.

    Keeps beta, sigma_p^2 and the margin 2*sqrt(kappa) - c_e fixed.
    '''
    margin = 2.0 * math.sqrt(p.kappa) - p.c_e
    new_c_e = 2.0 * math.sqrt(new_kappa) - margin
    if new_c_e <= 0:
        raise ValueError('new_kappa too small: implied c_e would be <= 0')
    return ToyParams(p.sigma0_sq, new_kappa, p.sigma_p_sq, new_c_e, p.beta)


def recovery_sweep(
    true: ToyParams, delays: list[float], n_per_delay_list: list[int], n_reps: int = 3,
    use_errors_options: tuple[bool, ...] = (True, False), seed: int = 0,
) -> list[dict]:
    '''Simulate SYNTHETIC datasets, refit, and record relative error per parameter.'''
    rows = []
    for n in n_per_delay_list:
        for rep in range(n_reps):
            trials = simulate_trials(true, delays, n, seed=seed + 1000 * n + rep)
            for use_errors in use_errors_options:
                est = fit_mle(trials, use_errors=use_errors, n_restarts=1, seed=rep)['params']
                for name in PARAM_NAMES:
                    t, e = getattr(true, name), getattr(est, name)
                    rows.append({
                        'n_per_delay': n, 'rep': rep, 'use_errors': use_errors, 'param': name,
                        'true': t, 'estimate': e, 'rel_error': abs(e - t) / abs(t), 'synthetic': True,
                    })
    return rows


def summarize_recovery(rows: list[dict]) -> list[dict]:
    '''Median relative error per (n_per_delay, use_errors, param).'''
    groups: dict[tuple, list[float]] = {}
    for r in rows:
        groups.setdefault((r['n_per_delay'], r['use_errors'], r['param']), []).append(r['rel_error'])
    return [
        {'n_per_delay': k[0], 'use_errors': k[1], 'param': k[2],
         'median_rel_error': statistics.median(v), 'synthetic': True}
        for k, v in sorted(groups.items())
    ]


def likelihood_surface(
    trials: list[dict], base: ToyParams, kappa_values: list[float], c_e_values: list[float],
    use_errors: bool,
) -> list[dict]:
    '''NLL over a (kappa, c_e) grid with other params fixed at base.

    For choices-only fits the proposal predicts a ridge along constant
    2*sqrt(kappa) - c_e (constant T* at fixed sigma_p^2).
    '''
    rows = []
    for k in kappa_values:
        for c in c_e_values:
            p = ToyParams(base.sigma0_sq, k, base.sigma_p_sq, c, base.beta)
            rows.append({'kappa': k, 'c_e': c, 'use_errors': use_errors,
                         'nll': neg_log_lik(p, trials, use_errors), 'synthetic': True})
    return rows


def write_rows_csv(rows: list[dict], path: str | Path) -> Path:
    '''Write analysis rows to a CSV whose name must contain SYNTHETIC (plot elsewhere).'''
    path = Path(path)
    if SYNTHETIC_LABEL not in path.name:
        raise ValueError('output from synthetic analyses must be labeled SYNTHETIC')
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return path
