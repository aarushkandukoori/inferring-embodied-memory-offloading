'''End-to-end demo on SYNTHETIC data (reference implementation of a PROPOSAL).

Runs every stage of the planned pipeline on simulated data with known
parameters. Printed numbers are sanity checks of the code on synthetic data,
not research results.

Usage: python src/run_demo.py [--fast]
'''
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from baselines.baselines import compare_baselines  # noqa: E402
from data.generate_synthetic import DELAYS, OUT_DIR, main as generate  # noqa: E402
from src.agents.train_recurrent_ppo import collect_rollouts  # noqa: E402
from src.analysis.inverse_fit import fit_agent, spearman  # noqa: E402
from src.analysis.strategy_readout import classify_strategy, goal_decodability  # noqa: E402
from src.toy_model.analytic import (  # noqa: E402
    PARAM_NAMES, ToyParams, critical_delay, grid_argmin_sigma_d_sq, optimal_sigma_d_sq,
)
from src.toy_model.fit import fit_mle, neg_log_lik  # noqa: E402
from src.toy_model.identifiability import (  # noqa: E402
    equivalent_choice_params, recovery_sweep, summarize_recovery, write_rows_csv,
)
from src.toy_model.simulate import load_synthetic_trials_csv, split_trials  # noqa: E402

BANNER = 'SYNTHETIC DATA ONLY - reference implementation of a research proposal; no real results.'


def t_star(p: ToyParams) -> float:
    return critical_delay(p.kappa, p.sigma_p_sq, p.c_e)


def main(fast: bool = False) -> None:
    print(BANNER)
    true = ToyParams()
    restarts = 1 if fast else 2

    print('[1] Closed-form check: sigma_d^2* = sqrt(kappa)')
    for kappa in (0.04, 0.25, 1.0):
        grid = grid_argmin_sigma_d_sq(5.0, true.sigma0_sq, kappa)
        print(f'    kappa={kappa:.2f}  closed form={optimal_sigma_d_sq(kappa):.4f}  grid search={grid:.4f}')
    print(f'    T* for the default synthetic params = {t_star(true):.3f}')

    print('[2] Generate and load SYNTHETIC trials')
    csv_path = generate(n_per_delay=40 if fast else 100, seed=0)
    trials = load_synthetic_trials_csv(csv_path)
    train, test = split_trials(trials, 0.7, seed=0)

    print('[3] Fit theta on synthetic trials: choices+errors vs choices only')
    fits = {
        'choices+errors': fit_mle(train, use_errors=True, n_restarts=restarts)['params'],
        'choices only': fit_mle(train, use_errors=False, n_restarts=restarts)['params'],
    }
    print('    ' + 'param'.ljust(12) + 'true'.rjust(10) + ''.join(k.rjust(16) for k in fits))
    for name in PARAM_NAMES:
        row = ''.join(f'{getattr(p, name):16.3f}' for p in fits.values())
        print('    ' + name.ljust(12) + f'{getattr(true, name):10.3f}' + row)
    row = ''.join(f'{t_star(p):16.3f}' for p in fits.values())
    print('    ' + 'T*'.ljust(12) + f'{t_star(true):10.3f}' + row)
    print('    note: sigma0_sq does not enter the choice likelihood, so its choices-only value is arbitrary.')

    print('[4] Exact choice-only non-identifiability (same choices, different kappa and c_e)')
    alt = equivalent_choice_params(true, 0.36)
    for label, p in (('true', true), ('alternative', alt)):
        print(f'    {label:<12} kappa={p.kappa:.3f} c_e={p.c_e:.3f}  '
              f'choice NLL={neg_log_lik(p, trials, False):.3f}  full NLL={neg_log_lik(p, trials, True):.3f}')

    print('[5] Small parameter-recovery sweep (median relative error, synthetic)')
    rows = recovery_sweep(true, DELAYS, [20] if fast else [20, 60], n_reps=1 if fast else 2)
    summary = summarize_recovery(rows)
    for s in summary:
        print(f'    n/delay={s["n_per_delay"] if False else s.get("n_per_delay")}')
    out = write_rows_csv(summary, OUT_DIR / 'SYNTHETIC_recovery_summary.csv')
    print(f'    wrote {out}')

    print('[6] Baselines: held-out choice NLL on synthetic trials (lower is better)')
    for name, nll in compare_baselines(train, test).items():
        print(f'    {name:<24} {nll:12.2f}')

    print('[7] Phase 2 placeholder: scripted agents in the synthetic gaze env')
    print('    (scripted agents follow the toy model by construction: this checks plumbing only)')
    kappas = [0.09, 0.25, 0.64, 1.0]
    recovered = []
    for i, k in enumerate(kappas):
        p = ToyParams(1.0, k, 2.0, 0.5, 2.0)
        rolls = collect_rollouts(p, DELAYS, 8 if fast else 20, seed=i)
        acc = sum(classify_strategy(r) == r['agent_strategy_label'] for r in rolls) / len(rolls)
        dec = goal_decodability(rolls)
        est = fit_agent(rolls)['params']
        recovered.append(est.kappa)
        print(f'    true kappa={k:.2f}  recovered={est.kappa:.3f}  gaze-label agreement={acc:.2f}  decoding R2={dec:.2f}')
    print(f'    Spearman(true kappa, recovered kappa) = {spearman(kappas, recovered):.2f}')
    print(BANNER)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description='Synthetic end-to-end demo')
    ap.add_argument('--fast', action='store_true', help='smaller synthetic runs')
    main(ap.parse_args().fast)
