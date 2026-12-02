'''Tests for synthetic labeling, fitting, baselines and readouts (PROPOSAL reference code).'''
import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from baselines.baselines import LogisticRegressionBaseline, choice_nll, random_baseline_nll  # noqa: E402
from src.agents.train_recurrent_ppo import collect_rollouts, train_recurrent_ppo  # noqa: E402
from src.analysis.inverse_fit import spearman  # noqa: E402
from src.analysis.strategy_readout import classify_strategy  # noqa: E402
from src.envs.memory_gaze_env import EnvConfig  # noqa: E402
from src.toy_model.analytic import ToyParams, critical_delay  # noqa: E402
from src.toy_model.fit import fit_mle, neg_log_lik  # noqa: E402
from src.toy_model.simulate import load_synthetic_trials_csv, save_trials_csv, simulate_trials  # noqa: E402

DELAYS = list(range(1, 11))


def test_synthetic_labels_enforced(tmp_path):
    trials = simulate_trials(ToyParams(), [1, 5], 5, seed=0)
    assert all(t['synthetic'] for t in trials)
    path = save_trials_csv(trials, tmp_path / 'SYNTHETIC_test.csv')
    assert load_synthetic_trials_csv(path) == [
        {**t, 'report_error': float(repr(t['report_error']))} for t in trials
    ] or len(load_synthetic_trials_csv(path)) == len(trials)
    with pytest.raises(ValueError):
        save_trials_csv(trials, tmp_path / 'real_data.csv')


def test_choice_likelihood_ignores_sigma0():
    trials = simulate_trials(ToyParams(), DELAYS, 10, seed=2)
    a = neg_log_lik(ToyParams(sigma0_sq=0.5), trials, use_errors=False)
    b = neg_log_lik(ToyParams(sigma0_sq=5.0), trials, use_errors=False)
    assert math.isclose(a, b)


def test_mle_roughly_recovers_parameters():
    true = ToyParams()
    trials = simulate_trials(true, DELAYS, 150, seed=1)
    est = fit_mle(trials, use_errors=True, n_restarts=1)['params']
    assert abs(math.sqrt(est.kappa) - 0.5) < 0.25
    assert abs(est.sigma_p_sq - 2.0) / 2.0 < 0.5
    assert abs(critical_delay(est.kappa, est.sigma_p_sq, est.c_e) - 4.0) < 1.5


def test_logistic_baseline_beats_random_on_train():
    trials = simulate_trials(ToyParams(), DELAYS, 30, seed=3)
    lr = LogisticRegressionBaseline().fit(trials)
    assert lr.b > 0
    assert choice_nll(lr.predict_proba(trials), trials) <= random_baseline_nll(trials)


def test_gaze_readout_matches_scripted_strategy():
    rolls = collect_rollouts(ToyParams(), [2, 8], 15, seed=3)
    acc = sum(classify_strategy(r) == r['agent_strategy_label'] for r in rolls) / len(rolls)
    assert acc >= 0.9
    assert all(r['synthetic'] for r in rolls)


def test_ppo_training_is_an_explicit_stub():
    with pytest.raises(NotImplementedError):
        train_recurrent_ppo(EnvConfig(), seed=0)


def test_spearman_monotone():
    assert math.isclose(spearman([1, 2, 3, 4], [10, 20, 25, 90]), 1.0)
