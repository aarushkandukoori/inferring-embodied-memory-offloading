'''Numerical checks of the toy-model derivations (reference implementation of a PROPOSAL).'''
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.toy_model.analytic import (  # noqa: E402
    ToyParams, c_e_from_switch, critical_delay, error_variance, grid_argmin_sigma_d_sq,
    loss_embodied, loss_internal, loss_internal_opt, optimal_sigma_d_sq, p_embodied,
)
from src.toy_model.identifiability import equivalent_choice_params  # noqa: E402


def test_optimal_sigma_matches_grid_search():
    for kappa in (0.04, 0.25, 2.0):
        assert abs(grid_argmin_sigma_d_sq(5.0, 1.0, kappa) - math.sqrt(kappa)) < 1e-3


def test_optimal_internal_loss_closed_form():
    for kappa, T in ((0.25, 3.0), (1.0, 7.0)):
        direct = loss_internal(optimal_sigma_d_sq(kappa), T, 1.0, kappa)
        assert math.isclose(direct, loss_internal_opt(T, 1.0, kappa))


def test_critical_delay_is_switch_point():
    p = ToyParams()
    ts = critical_delay(p.kappa, p.sigma_p_sq, p.c_e)
    assert math.isclose(ts, 4.0)
    below, above = ts - 0.1, ts + 0.1
    assert loss_embodied(below, p.sigma0_sq, p.sigma_p_sq, p.c_e) > loss_internal_opt(below, p.sigma0_sq, p.kappa)
    assert loss_embodied(above, p.sigma0_sq, p.sigma_p_sq, p.c_e) < loss_internal_opt(above, p.sigma0_sq, p.kappa)


def test_never_offload_when_embodiment_expensive():
    assert math.isinf(critical_delay(kappa=0.25, sigma_p_sq=2.0, c_e=1.0))


def test_c_e_recovered_from_switch_delay():
    p = ToyParams()
    ts = critical_delay(p.kappa, p.sigma_p_sq, p.c_e)
    assert math.isclose(c_e_from_switch(p.kappa, p.sigma_p_sq, ts), p.c_e)


def test_offloading_increases_with_delay():
    p = ToyParams()
    probs = [p_embodied(T, p) for T in range(1, 11)]
    assert all(a < b for a, b in zip(probs, probs[1:]))


def test_choice_equivalent_params_differ_only_in_errors():
    p = ToyParams()
    q = equivalent_choice_params(p, 0.36)
    for T in range(1, 11):
        assert abs(p_embodied(T, p) - p_embodied(T, q)) < 1e-12
    assert error_variance('internal', 5.0, p) != error_variance('internal', 5.0, q)
