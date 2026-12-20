import inspect

import numpy as np

from gaussalign.descriptors import build_descriptors
from gaussalign.geometry import Sim3, registration_errors, weighted_umeyama
from gaussalign.io import _sh_basis, _sh_rotation_operator
from gaussalign.registration import _select_gaussalign_hypothesis


def test_descriptor_interface_exposes_candidate_covariance_weight():
    assert inspect.signature(build_descriptors).parameters["covariance_weight"].default == 1.4


def test_weighted_umeyama_recovers_sim3():
    rng = np.random.default_rng(4)
    points = rng.normal(size=(50, 3))
    angle = 0.7
    rotation = np.array([[np.cos(angle), -np.sin(angle), 0], [np.sin(angle), np.cos(angle), 0], [0, 0, 1]])
    truth = Sim3(1.3, rotation, np.array([0.4, -0.2, 0.7]))
    estimate = weighted_umeyama(points, truth.apply(points))
    errors = registration_errors(estimate, truth)
    assert errors["rre_deg"] < 1e-5
    assert errors["rte"] < 1e-8
    assert errors["rse_percent"] < 1e-8


def test_inverse_roundtrip():
    transform = Sim3(0.8, np.eye(3), np.array([1.0, 2.0, -0.5]))
    points = np.arange(15, dtype=float).reshape(5, 3)
    np.testing.assert_allclose(transform.inverse().apply(transform.apply(points)), points)


def test_sh_rotation_follows_active_scene_rotation():
    rng = np.random.default_rng(8)
    directions = rng.normal(size=(80, 3))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    angle = 0.8
    rotation = np.array([
        [np.cos(angle), 0, np.sin(angle)],
        [0, 1, 0],
        [-np.sin(angle), 0, np.cos(angle)],
    ])
    coefficients = rng.normal(size=16)
    operator = _sh_rotation_operator(rotation, degree=3)
    rotated_coefficients = operator @ coefficients
    expected = _sh_basis(directions @ rotation, degree=3) @ coefficients
    actual = _sh_basis(directions, degree=3) @ rotated_coefficients
    np.testing.assert_allclose(actual, expected, atol=2e-12)


def test_coverage_gate_uses_single_branch_at_high_coverage():
    scored = [
        (0.020, "single_gaussian", None, {}, {"verification_coverage": 0.80}),
        (0.010, "k24_gaussian_2k", None, {}, {"verification_coverage": 0.82}),
    ]
    selected, regime = _select_gaussalign_hypothesis(scored)
    assert selected[1] == "single_gaussian"
    assert regime == "high_coverage_single"


def test_coverage_gate_retains_best_candidate_at_low_coverage():
    scored = [
        (0.020, "single_gaussian", None, {}, {"verification_coverage": 0.55}),
        (0.010, "k24_gaussian_2k", None, {}, {"verification_coverage": 0.60}),
    ]
    selected, regime = _select_gaussalign_hypothesis(scored)
    assert selected[1] == "k24_gaussian_2k"
    assert regime == "low_coverage_bank"
