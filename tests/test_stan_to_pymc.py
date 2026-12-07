"""Tests for constrained-scale Stan-to-PyMC validation in alchemize.stan_to_pymc."""

from __future__ import annotations

import numpy as np
from scipy.special import gammaln

from alchemize.stan_to_pymc import (
    SYSTEM_PROMPT,
    _AgentState,
    _build_user_prompt,
    _group_stan_constrained_params,
    _tool_validate_model,
)


def _dirichlet_multinomial_logp_stan(theta: np.ndarray, alpha: np.ndarray, counts: np.ndarray) -> float:
    """Unnormalized Stan log_density(..., propto=True, jacobian=False) for Dirichlet-Multinomial."""
    return float(np.sum((alpha - 1.0) * np.log(theta)) + np.sum(counts * np.log(theta)))


def _beta_binomial_logp_stan(theta: float, k: int, n: int) -> float:
    """Unnormalized Stan log_density(..., propto=True, jacobian=False) for Beta(1,1)-Binomial."""
    return float(k * np.log(theta) + (n - k) * np.log(1.0 - theta))


def _halfnormal_normal_logp_stan(mu: float, sigma: float, y: np.ndarray) -> float:
    """Stan log_density(..., propto=True, jacobian=False) for Normal(0, 5) + HalfNormal(2) + Normal."""
    prior_mu = -0.5 * (mu / 5.0) ** 2
    prior_sigma = -0.5 * (sigma / 2.0) ** 2
    lik = -len(y) * np.log(sigma) - 0.5 * np.sum(((y - mu) / sigma) ** 2)
    return float(prior_mu + prior_sigma + lik)


class TestGroupStanConstrainedParams:
    def test_scalar_vector_and_matrix_column_major(self):
        names = [
            "mu",
            "theta.1",
            "theta.2",
            "theta.3",
            "W.1.1",
            "W.2.1",
            "W.1.2",
            "W.2.2",
        ]
        values = np.array([1.5, 0.2, 0.5, 0.3, 11.0, 21.0, 12.0, 22.0])

        grouped = _group_stan_constrained_params(values, names)

        assert grouped["mu"].shape == ()
        assert float(grouped["mu"]) == 1.5
        np.testing.assert_allclose(grouped["theta"], [0.2, 0.5, 0.3])
        np.testing.assert_allclose(grouped["W"], [[11.0, 12.0], [21.0, 22.0]])


class TestConstrainedScaleValidation:
    def test_dirichlet_passes_despite_different_bijector(self):
        """Idiomatic pm.Dirichlet (stick-breaking) validates against Stan (ILR) on constrained scale."""
        alpha = np.array([1.5, 2.0, 0.8])
        counts = np.array([4, 7, 2])
        simplices = [
            np.array([0.33, 0.34, 0.33]),
            np.array([0.2, 0.5, 0.3]),
            np.array([0.6, 0.1, 0.3]),
        ]
        ref_points = [
            {
                # Deliberately arbitrary unconstrained values that would NOT match under ILR vs stick-breaking
                "point": [0.0, 0.0],
                "logp": 0.0,
                "dlogp": [0.0, 0.0],
                "constrained_point": s.tolist(),
                "logp_no_jacobian": _dirichlet_multinomial_logp_stan(s, alpha, counts),
            }
            for s in simplices
        ]

        pymc_code = """
import numpy as np
import pymc as pm


def make_model(data: dict) -> pm.Model:
    alpha = np.asarray(data["alpha"], dtype=float)
    counts = np.asarray(data["counts"], dtype=int)
    with pm.Model() as model:
        theta = pm.Dirichlet("theta", a=alpha)
        pm.Multinomial("y", n=int(counts.sum()), p=theta, observed=counts)
    return model
"""
        state = _AgentState(
            stan_code="",
            data={"alpha": alpha, "counts": counts},
            pymc_code=pymc_code,
            reference_points=ref_points,
            n_unc_params=2,
            unc_param_names=["theta.1", "theta.2"],
            constrained_param_names=["theta.1", "theta.2", "theta.3"],
        )

        result = _tool_validate_model(state, verbose=False)
        assert state.validated is True, result
        assert "VALIDATION PASSED" in result
        assert "constrained scale" in result

    def test_rate_1_idiomatic_beta_binomial_passes_without_potentials(self):
        """Rate_1_model passes with idiomatic pm.Beta(1, 1) + pm.Binomial, no pm.Flat/pm.Potential."""
        n, k = 10, 5
        thetas = [0.5, 0.25, 0.72]
        ref_points = [
            {
                "point": [0.0],
                "logp": 0.0,
                "dlogp": [0.0],
                "constrained_point": [t],
                "logp_no_jacobian": _beta_binomial_logp_stan(t, k, n) + float(gammaln(n + 1)),
            }
            for t in thetas
        ]

        pymc_code = """
import pymc as pm


def make_model(data: dict) -> pm.Model:
    with pm.Model() as model:
        theta = pm.Beta("theta", alpha=1, beta=1)
        pm.Binomial("k", n=data["n"], p=theta, observed=data["k"])
    return model
"""
        state = _AgentState(
            stan_code="",
            data={"n": n, "k": k},
            pymc_code=pymc_code,
            reference_points=ref_points,
            n_unc_params=1,
            unc_param_names=["theta"],
            constrained_param_names=["theta"],
        )

        result = _tool_validate_model(state, verbose=False)
        assert state.validated is True, result

    def test_mismatched_prior_fails_constrained_validation(self):
        """A genuinely wrong prior (Beta(5, 1) instead of Beta(1, 1)) must fail validation."""
        n, k = 10, 5
        thetas = [0.5, 0.25, 0.72]
        ref_points = [
            {
                "point": [0.0],
                "logp": 0.0,
                "dlogp": [0.0],
                "constrained_point": [t],
                "logp_no_jacobian": _beta_binomial_logp_stan(t, k, n),
            }
            for t in thetas
        ]

        wrong_code = """
import pymc as pm


def make_model(data: dict) -> pm.Model:
    with pm.Model() as model:
        theta = pm.Beta("theta", alpha=5, beta=1)
        pm.Binomial("k", n=data["n"], p=theta, observed=data["k"])
    return model
"""
        state = _AgentState(
            stan_code="",
            data={"n": n, "k": k},
            pymc_code=wrong_code,
            reference_points=ref_points,
            n_unc_params=1,
            unc_param_names=["theta"],
            constrained_param_names=["theta"],
        )

        result = _tool_validate_model(state, verbose=False)
        assert state.validated is False
        assert "VALIDATION FAILED" in result

    def test_halfnormal_passes_without_manual_log2_potential(self):
        y = np.array([0.5, 1.2, -0.3, 0.8])
        test_pts = [(0.0, 1.0), (0.4, 1.8), (-0.7, 0.6)]
        ref_points = [
            {
                "point": [mu, np.log(sigma)],
                "logp": 0.0,
                "dlogp": [0.0, 0.0],
                "constrained_point": [mu, sigma],
                "logp_no_jacobian": _halfnormal_normal_logp_stan(mu, sigma, y),
            }
            for mu, sigma in test_pts
        ]

        pymc_code = """
import numpy as np
import pymc as pm


def make_model(data: dict) -> pm.Model:
    y = np.asarray(data["y"], dtype=float)
    with pm.Model() as model:
        mu = pm.Normal("mu", mu=0, sigma=5)
        sigma = pm.HalfNormal("sigma", sigma=2)
        pm.Normal("y", mu=mu, sigma=sigma, observed=y)
    return model
"""
        state = _AgentState(
            stan_code="",
            data={"y": y},
            pymc_code=pymc_code,
            reference_points=ref_points,
            n_unc_params=2,
            unc_param_names=["mu", "sigma"],
            constrained_param_names=["mu", "sigma"],
        )

        result = _tool_validate_model(state, verbose=False)
        assert state.validated is True, result

    def test_legacy_unconstrained_fallback_still_works(self):
        """When constrained_point is not supplied, legacy unconstrained validation remains supported."""
        y = np.array([0.5, 1.2, -0.3])
        # mu ~ Normal(0, 5), y ~ Normal(mu, 1) -> no transforms so unc == constrained
        pts = [0.0, 0.5, -0.4]
        ref_points = [
            {
                "point": [mu],
                "logp": float(-0.5 * (mu / 5.0) ** 2 - 0.5 * np.sum((y - mu) ** 2)),
                "dlogp": [0.0],
            }
            for mu in pts
        ]

        pymc_code = """
import numpy as np
import pymc as pm


def make_model(data: dict) -> pm.Model:
    y = np.asarray(data["y"], dtype=float)
    with pm.Model() as model:
        mu = pm.Normal("mu", mu=0, sigma=5)
        pm.Normal("y", mu=mu, sigma=1, observed=y)
    return model
"""
        state = _AgentState(
            stan_code="",
            data={"y": y},
            pymc_code=pymc_code,
            reference_points=ref_points,
            n_unc_params=1,
            unc_param_names=["mu"],
        )

        result = _tool_validate_model(state, verbose=False)
        assert state.validated is True, result

    def test_prompt_uses_module_level_imports_and_constrained_targets(self):
        assert "import pymc as pm\nimport pytensor.tensor as pt\n\n\ndef make_model" in SYSTEM_PROMPT
        prompt = _build_user_prompt(
            stan_code="parameters { simplex[3] theta; }",
            data=None,
            reference_points=[
                {
                    "point": [0.0, 0.0],
                    "logp": -1.0,
                    "dlogp": [0.0, 0.0],
                    "constrained_point": [0.33, 0.33, 0.34],
                    "logp_no_jacobian": -2.0,
                }
            ],
            unc_param_names=["theta.1", "theta.2"],
            constrained_param_names=["theta.1", "theta.2", "theta.3"],
        )
        assert "constrained scale, jacobian=False" in prompt
        assert "Do NOT hand-roll transforms" in prompt
