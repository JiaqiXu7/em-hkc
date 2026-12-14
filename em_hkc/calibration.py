"""Data-free calibration of the continuous value-glued graph CM prior.

Only the graph, prior specification and fixed physical anchors enter calibration.
Original-edge endpoint covariance is supplemented by the full Matérn bridge.
"""

import copy
import hashlib
import json

import numpy as np
import scipy.linalg as la
from scipy.optimize import brentq

from .kernel import covariance_reference, matern_coefficients


def identity(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def graph_spec(graph):
    return dict(
        n_vertices=graph.n_vertices,
        edges=[list(e) for e in graph.edges],
        original_vertex_glue="values_only",
        artificial_interface_glue="full_jet",
        energy="edge_CM_without_extra_boundary_penalty",
    )


def rho_function(alpha, kappa):
    coef = np.array([float(q) for q in matern_coefficients(alpha)])
    ders = []
    for _ in range(2 * alpha + 1):
        ders.append(coef.copy())
        coef = np.array(
            [
                (i + 1) * coef[i + 1] - coef[i] if i + 1 < len(coef) else -coef[i]
                for i in range(len(coef))
            ]
        )

    def rho(d, s):
        return (
            kappa ** (d + 1 - 2 * alpha)
            * np.exp(-kappa * s)
            * np.polynomial.polynomial.polyval(kappa * s, ders[d])
        )

    return rho


def stationary_block(alpha, length, rho):
    R = np.array(
        [
            [(-1) ** j * rho(i + j, 0.0) if (i + j) % 2 == 0 else 0.0 for j in range(alpha)]
            for i in range(alpha)
        ]
    )
    X = np.array([[(-1) ** i * rho(i + j, length) for j in range(alpha)] for i in range(alpha)])
    return np.block([[R, X], [X.T, R]])


class ContinuousPrior:
    """Physical endpoint jets; no refined-mesh covariance is used here."""

    def __init__(self, graph, alpha, kappa, dps=65):
        self.graph = graph
        self.alpha = alpha
        self.kappa = float(kappa)
        self.rho = rho_function(alpha, kappa)
        n = graph.n_vertices + 2 * (alpha - 1) * len(graph.edges)
        Q = np.zeros((n, n))
        self.edges = []
        residuals = []
        for e, (u, v, L) in enumerate(graph.edges):
            offset = graph.n_vertices + 2 * e * (alpha - 1)
            ids = np.r_[
                u,
                np.arange(offset, offset + alpha - 1),
                v,
                np.arange(offset + alpha - 1, offset + 2 * (alpha - 1)),
            ].astype(int)
            E, _ = covariance_reference(alpha, L, kappa, dps=dps)
            Q[np.ix_(ids, ids)] += np.asarray(E.tolist(), float)
            Sig = stationary_block(alpha, L, self.rho)
            factor = la.cho_factor(Sig, lower=True)
            inv = la.cho_solve(factor, np.eye(2 * alpha))
            residuals.append(float(np.linalg.norm(Sig @ inv - np.eye(2 * alpha), np.inf)))
            self.edges.append((ids, factor, L))
        self.covariance = la.cho_solve(la.cho_factor(Q, lower=True), np.eye(n))
        residual = Q @ self.covariance - np.eye(n)
        self.linear_check = dict(
            endpoint_dimension=n,
            endpoint_inverse_absolute_residual=float(np.linalg.norm(residual, np.inf)),
            endpoint_inverse_backward_error=float(
                np.linalg.norm(residual, np.inf)
                / (np.linalg.norm(Q, np.inf) * np.linalg.norm(self.covariance, np.inf) + 1)
            ),
            stationary_inverse_max_absolute_residual=max(residuals),
            local_energy_decimal_digits=dps,
            assembly_and_covariance_arithmetic="float64 Cholesky; physical oriented jets",
        )

    def variance(self, points, derivative=0):
        a = self.alpha
        rho = self.rho
        out = []
        for edge, s in points:
            ids, factor, L = self.edges[int(edge)]
            k = np.r_[
                [(-1) ** j * rho(derivative + j, s) for j in range(a)],
                [(-1) ** derivative * rho(derivative + j, L - s) for j in range(a)],
            ]
            m = la.cho_solve(factor, k)
            bridge = (-1) ** derivative * rho(2 * derivative, 0.0) - m @ k
            out.append(bridge + m @ self.covariance[np.ix_(ids, ids)] @ m)
        values = np.array(out)
        if np.min(values) <= 0:
            raise ArithmeticError("Nonpositive continuous prior variance")
        return values

    def summary(self, order=32):
        x, w = np.polynomial.legendre.leggauss(order)
        x = (x + 1) / 2
        w = w / 2
        integrals = np.zeros(2)
        per_edge = []
        for e, (_, _, L) in enumerate(self.graph.edges):
            pts = [(e, float(s * L)) for s in x]
            row = [float(L * np.dot(w, self.variance(pts, d))) for d in (0, 1)]
            integrals += row
            per_edge.append(
                dict(
                    edge=e,
                    integrated_value_variance=row[0],
                    integrated_derivative_variance=row[1],
                )
            )
        return dict(
            alpha=self.alpha,
            kappa=self.kappa,
            qorder=order,
            integrated_variance=float(integrals[0]),
            integrated_gradient_variance=float(integrals[1]),
            roughness=float(integrals[1] / integrals[0]),
            edge_integrals=per_edge,
            linear_check=self.linear_check,
        )


def calibrate(graph, spec, anchors):
    """Solve the declared scalar equation without observing any inverse data."""
    inputs = dict(
        graph=graph_spec(graph), spec=copy.deepcopy(spec), anchors=[list(p) for p in anchors]
    )
    a = spec["reference_order"]
    k0 = spec["reference_kappa"]
    target_alpha = spec["target_order"]
    q, qcheck = spec["quadrature_orders"]
    dps = spec.get("local_decimal_digits", 65)
    reference = ContinuousPrior(graph, a, k0, dps)
    old = ContinuousPrior(graph, target_alpha, k0, dps)
    r = reference.summary(q)
    trace = []
    cache = {}

    def objective(k):
        model = ContinuousPrior(graph, target_alpha, float(k), dps)
        summary = model.summary(q)
        cache[float(k)] = model
        trace.append(summary)
        return summary["roughness"] - r["roughness"]

    root, solver = brentq(
        objective,
        *spec["fixed_root_bracket"],
        xtol=spec.get("root_xtol", 1e-9),
        rtol=spec.get("root_rtol", 1e-12),
        full_output=True,
    )
    matched = cache.get(root) or ContinuousPrior(graph, target_alpha, root, dps)
    final = matched.summary(q)
    high = matched.summary(qcheck)
    refhigh = reference.summary(qcheck)
    match = abs(final["roughness"] / r["roughness"] - 1)
    quadrature = max(
        abs(high[k] / final[k] - 1)
        for k in ["roughness", "integrated_variance", "integrated_gradient_variance"]
    )
    quadrature = max(
        quadrature,
        max(
            abs(refhigh[k] / r[k] - 1)
            for k in ["roughness", "integrated_variance", "integrated_gradient_variance"]
        ),
    )
    anchor_variance = matched.variance(anchors)
    target = spec["mean_anchor_variance"]
    result = dict(
        protocol_version=4,
        definition=inputs,
        input_id=identity(inputs),
        reference=r,
        previous_H4=old.summary(q),
        calibrated=final,
        quadrature_check=high,
        reference_quadrature_check=refhigh,
        kappa=float(root),
        root_trace=trace,
        solver=dict(
            method="brentq",
            xtol=spec.get("root_xtol", 1e-9),
            rtol=spec.get("root_rtol", 1e-12),
            iterations=solver.iterations,
            converged=solver.converged,
        ),
        match_relative_residual=float(match),
        quadrature_relative_difference=float(quadrature),
        anchors=[list(p) for p in anchors],
        anchor_unscaled_variances=anchor_variance.tolist(),
        anchor_count=len(anchors),
        continuous_amplitude_multiplier=float(anchor_variance.mean() / target),
        target_mean_anchor_variance=target,
        observations_or_truth_used=False,
    )
    result["passed"] = bool(
        solver.converged
        and match <= spec["match_relative_tolerance"]
        and quadrature <= spec["quadrature_relative_tolerance"]
        and all(t["linear_check"]["endpoint_inverse_backward_error"] < 1e-12 for t in trace)
    )
    result["calibration_id"] = identity(result)
    if not result["passed"]:
        raise ArithmeticError("Continuous prior calibration failed its declared tolerance")
    return result


def verify_identity(result):
    payload = {k: v for k, v in result.items() if k != "calibration_id"}
    if identity(payload) != result["calibration_id"]:
        raise ValueError("Calibration identity mismatch")
