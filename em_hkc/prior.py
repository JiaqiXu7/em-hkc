"""Shared H4 coefficient prior constructed and whitened from a QR energy factor."""

import hashlib
import json
from time import perf_counter

import mpmath as mp
import numpy as np
import scipy.sparse as sp
from scipy.linalg import block_diag, qr, solve_triangular

from .dd import DD, Operator
from .graph import JetSpace
from .kernel import covariance_reference, matern_coefficients


class Prior:
    def __init__(self, space, eta_count=4, target_std=0.5, eta_std=1.0, anchors=None):
        if anchors is not None and list(map(tuple, anchors)) != list(
            map(tuple, space.unique_points())
        ):
            raise ValueError(
                "The fixed physical amplitude anchors must match this retained n=8 parameter mesh"
            )
        self.anchors = list(
            map(tuple, anchors if anchors is not None else space.unique_points())
        )
        start = perf_counter()
        self.space = space
        A, Al, C, Cl = space.factors(1.0)
        self.Aop = Operator(A, Al)
        self.Cop = Operator(C, Cl)
        B = (C @ A + C @ Al + Cl @ A + Cl @ Al).toarray()
        R = qr(B, mode="economic", check_finite=True)[1]
        R = np.sign(np.diag(R))[:, None] * R
        n = space.n
        M = np.eye(n)[space.value_ids]
        Z = solve_triangular(R.T, M.T, lower=True)
        self.base_marginal_variances = np.sum(Z * Z, axis=0)
        self.base_variance = float(np.mean(self.base_marginal_variances))
        self.weight = self.base_variance / target_std**2
        self.R = block_diag(np.sqrt(self.weight) * R, np.eye(eta_count) / eta_std)
        self.n = n + eta_count
        self.target_std = target_std
        self.eta_std = eta_std
        self.prior_id = hashlib.sha256(
            self.R.tobytes() + np.asarray(space.value_ids, dtype=np.int64).tobytes()
        ).hexdigest()
        self.setup_seconds = perf_counter() - start

    @property
    def Q(self):
        return sp.csc_matrix(self.R.T @ self.R)  # Explicit small diagnostic only.

    def physical(self, w):
        return solve_triangular(self.R, w, lower=False)

    def whiten(self, p):
        return self.R @ p

    def whiten_jac(self, S):
        return solve_triangular(self.R.T, S.T, lower=True).T

    def solve(self, b):
        return solve_triangular(self.R, solve_triangular(self.R.T, b, lower=True), lower=False)

    def query_prior_variances(self):
        ids = self.space.value_ids + list(range(self.space.n, self.n))
        M = np.eye(self.n)[ids]
        Z = solve_triangular(self.R.T, M.T, lower=True)
        return np.sum(Z * Z, axis=0)

    def factor_energy(self, p):
        r = self.Cop.apply(self.Aop.apply(DD(p[: self.space.n]))).value()
        return self.weight * np.dot(r, r) + np.sum(p[self.space.n :] ** 2) / self.eta_std**2

    def info(self):
        return dict(
            prior_id=self.prior_id,
            theta_lambda=self.weight,
            base_mean_marginal_variance=self.base_variance,
            target_std=self.target_std,
            mean_anchor_variance=self.base_variance / self.weight,
            anchors=self.anchors,
            coefficient_order=self.space.alpha,
            coefficient_dofs=self.space.n,
            unique_value_nodes=len(self.space.value_ids),
            eta_count=self.n - self.space.n,
            kappa=self.space.kappa,
            coordinate="scaled coefficient jets and log gamma",
            factorization="QR of energy residual factor; triangular covariance actions",
            setup_seconds=self.setup_seconds,
        )


def frozen_prior(space, array_path, info_path):
    """Use the same R0 for every fit after checking it against the assembled factor."""
    info = json.loads(open(info_path).read())
    base = Prior(space, anchors=info["anchors"])
    with np.load(array_path) as a:
        R = a["R"].copy()
    difference = float(np.linalg.norm(R - base.R) / np.linalg.norm(R))
    if difference > 1e-10:
        raise ValueError("Regenerated base prior differs from supplied factor")
    base.R = R
    base.R.setflags(write=False)
    base.weight = info["theta_lambda"]
    base.target_std = info["target_std"]
    base.eta_std = 1.0
    base.base_variance = info["base_mean_marginal_variance"]
    base.prior_id = info["prior_id"]
    base.regenerated_factor_relative_difference = difference
    actual = hashlib.sha256(
        R.tobytes() + np.asarray(space.value_ids, dtype=np.int64).tobytes()
    ).hexdigest()
    if actual != base.prior_id:
        raise ValueError("Frozen R0 identity mismatch")
    definition = dict(
        kappa=space.kappa,
        alpha=space.alpha,
        anchors=base.anchors,
        graph=dict(n_vertices=space.graph.n_vertices, edges=space.graph.edges),
        coordinate="scaled_theta_jets_then_log_gamma",
        zero_mean=True,
    )
    base.prior_base_id = hashlib.sha256(
        json.dumps(definition, sort_keys=True).encode() + R.tobytes() + space.scale.tobytes()
    ).hexdigest()
    return base


def independent_value_variances(space, dps=70):
    """Original-edge endpoint precision plus conditional Matérn bridge variance.

    This avoids the refined precision assembly and its QR. Only original endpoints
    (94 coordinates for H4 on the inverse graph) enter the high-precision inverse.
    """
    graph = space.graph
    a = space.alpha
    coarse = JetSpace(graph, 1, a, space.kappa)
    m = 2 * a
    with mp.workdps(dps):
        kk = mp.mpf(float(space.kappa))
        base = [mp.mpf(v.numerator) / v.denominator for v in matern_coefficients(a)]
        ders = []
        for _ in range(2 * a):
            ders.append(base)
            base = [
                (j + 1) * base[j + 1] - base[j] if j + 1 < len(base) else -base[j]
                for j in range(len(base))
            ]

        def rho(r, s):
            return (
                kk ** (r + 1 - 2 * a)
                * mp.exp(-kk * s)
                * sum(v * (kk * s) ** j for j, v in enumerate(ders[r]))
            )

        Q = mp.matrix(coarse.n)
        edge_info = []
        for e, (_, _, length) in enumerate(graph.edges):
            L = mp.mpf(float(length))
            E, _ = covariance_reference(a, float(length), space.kappa, dps=dps)
            ids = np.r_[coarse.ids[e][0], coarse.ids[e][1]]
            for i in range(m):
                for j in range(m):
                    Q[int(ids[i]), int(ids[j])] += E[i, j]
            Sig = mp.matrix(m)
            for i in range(a):
                for j in range(a):
                    v = (-1) ** j * rho(i + j, 0) if (i + j) % 2 == 0 else 0
                    Sig[i, j] = Sig[a + i, a + j] = v
                    Sig[i, a + j] = (-1) ** i * rho(i + j, L)
                    Sig[a + i, j] = (-1) ** j * rho(i + j, L)
            edge_info.append((ids, Sig**-1, L))
        Cov = Q**-1
        variances = [float(Cov[i, i]) for i in range(graph.n_vertices)]
        for e, (_, _, length) in enumerate(graph.edges):
            ids, Si, L = edge_info[e]
            Ce = mp.matrix([[Cov[int(i), int(j)] for j in ids] for i in ids])
            for j in range(1, space.ns):
                s = L * j / space.ns
                k = mp.matrix(
                    [
                        [(-1) ** r * rho(r, s) for r in range(a)]
                        + [rho(r, L - s) for r in range(a)]
                    ]
                )
                M = k * Si
                bridge = rho(0, 0) - (M * k.T)[0]
                variances.append(float((M * Ce * M.T)[0] + bridge))
    return np.array(variances)
