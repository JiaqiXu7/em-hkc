"""Piecewise linear finite elements with nonlinear reaction and Robin coupling."""

from time import perf_counter

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as sla

from .graph import quadrature
from .kernel import assets
from .state import Solution, inf


class DiscreteModel:
    def activate(self, sol):
        if sol.tag[0] != id(self):
            raise ValueError("Solution/model mismatch")
        if (sol.x.tobytes(), sol.lam.tobytes()) != sol.tag[-2:]:
            raise ValueError("Stale linearization state")
        for k, v in sol.context.items():
            setattr(self, k, v)

    def solve(
        self, f, p=None, a_fn=None, gamma=None, initial=None, maxiter=50, ctol=1e-10, stol=1e-9
    ):
        start = perf_counter()
        self.prepare(f, p, a_fn, gamma)
        x = np.zeros(self.n) if initial is None else initial.x.copy()
        history = []
        linear = 0.0
        backward = 0.0
        cost = 0.0
        nfac = 0
        trials = 0
        status = "max_iterations"
        for it in range(maxiter + 1):
            F, K = self.residual(x)
            if inf(F) <= ctol and linear <= 1e-10:
                status = "success"
                break
            if it == maxiter:
                break
            t = perf_counter()
            fac = sla.splu(K)
            dx = fac.solve(-F)
            nfac += 1
            for _ in range(3):
                rr = -F - K @ dx
                den = abs(K) @ abs(dx) + abs(F)
                backward = float(
                    np.max(np.divide(abs(rr), den, out=np.zeros_like(rr), where=den > 0))
                )
                if backward <= 2e-12:
                    break
                dx += fac.solve(rr)
            cost += perf_counter() - t
            linear = inf(K @ dx + F) / max(1.0, inf(F))
            step = 1.0
            accepted = False
            for _ in range(18):
                trials += 1
                xn = x + step * dx
                Fn, _ = self.residual(xn)
                if (
                    np.linalg.norm(Fn) <= (1 - 1e-4 * step) * np.linalg.norm(F)
                    or inf(Fn) <= ctol
                ):
                    accepted = True
                    break
                step *= 0.5
            history.append(
                dict(
                    iteration=it,
                    raw_constraint=inf(F),
                    linear_residual=linear,
                    componentwise_backward_error=backward,
                    step=step,
                    accepted=accepted,
                )
            )
            if not accepted:
                status = "line_search_failed"
                break
            x = xn
        F, K = self.residual(x)
        t = perf_counter()
        fac = sla.splu(K)
        nfac += 1
        cost += perf_counter() - t
        flux = -self.ga[: self.graph.n_vertices] * x[: self.graph.n_vertices]
        deriv = self.endD @ x
        for v, inc in enumerate(self.graph.inc):
            for e, end, sgn in inc:
                flux[v] += sgn * self.aend[2 * e + end] * deriv[2 * e + end]
        metrics = dict(
            status=status,
            iterations=it,
            scaled_constraint=inf(F),
            raw_constraint=inf(F),
            stationarity=inf(F),
            linear_residual=linear,
            componentwise_backward_error=backward,
            flux_residual=inf(flux),
            strong_trace_flux_residual=inf(flux),
            discrete_balance_residual=inf(F[: self.graph.n_vertices]),
            continuity_residual=0.0,
            dofs=self.n,
            constraints=self.n,
            auxiliary_variables=0,
            system_dimension=self.n,
            factor_nonzeros=fac.L.nnz + fac.U.nnz,
            factorization_count=nfac,
            line_search_trial_count=trials,
            assembly_seconds=self.assembly_seconds,
            factor_and_solve_seconds=cost,
            solve_seconds=perf_counter() - start,
        )
        context = {k: getattr(self, k) for k in self.context_keys}
        return Solution(
            x,
            np.empty(0),
            status,
            metrics,
            history,
            K,
            fac,
            context,
            (
                id(self),
                None if p is None else p.tobytes(),
                id(f),
                self.ns,
                self.method,
                tuple(tuple(e) for e in self.graph.edges),
                None
                if self.coef is None
                else (self.coef.alpha, self.coef.ns, self.coef.kappa, assets()[1]["table_id"]),
                x.tobytes(),
                b"",
            ),
        )

    def sensitivity(self, sol, Hobs):
        self.activate(sol)
        P = self.parameter_jacobian(sol.x)
        adj = sol.factor.solve(Hobs.T.toarray(), trans="T")
        return -np.asarray(adj.T @ P)

    def setup_ends(self):
        self.endpoints = [
            (e, end * L) for e, (_, _, L) in enumerate(self.graph.edges) for end in [0, 1]
        ]
        self.endD = self.evaluate_matrix(self.endpoints, 1)
        if self.coef:
            self.endT = self.coef.evaluate_matrix(self.endpoints)

    def gamma_prepare(self, p, gamma, a_fn):
        self.ga = np.zeros(self.n)
        if self.coef is not None:
            self.ga[self.unknown] = np.exp(p[self.coef.n :])
            self.aend = np.exp(self.endT @ p[: self.coef.n])
        else:
            self.ga[: self.graph.n_vertices] = gamma
            self.aend = np.array([a_fn(e, s, 0) for e, s in self.endpoints])

    def robin_parameter_jacobian(self, x):
        return sp.coo_matrix(
            (
                self.ga[self.unknown] * x[self.unknown],
                (self.unknown, self.coef.n + np.arange(len(self.unknown))),
            ),
            shape=(self.n, self.np),
        ).tocsc()


class FEMModel(DiscreteModel):
    def __init__(
        self,
        graph,
        ns,
        c=1.0,
        beta=1.0,
        coefficient=None,
        unknown_vertices=(),
        qorder=8,
        degree=1,
    ):
        start = perf_counter()
        if degree != 1:
            raise ValueError("The reference discretization uses P1 elements.")
        self.graph = graph
        self.ns = ns
        self.degree = degree
        self.method = f"P{degree}_FEM"
        self.c = c
        self.beta = beta
        self.coef = coefficient
        self._loads = {}
        self.unknown = np.array(unknown_vertices, int)
        self.np = 0 if coefficient is None else coefficient.n + len(self.unknown)
        self.ids = []
        n = graph.n_vertices
        for a, b, L in graph.edges:
            self.ids.append(np.r_[a, np.arange(n, n + degree * ns - 1), b])
            n += degree * ns - 1
        self.n = n
        self.points, self.weights = quadrature(graph, ns, qorder)
        self.B = self.evaluate_matrix(self.points)
        self.D = self.evaluate_matrix(self.points, 1)
        if coefficient:
            self.T = sp.hstack(
                [
                    coefficient.evaluate_matrix(self.points),
                    sp.csr_matrix((len(self.points), len(self.unknown))),
                ],
                format="csr",
            )
        self.setup_ends()
        self.context_keys = ["a", "ga", "aend", "A", "rhs"]
        self.assembly_seconds = perf_counter() - start

    def evaluate_matrix(self, points, derivative=0):
        rows = []
        cols = []
        vals = []
        for r, (e, t) in enumerate(points):
            h = self.graph.edges[e][2] / self.ns
            j = min(int(t / h), self.ns - 1)
            x = (t - j * h) / h
            v = [1 - x, x] if derivative == 0 else [-1 / h, 1 / h]
            ix = self.ids[e][self.degree * j : self.degree * j + self.degree + 1]
            rows.extend([r] * len(ix))
            cols.extend(ix)
            vals.extend(v)
        return sp.coo_matrix((vals, (rows, cols)), shape=(len(points), self.n)).tocsr()

    def prepare(self, f, p, a_fn, gamma):
        self.gamma_prepare(p, gamma, a_fn)
        self.a = (
            np.exp(self.T @ p)
            if self.coef
            else np.array([a_fn(e, s, 0) for e, s in self.points])
        )
        self.A = (
            self.D.T @ sp.diags(self.weights * self.a) @ self.D + sp.diags(self.ga)
        ).tocsc()
        if f not in self._loads:
            self._loads[f] = self.B.T @ (
                self.weights * np.array([f(e, s, 0) for e, s in self.points])
            )
        self.rhs = self._loads[f]

    def residual(self, x):
        uq = self.B @ x
        F = (
            self.A @ x
            + self.B.T @ (self.weights * (self.c * uq + self.beta * uq**3))
            - self.rhs
        )
        K = (
            self.A
            + self.B.T @ sp.diags(self.weights * (self.c + 3 * self.beta * uq**2)) @ self.B
        ).tocsc()
        return F, K

    def parameter_jacobian(self, x):
        return self.D.T @ sp.diags(
            self.weights * self.a * (self.D @ x)
        ) @ self.T + self.robin_parameter_jacobian(x)
