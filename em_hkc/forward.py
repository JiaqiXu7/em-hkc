"""Hermite collocation for nonlinear diffusion with Kirchhoff or Robin junctions."""

from dataclasses import dataclass
from time import perf_counter

import mpmath as mp
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as sla

from .dd import DD, Operator, cat
from .graph import JetSpace
from .kernel import assets, covariance_reference
from .state import Solution, scatter


@dataclass
class FullSolution(Solution):
    x_lo: object = None
    lam_lo: object = None
    mu: object = None
    mu_lo: object = None
    eta_f: object = None
    eta_f_lo: object = None
    r_f: object = None
    r_f_lo: object = None


class EMModel:
    """Five-block Newton system for the state and its implicit derivative.

    Each interval keeps the factors A and C separate. The Newton step and
    adjoint use the same linearization, including the two endpoint equations
    at order five. See Sections 2 and 5 of the paper.
    """

    def __init__(
        self,
        graph,
        ns,
        alpha=5,
        kappa=1.5,
        c=1.0,
        beta=1.0,
        closure=True,
        spectral=False,
        coefficient=None,
        unknown_vertices=(),
    ):
        start = perf_counter()
        if spectral and alpha > 4:
            raise ValueError("Order five uses independent edge slopes at each vertex.")
        self.graph = graph
        self.space = JetSpace(graph, ns, alpha, kappa)
        self.n = self.space.n
        self.c = c
        self.beta = beta
        self.closure_order = max(alpha - 3, 0) if closure else 0
        self.closure = bool(self.closure_order)
        self.spectral = spectral
        self.coef = coefficient
        self.unknown = np.array(unknown_vertices, int)
        self.np = 0 if coefficient is None else coefficient.n + len(self.unknown)
        if coefficient is not None and coefficient.alpha < self.closure_order + 2:
            raise ValueError("Coefficient space has insufficient point-trace regularity")
        self.qscale = self.space.hbar ** (2 * alpha - 1)
        self.A, self.Al, self.C, self.Cl = self.space.factors(self.qscale)
        self.Aop = Operator(self.A, self.Al)
        self.ATop = self.Aop.transpose()
        self.Cop = Operator(self.C, self.Cl)
        self.CTop = self.Cop.transpose()
        self.q = self.A.shape[0]
        self.Iq = sp.eye(self.q, format="csc")
        self._loads = {}
        pts = []
        ids = []
        if spectral:
            for inc in graph.inc:
                e, end, _ = inc[0]
                pts.append((e, graph.edges[e][2] * end))
                ids.append(self.space.ids[e][ns * end])
        for e, (_, _, L) in enumerate(graph.edges):
            for j in range(1, ns) if spectral else range(ns + 1):
                pts.append((e, j * L / ns))
                ids.append(self.space.ids[e][j])
        self.points = pts
        self.ids = np.array(ids)
        self.nc = len(pts)
        self.ends = [(e, end * L) for e, (_, _, L) in enumerate(graph.edges) for end in (0, 1)]
        self.eids = np.array(
            [self.space.ids[e][ns * end] for e in range(len(graph.edges)) for end in (0, 1)]
        )
        self.nd = len(self.ends)
        self.ne = self.nd * self.closure_order
        self.nv = graph.n_vertices
        self.fr = []
        self.fe = []
        self.fs = []
        for v, inc in enumerate(graph.inc):
            for e, end, sign in inc:
                self.fr.append(v)
                self.fe.append(2 * e + end)
                self.fs.append(sign)
        self.fr = np.array(self.fr)
        self.fe = np.array(self.fe)
        self.fs = np.array(self.fs)
        sr = []
        sc = []
        sv = []
        scales = []
        r = 0
        if spectral:
            for inc in graph.inc:
                ref = self.eids[2 * inc[0][0] + inc[0][1], 2]
                for e, end, _ in inc[1:]:
                    sr.extend([r, r])
                    sc.extend([ref, self.eids[2 * e + end, 2]])
                    sv.extend([1.0, -1.0])
                    scales.append(self.space.hbar**2)
                    r += 1
                if alpha == 4:
                    for e, end, sign in inc:
                        sr.append(r)
                        sc.append(self.eids[2 * e + end, 3])
                        sv.append(sign)
                    scales.append(self.space.hbar**3)
                    r += 1
        self.extra = sp.coo_matrix((sv, (sr, sc)), shape=(r, self.n)).tocsr()
        self.m = self.nc + self.ne + self.nv + r
        self.rs = np.r_[
            np.full(self.nc, self.space.hbar**2),
            *[
                np.full(self.nd, self.space.hbar ** (j + 2))
                for j in range(1, self.closure_order + 1)
            ],
            np.full(self.nv, self.space.hbar),
            scales,
        ]
        self.nt = max(2, self.closure_order + 2)
        if coefficient:
            self.T = [
                sp.hstack(
                    [
                        coefficient.evaluate_matrix(pts, j),
                        sp.csr_matrix((len(pts), len(self.unknown))),
                    ],
                    format="csr",
                )
                for j in range(self.nt)
            ]
            self.TE = [
                sp.hstack(
                    [
                        coefficient.evaluate_matrix(self.ends, j),
                        sp.csr_matrix((self.nd, len(self.unknown))),
                    ],
                    format="csr",
                )
                for j in range(self.nt)
            ]
        self.assembly_seconds = perf_counter() - start

    def coefficients(self, p, a_fn, gamma):
        if self.coef is None:
            self.av = [
                np.array([a_fn(e, s, j) for e, s in self.points]) for j in range(self.nt)
            ]
            self.ev = [np.array([a_fn(e, s, j) for e, s in self.ends]) for j in range(self.nt)]
            self.ga = np.asarray(gamma)
            self.t = self.te = None
        else:
            self.t = [T @ p for T in self.T]
            self.te = [T @ p for T in self.TE]

            def deriv(t):
                a = np.exp(t[0])
                v = [a, a * t[1]]
                if self.nt >= 3:
                    v.append(a * (t[2] + t[1] ** 2))
                if self.nt >= 4:
                    v.append(a * (t[3] + 3 * t[1] * t[2] + t[1] ** 3))
                return v

            self.av = deriv(self.t)
            self.ev = deriv(self.te)
            self.ga = np.zeros(self.nv)
            self.ga[self.unknown] = np.exp(p[self.coef.n :])

    def prepare(self, p, a_fn, gamma, f):
        self.coefficients(p, a_fn, gamma)
        if f not in self._loads:
            self._loads[f] = [np.array([f(e, s, 0) for e, s in self.points])] + [
                np.array([f(e, s, j) for e, s in self.ends])
                for j in range(1, self.closure_order + 1)
            ]
        self.sources = self._loads[f]

    def physical(self, x, lam=None):
        x = DD.wrap(x)
        u = x * self.space.scale
        v = u[self.ids]
        ve = u[self.eids]
        a, a1 = self.av[:2]
        ae, ae1 = self.ev[:2]
        c = self.c
        b = self.beta
        rr = []
        cc = []
        vh = []
        vl = []

        def put(rows, cols, val):
            value = DD.wrap(val)
            value = value * self.rs[rows] * self.space.scale[cols]
            rr.extend(rows)
            cc.extend(cols)
            vh.extend(np.broadcast_to(value.h, np.shape(rows)))
            vl.extend(np.broadcast_to(value.l, np.shape(rows)))

        r = np.arange(self.nc)
        raw = [-v[:, 2] * a - v[:, 1] * a1 + v[:, 0] * c + v[:, 0] ** 3 * b - self.sources[0]]
        put(r, self.ids[:, 0], c + 3 * b * v[:, 0] ** 2)
        put(r, self.ids[:, 1], -a1)
        put(r, self.ids[:, 2], -a)
        if self.closure_order >= 1:
            ae2 = self.ev[2]
            r = self.nc + np.arange(self.nd)
            raw.append(
                -ve[:, 3] * ae
                - 2 * ve[:, 2] * ae1
                - ve[:, 1] * ae2
                + (c + 3 * b * ve[:, 0] ** 2) * ve[:, 1]
                - self.sources[1]
            )
            put(r, self.eids[:, 0], 6 * b * ve[:, 0] * ve[:, 1])
            put(r, self.eids[:, 1], c + 3 * b * ve[:, 0] ** 2 - ae2)
            put(r, self.eids[:, 2], -2 * ae1)
            put(r, self.eids[:, 3], -ae)
        if self.closure_order >= 2:
            ae3 = self.ev[3]
            r = self.nc + self.nd + np.arange(self.nd)
            raw.append(
                -ve[:, 4] * ae
                - 3 * ve[:, 3] * ae1
                - 3 * ve[:, 2] * ae2
                - ve[:, 1] * ae3
                + (c + 3 * b * ve[:, 0] ** 2) * ve[:, 2]
                + 6 * b * ve[:, 0] * ve[:, 1] ** 2
                - self.sources[2]
            )
            put(r, self.eids[:, 0], 6 * b * (ve[:, 0] * ve[:, 2] + ve[:, 1] ** 2))
            put(r, self.eids[:, 1], 12 * b * ve[:, 0] * ve[:, 1] - ae3)
            put(r, self.eids[:, 2], c + 3 * b * ve[:, 0] ** 2 - 3 * ae2)
            put(r, self.eids[:, 3], -3 * ae1)
            put(r, self.eids[:, 4], -ae)
        off = self.nc + self.ne
        flux = []
        for vertex, inc in enumerate(self.graph.inc):
            f = -u[vertex] * self.ga[vertex]
            for edge, end, sign in inc:
                f = f + u[self.eids[2 * edge + end, 1]] * (sign * ae[2 * edge + end])
            flux.append(f)
        raw.append(DD(np.array([f.h for f in flux]), np.array([f.l for f in flux])))
        put(off + self.fr, self.eids[self.fe, 1], self.fs * ae[self.fe])
        put(off + np.arange(self.nv), np.arange(self.nv), -self.ga)
        if self.extra.shape[0]:
            raw.append(Operator(self.extra).apply(u))
            q = self.extra.tocoo()
            put(off + self.nv + q.row, q.col, q.data)
        raw = cat(raw)
        J = sp.coo_matrix((vh, (rr, cc)), shape=(self.m, self.n)).tocsc()
        Jl = sp.coo_matrix((vl, (rr, cc)), shape=(self.m, self.n)).tocsc()
        hr = []
        hc = []
        hh = []
        hl = []

        def hput(ids, i, j, val):
            val = DD.wrap(val) * self.space.scale[ids[:, i]] * self.space.scale[ids[:, j]]
            hr.extend(ids[:, i])
            hc.extend(ids[:, j])
            hh.extend(val.h)
            hl.extend(val.l)

        if lam is not None:
            ell = DD.wrap(lam) * self.rs
            hput(self.ids, 0, 0, ell[: self.nc] * 6 * b * v[:, 0])
            if self.closure_order >= 1:
                multiplier = ell[self.nc : self.nc + self.nd]
                hput(self.eids, 0, 0, multiplier * 6 * b * ve[:, 1])
                hput(self.eids, 0, 1, multiplier * 6 * b * ve[:, 0])
                hput(self.eids, 1, 0, multiplier * 6 * b * ve[:, 0])
            if self.closure_order >= 2:
                multiplier = ell[self.nc + self.nd : self.nc + 2 * self.nd]
                hput(self.eids, 0, 0, multiplier * 6 * b * ve[:, 2])
                hput(self.eids, 1, 1, multiplier * 12 * b * ve[:, 0])
                for i, j, z in [
                    (0, 1, 12 * b * ve[:, 1]),
                    (1, 0, 12 * b * ve[:, 1]),
                    (0, 2, 6 * b * ve[:, 0]),
                    (2, 0, 6 * b * ve[:, 0]),
                ]:
                    hput(self.eids, i, j, multiplier * z)
        H = sp.coo_matrix((hh, (hr, hc)), shape=(self.n, self.n)).tocsc()
        Hl = sp.coo_matrix((hl, (hr, hc)), shape=(self.n, self.n)).tocsc()
        return raw * self.rs, J, Jl, H, Hl, raw

    def parameter_jacobians(self, x, lam):
        if self.coef is None:
            raise ValueError("Parameter field required")
        u = DD.wrap(x).value() * self.space.scale
        v = u[self.ids]
        ve = u[self.eids]
        ell = DD.wrap(lam).value() * self.rs
        a, a1 = self.av[:2]
        ae, ae1 = self.ev[:2]
        T0, T1 = self.T[:2]
        E0, E1 = self.TE[:2]
        Pp = sp.diags(-a * v[:, 2] - a1 * v[:, 1]) @ T0 + sp.diags(-a * v[:, 1]) @ T1
        blocks = [Pp]
        W = (
            scatter(self.ids[:, 1], ell[: self.nc], self.n)
            @ (sp.diags(-a1) @ T0 + sp.diags(-a) @ T1)
            + scatter(self.ids[:, 2], ell[: self.nc], self.n) @ sp.diags(-a) @ T0
        )
        if self.closure_order >= 1:
            ae2 = self.ev[2]
            E2 = self.TE[2]
            multiplier = ell[self.nc : self.nc + self.nd]
            P = (
                sp.diags(-ae * ve[:, 3] - 2 * ae1 * ve[:, 2] - ae2 * ve[:, 1]) @ E0
                + sp.diags(-2 * ae * ve[:, 2] - 2 * ae1 * ve[:, 1]) @ E1
                + sp.diags(-ae * ve[:, 1]) @ E2
            )
            blocks.append(P)
            W += scatter(self.eids[:, 1], multiplier, self.n) @ (
                sp.diags(-ae2) @ E0 + sp.diags(-2 * ae1) @ E1 + sp.diags(-ae) @ E2
            )
            W += (
                scatter(self.eids[:, 2], multiplier, self.n)
                @ (sp.diags(-2 * ae1) @ E0 + sp.diags(-2 * ae) @ E1)
                + scatter(self.eids[:, 3], multiplier, self.n) @ sp.diags(-ae) @ E0
            )
        if self.closure_order >= 2:
            ae3 = self.ev[3]
            E3 = self.TE[3]
            multiplier = ell[self.nc + self.nd : self.nc + 2 * self.nd]
            P = (
                sp.diags(
                    -ae * ve[:, 4] - 3 * ae1 * ve[:, 3] - 3 * ae2 * ve[:, 2] - ae3 * ve[:, 1]
                )
                @ E0
            )
            P += (
                sp.diags(-3 * ae * ve[:, 3] - 6 * ae1 * ve[:, 2] - 3 * ae2 * ve[:, 1]) @ E1
                + sp.diags(-3 * ae * ve[:, 2] - 3 * ae1 * ve[:, 1]) @ E2
                + sp.diags(-ae * ve[:, 1]) @ E3
            )
            blocks.append(P)
            W += scatter(self.eids[:, 1], multiplier, self.n) @ (
                sp.diags(-ae3) @ E0
                + sp.diags(-3 * ae2) @ E1
                + sp.diags(-3 * ae1) @ E2
                + sp.diags(-ae) @ E3
            )
            W += scatter(self.eids[:, 2], multiplier, self.n) @ (
                sp.diags(-3 * ae2) @ E0 + sp.diags(-6 * ae1) @ E1 + sp.diags(-3 * ae) @ E2
            )
            W += (
                scatter(self.eids[:, 3], multiplier, self.n)
                @ (sp.diags(-3 * ae1) @ E0 + sp.diags(-3 * ae) @ E1)
                + scatter(self.eids[:, 4], multiplier, self.n) @ sp.diags(-ae) @ E0
            )
        off = self.nc + self.ne
        Pvertex = (
            sp.coo_matrix(
                (self.fs * ae[self.fe] * ve[self.fe, 1], (self.fr, self.fe)),
                shape=(self.nv, self.nd),
            )
            @ E0
        )
        Pvertex += sp.coo_matrix(
            (
                -self.ga[self.unknown] * u[self.unknown],
                (self.unknown, self.coef.n + np.arange(len(self.unknown))),
            ),
            shape=(self.nv, self.np),
        )
        blocks.append(Pvertex)
        W += (
            scatter(self.eids[self.fe, 1], ell[off + self.fr] * self.fs * ae[self.fe], self.n)
            @ E0[self.fe]
        )
        W += sp.coo_matrix(
            (
                -ell[off + self.unknown] * self.ga[self.unknown],
                (self.unknown, self.coef.n + np.arange(len(self.unknown))),
            ),
            shape=(self.n, self.np),
        )
        if self.extra.shape[0]:
            blocks.append(sp.csr_matrix((self.extra.shape[0], self.np)))
        return (sp.diags(self.rs) @ sp.vstack(blocks, format="csc")).tocsc(), (
            sp.diags(self.space.scale) @ W
        ).tocsc()

    def augmented(self, J, Jl, H, Hl):
        K = sp.bmat(
            [
                [H, J.T, self.A.T, None, None],
                [J, None, None, None, None],
                [self.A, None, None, -self.Iq, None],
                [None, None, -self.Iq, None, self.C.T],
                [None, None, None, self.C, -self.Iq],
            ],
            format="csc",
        )
        Z = sp.csr_matrix((self.q, self.q))
        Zm = sp.csr_matrix((self.m, self.m))
        L = sp.bmat(
            [
                [Hl, Jl.T, self.Al.T, None, None],
                [Jl, Zm, None, None, None],
                [self.Al, None, Z, Z, None],
                [None, None, Z, Z, self.Cl.T],
                [None, None, None, self.Cl, Z],
            ],
            format="csc",
        )
        return K, L

    def parts(self, z):
        n = self.n
        m = self.m
        q = self.q
        return (
            z[:n],
            z[n : n + m],
            z[n + m : n + m + q],
            z[n + m + q : n + m + 2 * q],
            z[n + m + 2 * q :],
        )

    def full_residual(self, z):
        x, lam, mu, eta, r = self.parts(z)
        F, J, Jl, H, Hl, raw = self.physical(x, lam)
        jt = Operator(J.T, Jl.T).apply(lam)
        g = jt + self.ATop.apply(mu)
        ax = self.Aop.apply(x)
        ce = self.Cop.apply(eta)
        ctr = self.CTop.apply(r)
        blocks = [g, F, ax - eta, ctr - mu, ce - r]
        qx = self.ATop.apply(self.CTop.apply(self.Cop.apply(ax)))
        orig = qx + jt
        denominator = max(1.0, qx.norminf(), jt.norminf())
        metrics = dict(
            scaled_constraint=F.norminf(),
            raw_constraint=raw.norminf(),
            stationarity=orig.norminf() / denominator,
            full_stationarity=g.norminf() / denominator,
            original_stationarity_inf=orig.norminf(),
            stationarity_denominator=denominator,
            factor_coordinate_residual=blocks[2].norminf(),
            factor_dual_residual=blocks[3].norminf(),
            factor_residual=blocks[4].norminf(),
            five_block_residuals=[b.norminf() for b in blocks],
            raw_pde_residual=raw[: self.nc].norminf(),
            raw_endpoint_r1=raw[self.nc : self.nc + self.nd].norminf()
            if self.closure_order
            else None,
            raw_endpoint_r2=raw[self.nc + self.nd : self.nc + 2 * self.nd].norminf()
            if self.closure_order >= 2
            else None,
            flux_residual=raw[self.nc + self.ne : self.nc + self.ne + self.nv].norminf(),
            original_energy=0.5 * float(np.sum(self.Cop.apply(ax).value() ** 2)) / self.qscale,
            objective=0.5 * float(np.sum(r.value() ** 2)) / self.qscale,
        )
        return cat(blocks), J, Jl, H, Hl, metrics

    def solve(
        self, f, p=None, a_fn=None, gamma=None, initial=None, maxiter=50, ctol=1e-10, stol=1e-9
    ):
        start = perf_counter()
        self.prepare(p, a_fn, gamma, f)
        n = self.n
        m = self.m
        q = self.q
        if initial is None:
            z = DD(np.zeros(n + m + 3 * q))
        else:
            z = cat(
                [
                    DD(initial.x, getattr(initial, "x_lo", 0.0)),
                    DD(initial.lam, getattr(initial, "lam_lo", 0.0)),
                    DD(initial.mu, initial.mu_lo),
                    DD(initial.eta_f, initial.eta_f_lo),
                    DD(initial.r_f, initial.r_f_lo),
                ]
            )

        def quality(metrics):
            return max(
                metrics["scaled_constraint"] / ctol,
                metrics["raw_constraint"] / 1e-9,
                metrics["stationarity"] / stol,
                metrics["full_stationarity"] / stol,
                metrics["factor_coordinate_residual"] / 1e-23,
                metrics["factor_residual"] / 1e-20,
                metrics["factor_dual_residual"] / 1e-20,
            )

        hist = []
        nfac = 0
        trials = 0
        linear = 0.0
        back = 0.0
        seconds = 0.0
        status = "max_iterations"
        for it in range(maxiter + 1):
            R, J, Jl, H, Hl, metrics = self.full_residual(z)
            merit = quality(metrics)
            if merit <= 1 and linear <= 1e-10:
                status = "success"
                break
            if it == maxiter:
                break
            K, Kl = self.augmented(J, Jl, H, Hl)
            op = Operator(K, Kl)
            t = perf_counter()
            try:
                fac = sla.splu(K)
                nfac += 1
                rhs = -R
                delta = DD(fac.solve(rhs.value()))
                for refinement in range(8):
                    rr = rhs - op.apply(delta)
                    den = (abs(K) + abs(Kl)) @ abs(delta.value()) + abs(rhs.value())
                    back = float(
                        np.max(
                            np.divide(
                                abs(rr.value()), den, out=np.zeros_like(den), where=den > 0
                            )
                        )
                    )
                    if rr.norminf() <= max(1e-29, 1e-25 * rhs.norminf()) and back <= 2e-12:
                        break
                    delta = delta + DD(fac.solve(rr.value()))
                # The reported and accepted residual belongs to the final corrected
                # delta, including an update performed on the last refinement pass.
                rr = rhs - op.apply(delta)
                den = (abs(K) + abs(Kl)) @ abs(delta.value()) + abs(rhs.value())
                back = float(
                    np.max(
                        np.divide(abs(rr.value()), den, out=np.zeros_like(den), where=den > 0)
                    )
                )
                linear = rr.norminf() / max(1.0, rhs.norminf())
                seconds += perf_counter() - t
                strict_target = max(1e-29, 1e-25 * rhs.norminf())
                linear_ok = bool(
                    np.isfinite(delta.h).all()
                    and np.isfinite(delta.l).all()
                    and np.isfinite(linear)
                    and np.isfinite(back)
                    and linear <= 1e-10
                    and back <= 2e-12
                    and rr.norminf() <= strict_target
                )
                if not linear_ok:
                    hist.append(
                        dict(
                            iteration=it,
                            **metrics,
                            step=0.0,
                            accepted=False,
                            linear_residual=linear,
                            componentwise_backward_error=back,
                            refinements=refinement + 1,
                            final_refinement_residual_refreshed=True,
                            refinement_absolute_residual=rr.norminf(),
                            refinement_absolute_target=strict_target,
                            status="linear_solve_failure",
                        )
                    )
                    status = "linear_solve_failure"
                    break
            except Exception as exc:
                seconds += perf_counter() - t
                linear = float("inf")
                back = float("inf")
                status = "linear_solve_failure"
                hist.append(
                    dict(
                        iteration=it,
                        **metrics,
                        step=0.0,
                        accepted=False,
                        status=status,
                        linear_exception=type(exc).__name__ + ": " + str(exc),
                        final_refinement_residual_refreshed=False,
                    )
                )
                break
            step = 1.0
            accepted = False
            for ls in range(18):
                trials += 1
                trial = z + delta * step
                Rn, _, _, _, _, mn = self.full_residual(trial)
                new = quality(mn)
                if new <= (1 - 1e-4 * step) * merit or new <= 1:
                    accepted = True
                    break
                step *= 0.5
            hist.append(
                dict(
                    iteration=it,
                    **metrics,
                    step=step,
                    accepted=accepted,
                    linear_residual=linear,
                    componentwise_backward_error=back,
                    refinements=refinement + 1,
                    final_refinement_residual_refreshed=True,
                    refinement_absolute_residual=rr.norminf(),
                    refinement_absolute_target=strict_target,
                )
            )
            if not accepted:
                status = "line_search_failed"
                break
            z = trial
        R, J, Jl, H, Hl, metrics = self.full_residual(z)
        K, Kl = self.augmented(J, Jl, H, Hl)
        t = perf_counter()
        try:
            fac = sla.splu(K)
            nfac += 1
        except Exception as exc:
            fac = None
            status = "linear_solve_failure"
            metrics["final_factor_exception"] = type(exc).__name__ + ": " + str(exc)
        seconds += perf_counter() - t
        x, lam, mu, eta, r = self.parts(z)
        metrics.update(
            status=status,
            iterations=it,
            linear_residual=linear,
            componentwise_backward_error=back,
            dofs=n,
            state_dofs=n,
            constraints=m,
            auxiliary_variables=3 * q,
            system_dimension=K.shape[0],
            factor_nonzeros=None if fac is None else fac.L.nnz + fac.U.nnz,
            factorization_count=nfac,
            line_search_trial_count=trials,
            assembly_seconds=self.assembly_seconds,
            factor_and_solve_seconds=seconds,
            solve_seconds=perf_counter() - start,
            continuity_residual=0.0,
            energy_relation_relative_difference=abs(
                metrics["objective"] - metrics["original_energy"]
            )
            / max(abs(metrics["original_energy"]), 1e-300),
            residual_arithmetic="double_double",
        )
        ctx = {k: getattr(self, k) for k in ["av", "ev", "ga", "t", "te", "sources"]}
        tag = (
            id(self),
            None if p is None else p.tobytes(),
            id(f),
            self.space.alpha,
            self.closure_order,
            self.space.ns,
            self.space.kappa,
            assets()[1]["table_id"],
            z.h.tobytes(),
            z.l.tobytes(),
        )
        sol = FullSolution(
            x.h,
            lam.h,
            status,
            metrics,
            hist,
            K,
            fac,
            ctx,
            tag,
            x.l,
            lam.l,
            mu.h,
            mu.l,
            eta.h,
            eta.l,
            r.h,
            r.l,
        )
        sol.K_lo = Kl
        return sol

    def solution_vector(self, sol):
        return cat(
            [
                DD(sol.x, sol.x_lo),
                DD(sol.lam, sol.lam_lo),
                DD(sol.mu, sol.mu_lo),
                DD(sol.eta_f, sol.eta_f_lo),
                DD(sol.r_f, sol.r_f_lo),
            ]
        )

    def activate(self, sol):
        z = self.solution_vector(sol)
        if (
            sol.tag[0] != id(self)
            or z.h.tobytes() != sol.tag[-2]
            or z.l.tobytes() != sol.tag[-1]
        ):
            raise ValueError("Stale full-factor linearization")
        for k, v in sol.context.items():
            setattr(self, k, v)

    def sensitivity(self, sol, Hobs):
        self.activate(sol)
        P, W = self.parameter_jacobians(DD(sol.x, sol.x_lo), DD(sol.lam, sol.lam_lo))
        rhs = np.vstack([Hobs.T.toarray(), np.zeros((self.m + 3 * self.q, Hobs.shape[0]))])
        adj = sol.factor.solve(rhs, trans="T")
        # A correction at the same final KKT point improves all observation RHS.
        rr = rhs - sol.K.T @ adj - sol.K_lo.T @ adj
        adj += sol.factor.solve(rr, trans="T")
        return -np.asarray(adj[: self.n].T @ W + adj[self.n : self.n + self.m].T @ P)

    def evaluate(self, sol, points, derivative=0):
        return self.space.evaluate(sol.x, points, derivative, sol.x_lo)

    def factor_apply(self, x, x_lo=None):
        return self.Cop.apply(self.Aop.apply(DD(x, 0.0 if x_lo is None else x_lo))).value()

    def qaction(self, x, x_lo=None):
        return self.ATop.apply(
            self.CTop.apply(
                self.Cop.apply(self.Aop.apply(DD(x, 0.0 if x_lo is None else x_lo)))
            )
        ).value()

    def residual(self, x, lam=None, with_parameter=False):
        if with_parameter:
            return self.parameter_jacobians(x, lam)
        F, J, Jl, H, Hl, raw = self.physical(x, lam)
        return F.value(), J + Jl, H + Hl, raw.value()

    def independent_check(self, sol, dps=100):
        """Original CM quadratic form from independent covariance plus boundary energy."""
        self.activate(sol)
        alpha = self.space.alpha
        with mp.workdps(dps):
            x = [mp.mpf(float(a)) + mp.mpf(float(b)) for a, b in zip(sol.x, sol.x_lo)]
            lam = [mp.mpf(float(a)) + mp.mpf(float(b)) for a, b in zip(sol.lam, sol.lam_lo)]
            qx = [mp.mpf(0)] * self.n
            energy = mp.mpf(0)
            for e, arr in enumerate(self.space.ids):
                h = mp.mpf(float(self.space.h[e]))
                E, _ = covariance_reference(
                    alpha, 1.0, float(self.space.kappa * self.space.h[e]), dps=dps
                )
                weight = mp.mpf(float(self.qscale)) * h ** (1 - 2 * alpha)
                for j in range(self.space.ns):
                    ids = np.r_[arr[j], arr[j + 1]]
                    b = mp.matrix([x[i] for i in ids])
                    v = weight * E * b
                    energy += (b.T * v)[0] / 2
                    for i, vv in zip(ids, v):
                        qx[i] += vv
            u = [x[i] * mp.mpf(float(self.space.scale[i])) for i in range(self.n)]
            jt = [mp.mpf(0)] * self.n
            c = mp.mpf(float(self.c))
            beta = mp.mpf(float(self.beta))

            def add(row, ids, values):
                for i, value in zip(ids, values):
                    jt[i] += (
                        lam[row]
                        * mp.mpf(float(self.rs[row]))
                        * value
                        * mp.mpf(float(self.space.scale[i]))
                    )

            for row, ids in enumerate(self.ids):
                add(
                    row,
                    ids[:3],
                    [
                        c + 3 * beta * u[ids[0]] ** 2,
                        -mp.mpf(float(self.av[1][row])),
                        -mp.mpf(float(self.av[0][row])),
                    ],
                )
            for j, ids in enumerate(self.eids):
                a = [mp.mpf(float(v[j])) for v in self.ev]
                v = [u[i] for i in ids]
                if self.closure_order >= 1:
                    add(
                        self.nc + j,
                        ids[:4],
                        [
                            6 * beta * v[0] * v[1],
                            c + 3 * beta * v[0] ** 2 - a[2],
                            -2 * a[1],
                            -a[0],
                        ],
                    )
                if self.closure_order >= 2:
                    add(
                        self.nc + self.nd + j,
                        ids[:5],
                        [
                            6 * beta * (v[0] * v[2] + v[1] ** 2),
                            12 * beta * v[0] * v[1] - a[3],
                            c + 3 * beta * v[0] ** 2 - 3 * a[2],
                            -3 * a[1],
                            -a[0],
                        ],
                    )
            off = self.nc + self.ne
            for v, inc in enumerate(self.graph.inc):
                add(off + v, [v], [-mp.mpf(float(self.ga[v]))])
                for e, end, sign in inc:
                    add(
                        off + v,
                        [self.eids[2 * e + end, 1]],
                        [sign * mp.mpf(float(self.ev[0][2 * e + end]))],
                    )
            coo = self.extra.tocoo()
            for r, i, v in zip(coo.row, coo.col, coo.data):
                add(off + self.nv + r, [i], [mp.mpf(float(v))])
            original_inf = max(abs(a + b) for a, b in zip(qx, jt))
            original_den = max(mp.mpf(1), max(abs(a) for a in qx), max(abs(a) for a in jt))
            station = float(original_inf / original_den)
            exact_energy = float(energy / mp.mpf(float(self.qscale)))
        return dict(
            independent_stationarity=station,
            independent_stationarity_inf=float(original_inf),
            independent_stationarity_denominator=float(original_den),
            independent_energy=exact_energy,
            energy_relative_difference=abs(exact_energy - sol.metrics["objective"])
            / max(abs(exact_energy), 1e-300),
            reference_dps=dps,
            reference="stationary_covariance_plus_half_line_boundary_energy",
        )
