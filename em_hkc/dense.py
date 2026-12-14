"""Declared dense covariance references, with independent MP fallback for order five."""

from time import perf_counter

import mpmath as mp
import numpy as np
import scipy.sparse.linalg as sla
from scipy.linalg import lstsq, null_space, solve_triangular

from .dd import DD, cat
from .forward import FullSolution
from .kernel import assets, covariance_reference
from .state import Solution, inf


def spectral_dense(model, f, a_fn, gamma, maxiter=50, ctol=1e-10, stol=1e-9):
    start = perf_counter()
    model.prepare(None, a_fn, gamma, f)
    n = model.n
    nc = model.nc
    x = np.zeros(n)
    lam = np.zeros(model.m)
    F, J, _, _ = model.residual(x)
    B = J[nc:].toarray()
    Z = null_space(B)
    Fz = model.C @ (model.A @ Z)
    R = np.linalg.qr(Fz, mode="reduced")[1]
    condition = float(np.linalg.cond(R) ** 2)
    V = solve_triangular(R.T, Z.T, lower=True).T
    Sigma = V @ V.T
    history = []
    status = "reference_numerical_failure"
    linear = 0.0
    for it in range(maxiter + 1):
        F, J, _, raw = model.residual(x, lam)
        Jp = J[:nc].toarray()
        qx = model.qaction(x)
        jl = J.T @ lam
        st = inf(qx + jl) / max(1.0, inf(qx), inf(jl))
        if inf(F) <= ctol and st <= stol and linear <= 1e-10:
            status = "success"
            break
        if it == maxiter:
            break
        W = Jp @ Sigma
        A = W @ Jp.T
        A = (A + A.T) / 2
        rhs = Jp @ x - F[:nc]
        lp = -np.linalg.solve(A, rhs)
        xn = -W.T @ lp
        lv = lstsq(B.T, -model.qaction(xn) - Jp.T @ lp)[0]
        ln = np.r_[lp, lv]
        linear = inf(A @ lp + rhs) / max(1.0, inf(rhs))
        history.append(
            dict(
                iteration=it, scaled_constraint=inf(F), stationarity=st, linear_residual=linear
            )
        )
        x = xn
        lam = ln
    F, J, _, raw = model.residual(x, lam)
    qx = model.qaction(x)
    jl = J.T @ lam
    metrics = dict(
        status=status,
        iterations=it,
        scaled_constraint=inf(F),
        raw_constraint=inf(raw),
        stationarity=inf(qx + jl) / max(1.0, inf(qx), inf(jl)),
        linear_residual=linear,
        dofs=n,
        constraints=model.m,
        condition_reduced_precision=condition,
        solve_seconds=perf_counter() - start,
        objective=0.5 * float(np.linalg.norm(model.factor_apply(x)) ** 2) / model.qscale,
    )
    return Solution(x, lam, status, metrics, history)


def physical_float(model, f, a_fn, gamma, maxiter=50, ctol=1e-10, stol=1e-9):
    start = perf_counter()
    model.prepare(None, a_fn, gamma, f)
    n = model.n
    m = model.m
    B = (model.C @ model.A + model.Cl @ model.A + model.C @ model.Al).toarray()
    R = np.linalg.qr(B, mode="reduced")[1]
    V = solve_triangular(R, np.eye(n), lower=False)
    Sigma = V @ V.T
    x = np.zeros(n)
    lam = np.zeros(m)
    hist = []
    status = "reference_numerical_failure"
    linear = 0.0
    for it in range(maxiter + 1):
        F, J, _, raw = model.residual(x, lam)
        qx = model.qaction(x)
        jl = J.T @ lam
        st = np.max(abs(qx + jl)) / max(1.0, np.max(abs(qx)), np.max(abs(jl)))
        if max(abs(F)) <= ctol and st <= stol and max(abs(raw)) <= 1e-9:
            status = "success"
            break
        if it == maxiter:
            break
        J = J.toarray()
        G = J @ Sigma @ J.T
        rhs = J @ x - F
        ln = -np.linalg.solve(G, rhs)
        xn = -Sigma @ J.T @ ln
        linear = float(np.max(abs(G @ ln + rhs)) / max(1.0, np.max(abs(rhs))))
        step = 1.0
        for _ in range(16):
            xx = x + step * (xn - x)
            ff = model.residual(xx)[0]
            if np.linalg.norm(ff) < np.linalg.norm(F) or np.max(abs(ff)) < ctol:
                break
            step *= 0.5
        hist.append(
            dict(
                iteration=it,
                stationarity=float(st),
                scaled_constraint=float(max(abs(F))),
                raw_constraint=float(max(abs(raw))),
                step=step,
            )
        )
        x = xx
        lam = lam + step * (ln - lam)
    return make_solution(
        model,
        DD(x),
        DD(lam),
        status,
        hist,
        dict(
            backend="dense_float64_covariance",
            precision=53,
            iterations=it,
            condition_precision=float(np.linalg.cond(R) ** 2),
            linear_residual=linear,
            solve_seconds=perf_counter() - start,
        ),
    )


def make_solution(model, x, lam, status, history, extra):
    eta = model.Aop.apply(x)
    r = model.Cop.apply(eta)
    mu = model.CTop.apply(r)
    z = cat([x, lam, mu, eta, r])
    _, J, Jl, H, Hl, metrics = model.full_residual(z)
    K, Kl = model.augmented(J, Jl, H, Hl)
    fac = sla.splu(K)
    metrics.update(
        extra,
        status=status,
        dofs=model.n,
        state_dofs=model.n,
        constraints=model.m,
        auxiliary_variables=0,
        system_dimension=model.n + model.m,
        factorization_count=None,
        line_search_trial_count=None,
        continuity_residual=0.0,
    )
    context = {k: getattr(model, k) for k in ["av", "ev", "ga", "t", "te", "sources"]}
    tag = (
        id(model),
        None,
        "dense",
        model.space.alpha,
        model.closure_order,
        model.space.ns,
        model.space.kappa,
        assets()[1]["table_id"],
        z.h.tobytes(),
        z.l.tobytes(),
    )
    sol = FullSolution(
        x.h,
        lam.h,
        status,
        metrics,
        history,
        K,
        fac,
        context,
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


def mp_covariance(model, f, a_fn, gamma, dps=100, maxiter=50):
    start = perf_counter()
    model.prepare(None, a_fn, gamma, f)
    n = model.n
    m = model.m
    alpha = model.space.alpha
    with mp.workdps(dps):
        Q = mp.matrix(n)
        for e, arr in enumerate(model.space.ids):
            h = mp.mpf(float(model.space.h[e]))
            E, _ = covariance_reference(
                alpha, 1.0, float(model.space.kappa * model.space.h[e]), dps=dps
            )
            E = mp.mpf(float(model.qscale)) * h ** (1 - 2 * alpha) * E
            for j in range(model.space.ns):
                ids = np.r_[arr[j], arr[j + 1]]
                for i, ii in enumerate(ids):
                    for k, jj in enumerate(ids):
                        Q[int(ii), int(jj)] += E[i, k]
        Sigma = Q**-1
        x = mp.matrix(n, 1)
        lam = mp.matrix(m, 1)
        hist = []
        status = "reference_numerical_failure"
        linear = 0.0

        def dd(v):
            hi = np.array([float(t) for t in v])
            lo = np.array([float(t - mp.mpf(float(h))) for t, h in zip(v, hi)])
            return DD(hi, lo)

        def evaluate(x, lam):
            F, J, Jl, H, Hl, raw = model.physical(dd(x), dd(lam))
            jm = mp.matrix(J.toarray().tolist()) + mp.matrix(Jl.toarray().tolist())
            fm = mp.matrix(F.h.tolist()) + mp.matrix(F.l.tolist())
            q = Q * x
            jt = jm.T * lam
            st = float(
                max(abs(t) for t in q + jt)
                / max(mp.mpf(1), max(abs(t) for t in q), max(abs(t) for t in jt))
            )
            return F, jm, fm, raw, st

        for it in range(maxiter + 1):
            F, J, fm, raw, st = evaluate(x, lam)
            if st <= 1e-13 and F.norminf() <= 1e-14 and raw.norminf() <= 1e-11:
                status = "success"
                break
            if it == maxiter:
                break
            G = J * Sigma * J.T
            rhs = J * x - fm
            ln = -mp.lu_solve(G, rhs)
            xn = -Sigma * J.T * ln
            linear = float(mp.norm(G * ln + rhs) / max(mp.mpf(1), mp.norm(rhs)))
            step = mp.mpf(1)
            for _ in range(16):
                xx = x + step * (xn - x)
                ll = lam + step * (ln - lam)
                Fn, _, _, rn, sn = evaluate(xx, ll)
                if Fn.norminf() < F.norminf() or Fn.norminf() < 1e-14:
                    break
                step /= 2
            hist.append(
                dict(
                    iteration=it,
                    stationarity=st,
                    raw_constraint=raw.norminf(),
                    scaled_constraint=F.norminf(),
                    step=float(step),
                    linear_residual=linear,
                )
            )
            x = xx
            lam = ll
        return make_solution(
            model,
            dd(x),
            dd(lam),
            status,
            hist,
            dict(
                backend="independent_mp_covariance",
                precision=dps,
                iterations=it,
                linear_residual=linear,
                solve_seconds=perf_counter() - start,
            ),
        )


def solve_dense(model, f, a_fn, gamma, allow_spectral_mp=False):
    if model.spectral:
        old = spectral_dense(model, f, a_fn, gamma)
        attempt = make_solution(
            model,
            DD(old.x),
            DD(old.lam),
            old.status,
            old.history,
            dict(old.metrics, backend="dense_float64_spectral_covariance", precision=53),
        )
        if allow_spectral_mp and attempt.status != "success":
            return mp_covariance(model, f, a_fn, gamma), [attempt]
        return attempt, []
    attempt = physical_float(model, f, a_fn, gamma)
    if attempt.status == "success":
        return attempt, []
    final = mp_covariance(model, f, a_fn, gamma)
    return final, [attempt]
