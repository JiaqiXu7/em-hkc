"""Check the local energy, graph assembly and derivatives against independent formulas."""

import json
from math import comb, factorial
from pathlib import Path
from time import perf_counter

import mpmath as mp
import numpy as np

from .basis import _deriv, basis_mp
from .cases import InverseTruth, Manufactured, graph_from
from .dd import DD, Operator
from .dense import solve_dense
from .forward import EMModel
from .graph import Graph, JetSpace, quadrature
from .inverse import ReducedInverse, woodbury_uq
from .kernel import covariance_reference, flux_J, local, local_action
from .methods import make_model
from .observation import sensor_points
from .prior import Prior, independent_value_variances


def local_check(alpha, z, recovery=False, refine=False):
    dps = max(160, int(60 + 4 * alpha * max(0.0, -np.log10(z))))
    o = local(alpha, float(z))
    with mp.workdps(dps):
        Eref, Qt = covariance_reference(alpha, 1.0, z, dps=dps)
        E = mp.matrix(o["E"].tolist()) + mp.matrix(o["E_lo"].tolist())
        norm = float(mp.norm(E - Eref) / mp.norm(Eref))
        identity = float(
            mp.norm(E - Qt - flux_J(alpha, mp.mpf(float(z)), True)) / mp.norm(Eref)
        )
        S = mp.eye(2 * alpha)
        for r in range(alpha):
            for j in range(r, alpha):
                S[alpha + r, j] = mp.mpf(1) / factorial(j - r)
        zz = mp.mpf(float(z))
        dd = [zz ** (alpha - j) for j in range(alpha)] + [mp.mpf(1)] * alpha
        ES = S.T * Eref * S
        G = mp.matrix(
            [[ES[i, j] / dd[i] / dd[j] for j in range(2 * alpha)] for i in range(2 * alpha)]
        )
        Cref = mp.cholesky(G).T * mp.diag(dd)
        modes = []
        for mode in range(alpha + 1):
            b = np.zeros(2 * alpha)
            if mode < alpha:
                b[mode] = 1.0
                for j in range(mode + 1):
                    b[alpha + j] = 1 / factorial(mode - j)
                label = f"polynomial_{mode}"
            else:
                b = np.array([(-1) ** j * (j + 1) / 7 for j in range(2 * alpha)])
                label = "mixed"
            r = local_action(alpha, z, b)
            actual = mp.matrix(r.h.tolist()) + mp.matrix(r.l.tolist())
            bm = mp.matrix(b.tolist())
            target = (bm.T * Eref * bm)[0]
            rref = Cref * (S**-1) * bm
            modes.append(
                dict(
                    mode=label,
                    energy=float((actual.T * actual)[0]),
                    reference_energy=float(target),
                    energy_error=float(abs((actual.T * actual)[0] - target) / target),
                    action_error=float(mp.norm(actual - rref) / mp.norm(rref)),
                )
            )
        stability = 0.0
        if refine:
            newer, _ = covariance_reference(alpha, 1.0, z, dps=dps + 40)
            stability = float(mp.norm(newer - Eref) / mp.norm(newer))
    result = dict(
        alpha=alpha,
        z=z,
        block_error=norm,
        identity_residual=identity,
        low_mode_energy_error=max(q["energy_error"] for q in modes),
        factor_action_error=max(q["action_error"] for q in modes),
        modes=modes,
        reference_dps=dps,
        reference_refinement_difference=stability,
        asset_dps=int(o["dps"]),
        degree=int(o["degree"]),
        tail_bound=float(o["tail_bound"]),
    )
    if recovery:
        from .kernel import reconstruction

        with mp.workdps(dps):
            C, _ = basis_mp(alpha, mp.mpf(float(z)), dps)
            errs = []
            for r in range(alpha):
                x = np.array([0.0, 0.17, 0.53, 0.81, 1.0])
                H, L = reconstruction(alpha, 1.0, z, x, r)
                ref = np.vstack(
                    [np.array(_deriv(C, r, mp.mpf(float(t))).tolist(), float) for t in x]
                )
                errs.append(float(np.linalg.norm(H + L - ref) / max(1.0, np.linalg.norm(ref))))
        result["recovery_relative_errors"] = errs
        gx, gw = np.polynomial.legendre.leggauss(48)
        gx = (gx + 1) / 2
        gw = gw / 2
        quad = np.zeros((2 * alpha, 2 * alpha))
        for derivative in range(alpha + 1):
            H, L = reconstruction(alpha, 1.0, z, gx, derivative)
            B = H + L
            quad += (
                comb(alpha, derivative)
                * z ** (2 * (alpha - derivative))
                * (B.T @ (gw[:, None] * B))
            )
        result["quadrature_energy_error"] = float(
            np.linalg.norm(quad - (o["E"] + o["E_lo"])) / np.linalg.norm(o["E"])
        )
    return result


def make_case(cfg, label):
    c = cfg["exp3"]
    sub = c["case_" + label]
    g = graph_from(c)
    return Manufactured(
        g,
        flux=sub.get("cycle_flux"),
        offsets=sub.get("conductivity_edge_offsets"),
        amplitude=sub.get("conductivity_sine_amplitude", 0.35),
        gamma=sub["robin_gamma"],
        c=c["reaction_c"],
        beta=c["reaction_beta"],
    )


def forward_metric(model, sol, case, n, order=8):
    pts, w = quadrature(case.graph, 2 * n, order)
    truth = np.array([case.u(e, s) for e, s in pts])
    true_q = np.array([-case.a(e, s) * case.u(e, s, 1) for e, s in pts])
    if isinstance(model, EMModel):
        pred = model.evaluate(sol, pts)
        der = model.evaluate(sol, pts, 1)
    else:
        pred = model.evaluate_matrix(pts) @ sol.x
        der = model.evaluate_matrix(pts, 1) @ sol.x
    q = -np.array([case.a(e, s) for e, s in pts]) * der

    def error(a, b):
        return float(np.sqrt(np.dot(w, (a - b) ** 2) / np.dot(w, b * b)))

    return dict(
        continuous_relative_L2=error(pred, truth),
        sampled_max_abs_error=float(np.max(abs(pred - truth))),
        flux_continuous_relative_L2=error(q, true_q),
        quadrature_order=order,
        quadrature_subdivisions=2 * n,
    )


def validate(cfg, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    start = perf_counter()
    result = {}
    acc = cfg["acceptance"]
    samples = [
        local_check(a, z, recovery=True, refine=(a == 5))
        for a in [3, 4, 5]
        for z in [1e-6, 0.1875, 1.0, 10.0]
    ]
    result["local_energy"] = dict(
        passed=all(
            q["block_error"] <= acc["local_block_relative"]
            and q["low_mode_energy_error"] <= acc["local_resolvable_energy_relative"]
            and max(q["recovery_relative_errors"]) < 5e-12
            and q["quadrature_energy_error"] < 5e-12
            and q["reference_refinement_difference"] < 1e-20
            for q in samples
        ),
        cases=samples,
    )
    loops = Graph(1, [(0, 0, 1.0)])
    lm = EMModel(loops, 2, alpha=5)
    lm.prepare(None, lambda e, s, r: float(r == 0), np.zeros(1), lambda e, s, r: 0.0)
    x = np.zeros(lm.n)
    for end in [0, 1]:
        i = lm.eids[end, 1]
        x[i] = 1 / lm.space.scale[i]
    raw = lm.physical(DD(x))[5]
    loop_flux = raw[lm.nc + lm.ne :].norminf()
    forwards = []
    quad = []
    for label in ["a", "b"]:
        case = make_case(cfg, label)
        for alpha in [4, 5]:
            for n in [8, 16, 32, 64]:
                m = EMModel(case.graph, n, alpha=alpha, kappa=cfg["exp3"]["state_kappa"])
                s = m.solve(case.f, a_fn=case.a, gamma=case.gamma)
                row = dict(
                    case=label,
                    alpha=alpha,
                    n=n,
                    **s.metrics,
                    **forward_metric(m, s, case, n),
                    **m.independent_check(s),
                )
                forwards.append(row)
                if alpha == 5 and n == 64:
                    alternate = forward_metric(m, s, case, n, 16)
                    quad.append(
                        dict(
                            case=label,
                            relative_L2_difference=abs(
                                row["continuous_relative_L2"]
                                - alternate["continuous_relative_L2"]
                            )
                            / alternate["continuous_relative_L2"],
                            flux_difference=abs(
                                row["flux_continuous_relative_L2"]
                                - alternate["flux_continuous_relative_L2"]
                            )
                            / alternate["flux_continuous_relative_L2"],
                            q8=row["continuous_relative_L2"],
                            q16=alternate["continuous_relative_L2"],
                        )
                    )
    result["forward"] = dict(
        passed=loop_flux < 1e-12
        and all(
            q["status"] == "success"
            and q["raw_constraint"] <= 1e-9
            and q["independent_stationarity"] <= 1e-9
            and q["energy_relative_difference"] < 5e-12
            for q in forwards
        )
        and all(
            q["relative_L2_difference"] <= acc["quadrature_consistency_relative"] for q in quad
        ),
        loop_flux=loop_flux,
        forward_cases=forwards,
        quadrature_checks=quad,
    )
    # Verify the same-model order-five dense/sparse pair.
    c = cfg["exp2"]
    g = graph_from(c)
    case = Manufactured(g, c["cycle_flux"])
    m = EMModel(g, 4, alpha=5, kappa=c["state_kappa"])
    s = m.solve(case.f, a_fn=case.a, gamma=case.gamma)
    d, attempts = solve_dense(m, case.f, case.a, case.gamma)
    jet = np.linalg.norm(m.space.scale * ((s.x + s.x_lo) - (d.x + d.x_lo))) / np.linalg.norm(
        m.space.scale * (d.x + d.x_lo)
    )
    de = m.independent_check(d)
    c = cfg["exp4"]
    truth = InverseTruth(c)
    g = truth.graph
    coef = JetSpace(g, 8, 4, c["coefficient_kappa"])
    prior = Prior(
        coef,
        anchors=json.loads(
            (Path(__file__).resolve().parents[1] / "data/frozen_prior.json").read_text()
        )["anchors"],
    )
    ref = independent_value_variances(coef)
    rng = np.random.default_rng(1208)
    w = rng.normal(size=prior.n)
    p = prior.physical(w)
    variance_error = float(
        np.linalg.norm(ref - prior.base_marginal_variances) / np.linalg.norm(ref)
    )
    energy_error = float(abs(prior.factor_energy(p) - w @ w) / (w @ w))
    white_error = float(np.linalg.norm(prior.whiten(p) - w) / np.linalg.norm(w))
    result["prior_and_dense"] = dict(
        passed=s.status == d.status == "success"
        and jet < acc["dense_jet_relative"]
        and de["independent_stationarity"] < 1e-9
        and variance_error < acc["prior_reference_relative"]
        and energy_error < 1e-8
        and white_error < 1e-8,
        dense_alpha5=dict(
            sparse=s.metrics, dense=d.metrics, jet_difference=float(jet), independent=de
        ),
        prior=prior.info(),
        prior_variance_reference_error=variance_error,
        prior_factor_energy_error=energy_error,
        whitening_error=white_error,
        min_prior_factor_diagonal=float(np.min(np.diag(prior.R))),
    )
    # Independent derivative directions for all new terms and the reduced objective.
    rows = []
    w = 0.03 * rng.normal(size=prior.n)
    p = prior.physical(w)
    direction = prior.physical(rng.normal(size=prior.n))
    direction /= np.linalg.norm(direction)
    pts = sensor_points(g, c["scenes"]["A"]["sensors"])
    loads = [truth.load(k) for k in range(2)]
    for name in ["EM_alpha5_closed", "EM_alpha4_closed", "P1_FEM"]:
        m = make_model(
            name,
            g,
            8,
            c=c["reaction_c"],
            beta=c["reaction_beta"],
            kappa=c["state_kappa"],
            coefficient=coef,
            unknown_vertices=c["unknown_robin_vertices"],
        )
        H = m.space.evaluate_matrix(pts) if isinstance(m, EMModel) else m.evaluate_matrix(pts)
        sol = m.solve(loads[0], p=p, ctol=1e-12, stol=2e-10)
        S = m.sensitivity(sol, H)
        for eps in [1e-3, 3e-4, 1e-4]:
            a = m.solve(loads[0], p=p + eps * direction, initial=sol, ctol=1e-12, stol=2e-10)
            b = m.solve(loads[0], p=p - eps * direction, initial=sol, ctol=1e-12, stol=2e-10)
            fd = H @ (a.x - b.x) / (2 * eps)
            rows.append(
                dict(
                    method=name,
                    test="observation_sensitivity",
                    step=eps,
                    error=float(
                        np.linalg.norm(fd - S @ direction) / np.linalg.norm(S @ direction)
                    ),
                )
            )
        if name == "EM_alpha5_closed":
            m.activate(sol)
            xx = DD(sol.x, sol.x_lo)
            lam = DD(sol.lam, sol.lam_lo)
            v = rng.normal(size=m.n)
            v /= np.linalg.norm(v)
            F, J, Jl, Hs, Hl, _ = m.physical(xx, lam)
            P, W = m.parameter_jacobians(xx, lam)
            for eps in [1e-3, 3e-4, 1e-4]:
                a = m.physical(xx + eps * v, lam)
                b = m.physical(xx - eps * v, lam)
                fd = (a[0] - b[0]) / (2 * eps)
                ex = Operator(J, Jl).apply(v)
                rows.append(
                    dict(
                        method=name,
                        test="state_J",
                        step=eps,
                        error=float(
                            np.linalg.norm(fd.value() - ex.value()) / np.linalg.norm(ex.value())
                        ),
                    )
                )
                fd = (
                    Operator(a[1].T, a[2].T).apply(lam) - Operator(b[1].T, b[2].T).apply(lam)
                ) / (2 * eps)
                ex = Operator(Hs, Hl).apply(v)
                rows.append(
                    dict(
                        method=name,
                        test="constraint_Hessian",
                        step=eps,
                        error=float(
                            np.linalg.norm(fd.value() - ex.value())
                            / max(np.linalg.norm(ex.value()), 1e-30)
                        ),
                    )
                )
                m.prepare(p + eps * direction, None, None, loads[0])
                a = m.physical(xx, lam)
                m.prepare(p - eps * direction, None, None, loads[0])
                b = m.physical(xx, lam)
                fd = (a[0] - b[0]) / (2 * eps)
                rows.append(
                    dict(
                        method=name,
                        test="F_p",
                        step=eps,
                        error=float(
                            np.linalg.norm(fd.value() - P @ direction)
                            / np.linalg.norm(P @ direction)
                        ),
                    )
                )
                fd = (
                    Operator(a[1].T, a[2].T).apply(lam) - Operator(b[1].T, b[2].T).apply(lam)
                ) / (2 * eps)
                rows.append(
                    dict(
                        method=name,
                        test="mixed_W",
                        step=eps,
                        error=float(
                            np.linalg.norm(fd.value() - W @ direction)
                            / np.linalg.norm(W @ direction)
                        ),
                    )
                )
                m.activate(sol)
    ms = [
        make_model(
            "EM_alpha5_closed",
            g,
            8,
            c=c["reaction_c"],
            beta=c["reaction_beta"],
            kappa=c["state_kappa"],
            coefficient=coef,
            unknown_vertices=c["unknown_robin_vertices"],
        )
        for _ in range(2)
    ]
    obs = [m.space.evaluate_matrix(pts) for m in ms]
    clean = np.concatenate([H @ m.solve(f, p=p).x for m, H, f in zip(ms, obs, loads)])
    sigma = 0.02
    y = clean + sigma * rng.normal(size=104)
    inv = ReducedInverse(ms, loads, obs, prior, sigma, y, cfg["numerics"])
    v = rng.normal(size=prior.n)
    v /= np.linalg.norm(v)
    base = inv.evaluate(w)
    directional = float(base[1] @ v)
    for eps in [1e-3, 3e-4, 1e-4]:
        plus = inv.evaluate(w + eps * v, False)[0]
        minus = inv.evaluate(w - eps * v, False)[0]
        rows.append(
            dict(
                method="EM_alpha5_closed",
                test="reduced_gradient",
                step=eps,
                error=float(
                    abs((plus - minus) / (2 * eps) - directional) / max(1.0, abs(directional))
                ),
            )
        )
    analytic = []
    for label in ["a", "b"]:
        case = make_case(cfg, label)
        for eps in [1e-3, 3e-4, 1e-4]:
            true = []
            fd = []
            for e, (_, _, L) in enumerate(case.graph.edges):
                for t in [0.17 * L, 0.63 * L]:
                    true.append(case.f(e, t, 2))
                    fd.append(
                        (case.f(e, t + eps * L, 1) - case.f(e, t - eps * L, 1)) / (2 * eps * L)
                    )
            analytic.append(
                dict(
                    test="f_double_prime_" + label,
                    step=eps,
                    error=float(np.linalg.norm(np.array(fd) - true) / np.linalg.norm(true)),
                )
            )
    for eps in [1e-3, 3e-4, 1e-4]:
        true = []
        fd = []
        for e, (_, _, L) in enumerate(g.edges):
            for t in [0.17 * L, 0.63 * L]:
                true.append(truth.a(e, t, 3))
                fd.append(
                    (truth.a(e, t + eps * L, 2) - truth.a(e, t - eps * L, 2)) / (2 * eps * L)
                )
        analytic.append(
            dict(
                test="a_triple_prime",
                step=eps,
                error=float(np.linalg.norm(np.array(fd) - true) / np.linalg.norm(true)),
            )
        )
    result["derivatives"] = dict(
        passed=all(q["error"] < acc["directional_relative"] for q in rows)
        and all(q["error"] < 2e-6 for q in analytic if q["step"] == 1e-4),
        directions=rows,
        analytic_derivatives=analytic,
    )
    small = JetSpace(Graph(2, [(0, 1, 1.0)]), 2, 4, c["coefficient_kappa"])
    pp = Prior(small, 2)
    S = rng.normal(size=(6, pp.n))
    u = woodbury_uq(pp, S, 0.2, np.zeros(pp.n))
    cov = np.linalg.inv(pp.R.T @ pp.R + S.T @ S / 0.2**2)
    ids = small.value_ids + list(range(small.n, pp.n))
    vref = np.diag(cov)[ids]
    actual = np.r_[u["theta_var"], u["eta_var"]]
    err = float(np.linalg.norm(actual - vref) / np.linalg.norm(vref))
    result["covariance"] = dict(
        passed=err < 1e-8 and np.min(actual) > 0,
        woodbury_dense_error=err,
        minimum_variance=float(np.min(actual)),
        unique_nodes=len(coef.value_ids),
        parameter_dofs=prior.n,
    )
    result["passed"] = all(group["passed"] for group in result.values())
    result["elapsed_seconds"] = perf_counter() - start
    return result
