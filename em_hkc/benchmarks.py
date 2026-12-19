"""Local energy, dense equivalence, scaling and forward convergence experiments."""

import json
from time import perf_counter

import numpy as np

from .cases import Manufactured, graph_from
from .consistency import forward_metric, local_check, make_case
from .dense import solve_dense
from .forward import EMModel
from .kernel import covariance_reference
from .methods import make_model
from .storage import dump, sha_bytes


def graph_id(cfg):
    return sha_bytes(json.dumps(cfg["graph"], sort_keys=True).encode())


def data_identity(cfg):
    return sha_bytes(json.dumps(cfg, sort_keys=True).encode())


def z_values(cfg):
    return cfg["exp1"]["explicit_z_values"]


def expected_cases(cfg, experiment=None):
    keys = []
    if experiment in (None, "exp1"):
        keys += [
            f"exp1_a{a}_z{i:02d}"
            for a in cfg["exp1"]["orders"]
            for i, z in enumerate(z_values(cfg))
        ]
    if experiment in (None, "exp2"):
        keys += [
            f"exp2_scaling_a{cfg['exp2'].get('scaling_order', 4)}_n{n}"
            for n in cfg["exp2"]["sparse_scaling"]["subdivisions"]
        ]
        keys += [
            f"exp2_equivalence_a{a}_n{n}"
            for a in [3, 4, 5]
            for n in cfg["exp2"]["dense_equivalence"][f"alpha{a}_subdivisions"]
        ]
    if experiment in (None, "exp3"):
        keys += [
            f"exp3{label}_{q['name']}_n{n}"
            for label in ["a", "b"]
            for n in cfg["exp3"]["subdivisions"]
            for q in cfg["exp3"]["case_" + label]["methods"]
        ]
    if len(keys) != len(set(keys)):
        raise ValueError("Duplicate experiment identifiers")
    return keys


def contract(cfg):
    if cfg["exp4"]["coefficient_order"] != 4 or cfg["exp4"]["state_order"] != 5:
        raise ValueError("The state and coefficient orders must be 5 and 4")
    if len(cfg["exp1"]["explicit_z_values"]) != 38:
        raise ValueError("Expected 38 local length scales")
    allowed = {
        "EM_alpha5_closed",
        "EM_alpha4_closed",
        "EM_alpha4_open",
        "EM_alpha3_base",
        "P1_FEM",
    }
    for label in ["a", "b"]:
        if any(q["name"] not in allowed for q in cfg["exp3"]["case_" + label]["methods"]):
            raise ValueError("Unknown method")


def exp1(run):
    """Compare each dimensionless energy block to its covariance reference (Fig. 3a)."""
    for a in run.cfg["exp1"]["orders"]:
        for i, z in enumerate(z_values(run.cfg)):
            key = f"exp1_a{a}_z{i:02d}"

            def work(a=a, z=z, key=key):
                d = local_check(a, z, recovery=False)
                d["status"] = (
                    "success"
                    if d["block_error"] <= 5e-12 and d["low_mode_energy_error"] <= 1e-9
                    else "local_accuracy_failure"
                )
                t = perf_counter()
                try:
                    N, _ = covariance_reference(a, 1.0, z, naive=True)
                    R, _ = covariance_reference(a, 1.0, z, dps=d["reference_dps"])
                    import mpmath as mp

                    with mp.workdps(d["reference_dps"]):
                        err = float(mp.norm(mp.matrix(N.tolist()) - R) / mp.norm(R))
                    d.update(naive_error=err, naive_status="finite")
                except np.linalg.LinAlgError as e:
                    d.update(
                        naive_error=None,
                        naive_status="reference_numerical_failure",
                        naive_reason=str(e),
                    )
                d["reference_and_direct_seconds"] = perf_counter() - t
                d["norm_coordinate"] = "dimensionless reference jet"
                dump(run.data / (key + "_local.json"), d)
                return d

            run.case(
                key,
                work,
                dict(
                    experiment="exp1",
                    method="stable_native_vs_naive",
                    alpha_u=a,
                    mesh={"z": z},
                    data_id=data_identity(dict(alpha=a, z=z)),
                    numerical_backend="native_asset_double_double",
                    precision={"local_generation_decimal_digits": 120, "residual_bits": 106},
                ),
            )


def exp2(run):
    """Time the three-edge graph and solve the small dense systems (Fig. 3b, Table 2)."""
    cfg = run.cfg["exp2"]
    g = graph_from(cfg)
    case = Manufactured(g, cfg["cycle_flux"])
    gid = graph_id(cfg)
    did = data_identity(cfg)
    for n in cfg["sparse_scaling"]["subdivisions"]:
        order = cfg.get("scaling_order", 4)
        key = f"exp2_scaling_a{order}_n{n}"

        def work(n=n, key=key):
            rows = []
            for rep in range(cfg["timing"]["repeats"]):
                t = perf_counter()
                m = EMModel(
                    g,
                    n,
                    alpha=order,
                    kappa=cfg["state_kappa"],
                    spectral=order < 5,
                    closure=order == 5,
                )
                s = m.solve(case.f, a_fn=case.a, gamma=case.gamma)
                used_nested = False
                cold_status = s.status
                extra_factorizations = 0
                s.metrics.update(
                    nested_initialization_used=used_nested,
                    initial_cold_status=cold_status,
                    additional_initialization_factorizations=extra_factorizations,
                    fine_Newton_updates=s.metrics["iterations"],
                    initialization_policy="zero",
                )
                elapsed = perf_counter() - t
                rows.append(dict(repeat=rep, total_seconds=elapsed, **s.metrics))
                run.save_solution(key + f"_repeat{rep}", m, s)
            dump(run.data / (key + "_timings.json"), rows)
            check = m.independent_check(s)
            status = (
                "success"
                if all(q["status"] == "success" for q in rows)
                and check["independent_stationarity"] <= 1e-9
                else "solver_validation_failure"
            )
            return dict(
                s.metrics,
                **forward_metric(m, s, case, n),
                **check,
                status=status,
                total_seconds=float(np.median([q["total_seconds"] for q in rows])),
                n=n,
                scaling_member=f"alpha{order}",
                scaling_space="physical_decoupled" if order == 5 else "spectral_kirchhoff",
                closure_order=2 if order == 5 else 0,
                evaluation_floor=bool(
                    forward_metric(m, s, case, n)["continuous_relative_L2"] < 1e-13
                    and not s.metrics.get("nested_initialization_used")
                ),
                tolerance_plateau=bool(
                    s.metrics.get("nested_initialization_used") and s.metrics["iterations"] == 0
                ),
                all_repeats_success=all(q["status"] == "success" for q in rows),
            )

        run.case(
            key,
            work,
            dict(
                experiment="exp2",
                method=f"EM_alpha{order}_scaling",
                alpha_u=order,
                graph_id=gid,
                mesh={"subdivisions": n},
                data_id=did,
                numerical_backend="full_factor_DD_sparse_LU",
                precision={
                    "local_generation_decimal_digits": 120,
                    "iteration_residual_bits": 106,
                    "linear_bits": 53,
                },
            ),
        )
    for a in [3, 4, 5]:
        for n in cfg["dense_equivalence"][f"alpha{a}_subdivisions"]:
            key = f"exp2_equivalence_a{a}_n{n}"

            def work(a=a, n=n, key=key):
                m = EMModel(
                    g, n, alpha=a, kappa=cfg["state_kappa"], spectral=a < 5, closure=a == 5
                )
                s = m.solve(case.f, a_fn=case.a, gamma=case.gamma)
                d, attempts = solve_dense(
                    m,
                    case.f,
                    case.a,
                    case.gamma,
                    allow_spectral_mp=cfg["spectral_mp_confirmation"],
                )
                run.save_solution(key + "_sparse", m, s)
                run.save_solution(key + "_dense", m, d)
                si = m.independent_check(s)
                di = m.independent_check(d)
                jet = float(
                    np.linalg.norm(m.space.scale * ((s.x + s.x_lo) - (d.x + d.x_lo)))
                    / np.linalg.norm(m.space.scale * (d.x + d.x_lo))
                )
                energy = abs(si["independent_energy"] - di["independent_energy"]) / abs(
                    di["independent_energy"]
                )
                dense_ok = (
                    d.status == "success"
                    and di["independent_stationarity"] <= 1e-9
                    and d.metrics["raw_constraint"] <= 1e-9
                )
                status = (
                    "success"
                    if s.status == "success" and dense_ok and jet <= 1e-8 and energy <= 1e-8
                    else (
                        "reference_numerical_failure"
                        if s.status == "success"
                        else "primary_solver_failure"
                    )
                )
                detail = dict(
                    sparse=s.metrics,
                    dense=d.metrics,
                    sparse_independent=si,
                    dense_independent=di,
                )
                dump(run.data / (key + "_comparison.json"), detail)
                return dict(
                    status=status,
                    n=n,
                    relative_jet_difference=jet,
                    relative_energy_difference=energy,
                    sparse_status=s.status,
                    dense_status=d.status if dense_ok else "reference_numerical_failure",
                    sparse_stationarity=si["independent_stationarity"],
                    dense_stationarity=di["independent_stationarity"],
                    sparse_raw_constraint=s.metrics["raw_constraint"],
                    dense_raw_constraint=d.metrics["raw_constraint"],
                    state_dofs=m.n,
                    constraints=m.m,
                    system_dimension=s.metrics["system_dimension"],
                    dense_backend=d.metrics["backend"],
                    dense_precision=d.metrics["precision"],
                    iterations=s.metrics["iterations"],
                    space="physical_decoupled" if a == 5 else "spectral_kirchhoff",
                )

            run.case(
                key,
                work,
                dict(
                    experiment="exp2",
                    method="same_model_dense_sparse",
                    alpha_u=a,
                    graph_id=gid,
                    mesh={"subdivisions": n},
                    data_id=did,
                    numerical_backend="factor_and_covariance_reference",
                    precision={"native_digits": 120, "dense": None},
                ),
            )


def vertex_compatibility(cfg):
    case = make_case(cfg, "b")
    g = case.graph
    rows = []
    for v, inc in enumerate(g.inc):
        traces = {
            r: [float(case.u(e, end * g.edges[e][2], r)) for e, end, sign in inc]
            for r in range(5)
        }
        physical = (
            sum(
                float(case.a(e, end * g.edges[e][2]) * sign * case.u(e, end * g.edges[e][2], 1))
                for e, end, sign in inc
            )
            - case.gamma[v] * traces[0][0]
        )
        quantities = {
            "physical_weighted_Robin": physical,
            "unweighted_first_derivative_sum": sum(
                sign * q for (_, _, sign), q in zip(inc, traces[1])
            ),
            "second_trace_spread": max(traces[2]) - min(traces[2]),
            "third_directed_sum": sum(sign * q for (_, _, sign), q in zip(inc, traces[3])),
            "fourth_trace_spread": max(traces[4]) - min(traces[4]),
        }
        for condition, value in quantities.items():
            rows.append(
                dict(
                    vertex=v,
                    condition=condition,
                    residual=value,
                    compatible=abs(value) <= 1e-10,
                    role="physical"
                    if condition == "physical_weighted_Robin"
                    else "additional_unweighted_spectral_trace",
                )
            )
    return rows


def exp3(run):
    """Measure state and flux errors on the two manufactured problems (Fig. 4, Tables 3 and 4)."""
    import pandas as pd

    c = run.cfg["exp3"]
    gid = graph_id(c)
    pd.DataFrame(vertex_compatibility(run.cfg)).to_csv(
        run.report / "vertex_space_compatibility.csv", index=False
    )
    for label in ["a", "b"]:
        case = make_case(run.cfg, label)
        for n in c["subdivisions"]:
            for setting in c["case_" + label]["methods"]:
                name = setting["name"]
                key = f"exp3{label}_{name}_n{n}"
                alpha = None if name == "P1_FEM" else int(name[8])

                def work(n=n, name=name, key=key, case=case):
                    t = perf_counter()
                    m = make_model(
                        name,
                        case.graph,
                        n,
                        c=c["reaction_c"],
                        beta=c["reaction_beta"],
                        kappa=c["state_kappa"],
                    )
                    s = m.solve(case.f, a_fn=case.a, gamma=case.gamma)
                    elapsed = perf_counter() - t
                    run.save_solution(key, m, s)
                    metrics = forward_metric(m, s, case, n)
                    check = m.independent_check(s) if isinstance(m, EMModel) else {}
                    status = s.status
                    if check and check["independent_stationarity"] > 1e-9:
                        status = "independent_stationarity_failure"
                    return dict(
                        s.metrics,
                        **metrics,
                        **check,
                        status=status,
                        n=n,
                        state_dofs=m.n,
                        total_seconds=elapsed,
                    )

                run.case(
                    key,
                    work,
                    dict(
                        experiment="exp3" + label,
                        method=name,
                        alpha_u=alpha,
                        graph_id=gid,
                        mesh={"subdivisions": n},
                        data_id=data_identity(c["case_" + label]),
                        numerical_backend="full_factor_DD" if alpha else "P1_float64",
                        precision={
                            "residual_bits": 106 if alpha else 53,
                            "local_digits": 120 if alpha else None,
                        },
                    ),
                )
