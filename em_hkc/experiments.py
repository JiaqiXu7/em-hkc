"""Joint inversion and the four experiments in Section 6."""

import json
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from .benchmarks import contract, exp1, exp2, exp3, graph_id
from .forward import EMModel
from .inverse import ReducedInverse, woodbury_uq
from .observation import (
    FieldEvaluator,
    case_key,
    input_root,
    scene_setup,
    verify_inputs,
)
from .storage import Run, dump, state_arrays


def inverse_methods(cfg, scene, noise):
    """Include the order-four control for the low-noise mixed layout."""
    settings = cfg["exp4"]
    methods = list(settings["methods"])
    control = settings["control"]
    if scene == "A" and noise in control["noise_levels"]:
        methods.append(control["method"])
    return methods


def expected_cases(cfg):
    from .benchmarks import expected_cases as forward_cases

    keys = forward_cases(cfg)
    for scene, spec in cfg["exp4"]["scenes"].items():
        for noise in spec["noise_levels"]:
            for seed in spec["seeds"]:
                for sign in spec["signs"]:
                    methods = inverse_methods(cfg, scene, noise)
                    keys.extend(case_key(scene, m, noise, seed, sign) for m in methods)
    assert len(keys) == len(set(keys))
    return keys


def exp4(run, datasets):
    """Fit each noise realization to both loads using a common coefficient prior."""
    folder = input_root(run.cfg)
    common = np.load(folder / "common_evaluation.npz")
    truth_q = np.load(folder / "flux_reference.npz")["flux_truth"]
    points = list(zip(common["edge"].astype(int), common["s"]))
    weights = common["weights"]

    def relative(a, b, w):
        return float(np.sqrt(np.dot(w, (a - b) ** 2) / np.dot(w, b * b)))

    for scene in ["A", "B"]:
        started = perf_counter()
        g, coef, prior, sensors, loads, models, obs = scene_setup(run.cfg, scene)
        fields = {
            name: FieldEvaluator(ms, obs[name], coef, points) for name, ms in models.items()
        }
        setup_seconds = perf_counter() - started
        setup_name = f"model_setup_{scene}" + ("_resume" if run.resume else "") + ".json"
        dump(
            run.path / setup_name,
            dict(
                seconds=setup_seconds,
                prior_id=prior.prior_id,
                prior_base_id=prior.prior_base_id,
                state_ns=run.cfg["exp4"]["scenes"][scene]["state_subdivisions"],
                coefficient_ns=8,
                sensors_per_load=len(sensors),
            ),
        )
        spec = run.cfg["exp4"]["scenes"][scene]
        for dataset in [
            d
            for d in datasets
            if d["scene"] == scene
            and d["noise"] in spec["noise_levels"]
            and d["seed"] in spec["seeds"]
        ]:
            observed = dataset
            y = observed["y"]
            sigma = float(observed["sigma"])
            methods = inverse_methods(run.cfg, scene, dataset["noise"])
            for name in methods:
                key = case_key(scene, name, dataset["noise"], dataset["seed"], dataset["sign"])

                def work(name=name, key=key):
                    start = perf_counter()
                    ans = ReducedInverse(
                        models[name], loads, obs[name], prior, sigma, y, run.cfg["numerics"]
                    ).fit()
                    p = ans["p"]
                    values = fields[name].fields(p, ans["states"])
                    checks = [
                        m.independent_check(s)
                        if isinstance(m, EMModel)
                        else dict(independent_stationarity=s.metrics["stationarity"])
                        for m, s in zip(models[name], ans["states"])
                    ]
                    arrays = dict(
                        p_scaled=p,
                        p=p * np.r_[coef.scale, np.ones(4)],
                        w=ans["w"],
                        S=ans["S"],
                        gradient_white=ans["J"].T @ (ans["pred"] - y) / sigma**2 + ans["w"],
                        parameter_scale=np.r_[coef.scale, np.ones(4)],
                        **values,
                    )
                    arrays.update(state_arrays(ans["states"]))
                    status = ans["status"]
                    if max(x["independent_stationarity"] for x in checks) > 2e-10:
                        status = "state_stationarity_failure"
                    row = dict(
                        status=status,
                        scene=scene,
                        noise=dataset["noise"],
                        seed=dataset["seed"],
                        sign=dataset["sign"],
                        pair_id=dataset.get("pair_id"),
                        noise_index=dataset["noise_index"],
                        estimator_id="fixed_R0",
                        MAP_status=ans["status"],
                        inverse_scaled_gradient_norm=ans["gradient_scaled"],
                        objective=ans["objective"],
                        coefficient_continuous_relative_L2=relative(
                            values["coefficient_eval"], common["coefficient_truth"], weights
                        ),
                        vertex_parameter_relative_error=float(
                            np.linalg.norm(values["gamma_at_log_map"] - common["gamma_truth"])
                            / np.linalg.norm(common["gamma_truth"])
                        ),
                        combined_two_load_state_relative_L2=relative(
                            values["state_eval"], common["state_truth"], np.tile(weights, 2)
                        ),
                        combined_two_load_flux_relative_L2=relative(
                            values["flux_eval"], truth_q, np.tile(weights, 2)
                        ),
                        state_dofs=models[name][0].n,
                        coefficient_dofs=coef.n,
                        parameter_dofs=prior.n,
                        state_subdivisions=spec["state_subdivisions"],
                        coefficient_subdivisions=8,
                        observations_per_load=len(sensors),
                        MAP_iterations=ans["iterations"],
                        raw_constraint=max(s.metrics["raw_constraint"] for s in ans["states"]),
                        independent_stationarity=max(
                            x["independent_stationarity"] for x in checks
                        ),
                        uq_status="not_requested",
                    )
                    for field in [
                        "MAP_seconds",
                        "final_recompute_seconds",
                        "final_sensitivity_seconds",
                        "all_sensitivity_seconds",
                        "forward_solve_count",
                        "factorization_count",
                        "line_search_trial_count",
                        "inner_line_search_trial_count",
                        "rejected_trials",
                    ]:
                        row[field] = ans[field]
                    if name == "EM_alpha5_closed":
                        uq = woodbury_uq(prior, ans["S"], sigma, p)
                        arrays.update(uq)
                        mean = p[coef.value_ids + list(range(coef.n, prior.n))]
                        var = np.r_[uq["theta_var"], uq["eta_var"]]
                        lo = mean - 1.959963984540054 * np.sqrt(var)
                        hi = mean + 1.959963984540054 * np.sqrt(var)
                        arrays.update(
                            query_mean=mean,
                            query_total_variance=var,
                            query_lower=lo,
                            query_upper=hi,
                        )
                        row.update(
                            uq_status="fixed_prior_finite_jet_GN_Laplace",
                            UQ_seconds=uq["UQ_seconds"],
                            a_containment=float(
                                np.mean(
                                    (common["theta_node_truth"] >= lo[:108])
                                    & (common["theta_node_truth"] <= hi[:108])
                                )
                            ),
                            gamma_containment=float(
                                np.mean(
                                    (np.log(common["gamma_truth"]) >= lo[108:])
                                    & (np.log(common["gamma_truth"]) <= hi[108:])
                                )
                            ),
                            a_mean_interval_width=float(np.mean(uq["a_upper"] - uq["a_lower"])),
                            gamma_mean_interval_width=float(
                                np.mean(uq["gamma_upper"] - uq["gamma_lower"])
                            ),
                        )
                    else:
                        row["UQ_seconds"] = 0.0
                    arrays.update(
                        y=y, sigma=np.array(sigma), data_id=np.array(dataset["data_id"])
                    )
                    np.savez_compressed(run.data / (key + ".npz"), **arrays)
                    dump(
                        run.data / (key + "_iterations.json"),
                        dict(outer=ans["history"], inner=[s.history for s in ans["states"]]),
                    )
                    dump(
                        run.data / (key + "_state_checks.json"),
                        dict(
                            state_metrics=[s.metrics for s in ans["states"]],
                            independent_checks=checks,
                        ),
                    )
                    row["total_seconds"] = perf_counter() - start
                    return row

                run.case(
                    key,
                    work,
                    dict(
                        experiment="exp4" + scene,
                        method=name,
                        alpha_u=5
                        if name == "EM_alpha5_closed"
                        else 4
                        if name == "EM_alpha4_closed"
                        else None,
                        alpha_theta=4,
                        graph_id=graph_id(run.cfg["exp4"]),
                        mesh=dict(
                            state_subdivisions=spec["state_subdivisions"],
                            coefficient_subdivisions=8,
                        ),
                        data_id=dataset["data_id"],
                        sensor_id=dataset["sensor_id"],
                        prior_id=prior.prior_id,
                        prior_base_id=prior.prior_base_id,
                        calibration_id=None,
                        estimator_id="fixed_R0",
                        numerical_backend="full_factor_DD"
                        if name.startswith("EM")
                        else "P1_nonlinear_weak",
                        precision=dict(residual_bits=106 if name.startswith("EM") else 53),
                    ),
                )


def execute(cfg, args):
    """Validate the operators, then run the four groups in paper order."""
    from .summaries import summarize
    from .validation import validate_experiments

    contract(cfg)
    keys = expected_cases(cfg)
    if len(keys) != 350:
        raise ValueError(f"Expected 350 experiments, found {len(keys)}")
    with threadpool_limits(1):
        observations = verify_inputs(cfg)
        run = Run(cfg, args)
        dump(run.path / "expected_cases.json", keys)
        validation_path = run.report / "validation.json"
        if args.resume and validation_path.exists():
            validation = json.loads(validation_path.read_text())
        else:
            validation = validate_experiments(cfg, run.report)
        run.freeze(validation)
        if not validation["passed"]:
            raise RuntimeError(f"Numerical checks failed. See {validation_path}")
        for group, run_group in [
            ("exp1", exp1),
            ("exp2", exp2),
            ("exp3", exp3),
            ("exp4", lambda r: exp4(r, observations)),
        ]:
            run.log(f"Starting {group}")
            run_group(run)
        complete = summarize(run)
        if not complete["numerical_acceptance"]:
            raise RuntimeError(
                f"Some cases did not converge. See {run.path / 'completion.json'}"
            )
        run.log(f"Completed {len(keys)} cases in {run.path}")


def convergence(cfg, args):
    """Run the two seven-edge problems in Sections 6.3 and 6.4."""
    import pandas as pd

    from .benchmarks import expected_cases as forward_cases

    contract(cfg)
    run = Run(cfg, args)
    keys = forward_cases(cfg, "exp3")
    with threadpool_limits(1):
        exp3(run)
    records = [json.loads((run.records / f"{key}.json").read_text()) for key in keys]
    data = pd.DataFrame(records)
    for name, rows in data.groupby("experiment"):
        rows.to_csv(run.path / f"{name}.csv", index=False)
    failed = data.loc[data.status != "success", "case_id"]
    if not failed.empty:
        raise RuntimeError(f"Check {failed.tolist()} in {run.records}")
    print(f"{len(records)} forward problems solved. Results in {run.path}")
