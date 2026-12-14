"""Errors and paired intervals. Each antithetic pair in layout B contributes one observation."""

import json

import numpy as np
import pandas as pd
from scipy.stats import t as student_t

from .storage import dump


def forward_rates(run, df):
    convergence = []
    for (ex, method), g in df[df.experiment.isin(["exp3a", "exp3b"])].groupby(
        ["experiment", "method"]
    ):
        g = g.sort_values("n")
        previous = None
        for _, r in g.iterrows():
            err = r.get("continuous_relative_L2", np.nan)
            rate = np.log2(previous / err) if previous is not None and err > 0 else np.nan
            convergence.append(
                dict(
                    experiment=ex,
                    method=method,
                    n=r.n,
                    continuous_relative_L2=err,
                    sampled_max_abs_error=r.get("sampled_max_abs_error"),
                    flux_continuous_relative_L2=r.get("flux_continuous_relative_L2"),
                    rate=rate,
                    precision_platform=bool(err <= 1e-13 or (np.isfinite(rate) and rate < 1)),
                    status=r.status,
                    state_dofs=r.get("state_dofs"),
                    constraints=r.get("constraints"),
                    system_dimension=r.get("system_dimension"),
                    raw_constraint=r.get("raw_constraint"),
                    independent_stationarity=r.get("independent_stationarity"),
                )
            )
            previous = err
    conv = pd.DataFrame(convergence)
    conv.to_csv(run.path / "exp3_convergence.csv", index=False)


METRICS = {
    "Ea": "coefficient_continuous_relative_L2",
    "Egamma": "vertex_parameter_relative_error",
    "Eu": "combined_two_load_state_relative_L2",
    "Eq": "combined_two_load_flux_relative_L2",
}


def summarize(run):
    records = [json.loads(p.read_text()) for p in sorted(run.records.glob("*.json"))]
    df = pd.DataFrame(records)
    for key in [
        "case_id",
        "experiment",
        "method",
        "status",
        "n",
        "noise",
        "seed",
        "sign",
        "scene",
        "prior_id",
    ]:
        if key not in df:
            df[key] = pd.Series(dtype=object)
    expected = json.loads((run.path / "expected_cases.json").read_text())
    present = set(df.case_id)
    missing = sorted(set(expected) - present)
    extra = sorted(present - set(expected))
    df.to_csv(run.path / "all_cases.csv", index=False)
    groups = []
    for experiment in ["exp1", "exp2", "exp3a", "exp3b", "exp4A", "exp4B"]:
        g = df[df.experiment == experiment]
        g.to_csv(run.path / (experiment + ".csv"), index=False)
        groups.append(
            dict(
                experiment=experiment,
                expected=sum(k.startswith(experiment + "_") for k in expected),
                present=len(g),
                success=int(sum(g.status == "success")),
                failed=int(sum(g.status != "success")),
            )
        )
    fwd = df[df.experiment.isin(["exp1", "exp2", "exp3a", "exp3b"])]
    forward_rates(run, fwd)
    inv = df[df.experiment.isin(["exp4A", "exp4B"])]
    summary = []
    pairs = []
    outcomes = []
    uq = []
    for scene in ["A", "B"]:
        spec = run.cfg["exp4"]["scenes"][scene]
        for noise in spec["noise_levels"]:
            g = inv[(inv.scene == scene) & (inv.noise == noise)]
            seeds = spec["seeds"]
            count = 2 if scene == "B" else 1
            means = {}
            for method, method_group in g.groupby("method"):
                # In B, average the two errors before taking differences across seeds.
                for metric, field in METRICS.items():
                    values = []
                    complete = True
                    for seed in seeds:
                        rows = method_group[method_group.seed == seed]
                        ok = (
                            len(rows) == count
                            and field in rows
                            and np.isfinite(rows[field]).all()
                            and all(rows.status == "success")
                        )
                        complete &= ok
                        values.append(
                            float(rows[field].mean())
                            if len(rows) == count and field in rows
                            else np.nan
                        )
                    means[method, metric] = (np.array(values), complete)
                    summary.append(
                        dict(
                            scene=scene,
                            noise=noise,
                            method=method,
                            metric=metric,
                            independent_units=len(seeds),
                            fit_count=len(method_group),
                            complete=bool(complete),
                            mean=float(np.mean(values)),
                            sample_SD=float(np.std(values, ddof=1))
                            if len(values) > 1
                            else np.nan,
                        )
                    )
            for comparison, ref in [("EM_vs_P1", "P1_FEM")] + (
                [("alpha5_vs_alpha4", "EM_alpha4_closed")]
                if scene == "A" and noise == 0.005
                else []
            ):
                for metric in METRICS:
                    main, ok1 = means.get(
                        ("EM_alpha5_closed", metric), (np.full(len(seeds), np.nan), False)
                    )
                    control, ok2 = means.get(
                        (ref, metric), (np.full(len(seeds), np.nan), False)
                    )
                    delta = main - control
                    half = (
                        float(
                            student_t.ppf(0.975, len(seeds) - 1)
                            * np.std(delta, ddof=1)
                            / np.sqrt(len(seeds))
                        )
                        if len(seeds) > 1
                        else np.nan
                    )
                    mean = float(np.mean(delta))
                    tol = run.cfg["accuracy_comparison"]["numerical_tie_absolute_tolerance"]
                    complete = ok1 and ok2
                    row = dict(
                        scene=scene,
                        noise=noise,
                        comparison=comparison,
                        metric=metric,
                        independent_units=len(seeds),
                        statistical_unit="pair_mean_of_individual_errors"
                        if scene == "B"
                        else "seed",
                        comparison_complete=bool(complete),
                        main_mean=float(np.mean(main)),
                        reference_mean=float(np.mean(control)),
                        main_SD=float(np.std(main, ddof=1)) if len(seeds) > 1 else np.nan,
                        reference_SD=float(np.std(control, ddof=1))
                        if len(seeds) > 1
                        else np.nan,
                        mean_difference=mean,
                        paired_95_lower=mean - half,
                        paired_95_upper=mean + half,
                        relative_change_percent=float(
                            (np.mean(main) / np.mean(control) - 1) * 100
                        ),
                        wins=int(sum(delta < -tol)),
                        losses=int(sum(delta > tol)),
                        ties=int(sum(abs(delta) <= tol)),
                        outcome="incomplete"
                        if not complete
                        else "mean_better"
                        if mean < -tol
                        else "mean_worse"
                        if mean > tol
                        else "numerical_tie",
                        paired_evidence="incomplete"
                        if not complete
                        else "below_zero"
                        if mean + half < 0
                        else "above_zero"
                        if mean - half > 0
                        else "crosses_zero",
                    )
                    outcomes.append(row)
                    for seed, a, b in zip(seeds, main, control):
                        pairs.append(
                            dict(
                                scene=scene,
                                noise=noise,
                                comparison=comparison,
                                metric=metric,
                                seed=seed,
                                main_error=a,
                                reference_error=b,
                                difference=a - b,
                                statistical_unit=row["statistical_unit"],
                            )
                        )
            main = g[g.method == "EM_alpha5_closed"]
            row = dict(
                scene=scene,
                noise=noise,
                fits=len(main),
                independent_units=len(seeds),
                complete=bool(
                    len(main) == count * len(seeds) and all(main.status == "success")
                ),
                model="fixed_prior_finite_jet_GN_Laplace",
            )
            for field in [
                "a_containment",
                "gamma_containment",
                "a_mean_interval_width",
                "gamma_mean_interval_width",
            ]:
                vals = [
                    float(main[main.seed == seed][field].mean())
                    if len(main[main.seed == seed]) == count and field in main
                    else np.nan
                    for seed in seeds
                ]
                row[field] = float(np.mean(vals))
                row[field + "_SD"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else np.nan
            uq.append(row)
    summary = pd.DataFrame(summary)
    outcomes = pd.DataFrame(outcomes)
    uq = pd.DataFrame(uq)
    summary.to_csv(run.path / "exp4_summary.csv", index=False)
    outcomes.to_csv(run.report / "accuracy_outcome.csv", index=False)
    pd.DataFrame(pairs).to_csv(run.report / "paired_accuracy.csv", index=False)
    uq.to_csv(run.report / "uq_summary.csv", index=False)
    failures = [
        dict(
            scope="formal", case_id=r["case_id"], status=r["status"], reason=r.get("reason", "")
        )
        for r in records
        if r["status"] != "success"
    ]
    pd.DataFrame(failures, columns=["scope", "case_id", "status", "reason"]).to_csv(
        run.report / "failure_register.csv", index=False
    )
    validation = (
        json.loads((run.report / "validation.json").read_text())
        if (run.report / "validation.json").exists()
        else {}
    )
    accepted = (
        len(df) == len(expected) and not missing and not extra and all(df.status == "success")
    )
    complete = dict(
        run_id=run.id,
        expected_cases=len(expected),
        present_cases=len(df),
        groups=groups,
        records_complete=not missing and not extra and len(df) == len(expected),
        all_formal_cases_success=bool(accepted),
        inverse_fits=len(inv),
        expected_inverse_fits=sum(k.startswith("exp4") for k in expected),
        main_method_UQ=int(sum(inv.method == "EM_alpha5_closed")),
        expected_main_method_UQ=sum(
            k.startswith("exp4") and "EM_alpha5_closed" in k for k in expected
        ),
        implementation_validated=bool(validation.get("passed")),
        numerical_acceptance=bool(accepted and validation.get("passed")),
        missing_case_ids=missing,
        extra_case_ids=extra,
        failed_case_ids=df[df.status != "success"].case_id.tolist(),
        prior="fixed_R0",
    )
    for scene in ["A", "B"]:
        sub = outcomes[(outcomes.scene == scene) & (outcomes.comparison == "EM_vs_P1")]
        complete[scene + "_mean_better_cells"] = int(sum(sub.outcome == "mean_better"))
        complete[scene + "_comparison_cells"] = len(sub)
        complete[scene + "_paired_intervals_below_zero"] = int(
            sum(sub.paired_evidence == "below_zero")
        )
        complete[scene + "_all_means_better"] = bool(
            len(sub) == 12 and all(sub.outcome == "mean_better")
        )
    dump(run.path / "completion.json", complete)
    run.manifest.update(
        status="final_numerically_complete"
        if complete["numerical_acceptance"]
        else "incomplete",
        completed_scientific_records=len(df),
    )
    dump(run.path / "manifest.json", run.manifest)
    state_diagnostics(run, records)
    run.log(f"{len(inv)} fits. Paired errors and interval summaries are in {run.report}.")
    return complete


def state_diagnostics(run, records):
    rows = []
    wanted = [
        "status",
        "iterations",
        "original_energy",
        "raw_constraint",
        "raw_pde_residual",
        "raw_endpoint_r1",
        "raw_endpoint_r2",
        "flux_residual",
        "stationarity",
        "independent_stationarity",
        "linear_residual",
        "componentwise_backward_error",
        "factor_coordinate_residual",
        "factor_dual_residual",
        "factor_residual",
    ]
    for r in records:
        if r["experiment"] in ["exp3a", "exp3b"]:
            rows.append(
                dict(
                    case_id=r["case_id"],
                    kind="forward",
                    n=r["n"],
                    **{k: r.get(k) for k in wanted},
                )
            )
        elif r["experiment"] == "exp2" and "scaling" in r["case_id"]:
            p = run.data / (r["case_id"] + "_timings.json")
            if p.exists():
                for d in json.loads(p.read_text()):
                    rows.append(
                        dict(
                            case_id=r["case_id"],
                            kind="zero_cold_repeat",
                            n=r["n"],
                            repeat=d["repeat"],
                            **{k: d.get(k) for k in wanted},
                        )
                    )
        elif r["experiment"].startswith("exp4"):
            p = run.data / (r["case_id"] + "_state_checks.json")
            if p.exists():
                d = json.loads(p.read_text())
                for k, (m, c) in enumerate(zip(d["state_metrics"], d["independent_checks"])):
                    rows.append(
                        dict(
                            case_id=r["case_id"],
                            kind="inverse_state",
                            n=r["state_subdivisions"],
                            load=k,
                            **{s: ({**m, **c}).get(s) for s in wanted},
                        )
                    )
    pd.DataFrame(rows).to_csv(run.report / "state_diagnostics.csv", index=False)
