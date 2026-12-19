"""Numerical tables in the order and units of Section 6."""

from decimal import Decimal, localcontext
from fractions import Fraction

import numpy as np
import pandas as pd
import yaml

from .storage import ROOT, dump

METHODS = ("EM_alpha5_closed", "EM_alpha4_closed", "EM_alpha4_open", "EM_alpha3_base", "P1_FEM")


def graph_edges(run):
    config = run / "frozen_config.yaml"
    if not config.exists():
        config = ROOT / "experiments.yaml"
    cfg = yaml.safe_load(config.read_text())
    rows = []
    for problem, group in [("Forward", "exp3"), ("Inverse", "exp4")]:
        for edge, (start, end, length) in enumerate(cfg[group]["graph"]["edges"]):
            rows.append((problem, edge, start, end, length))
    return pd.DataFrame(rows, columns=["graph", "edge", "start", "end", "length"])


def dense_comparison(run):
    data = pd.read_csv(run / "exp2.csv", float_precision="round_trip")
    rows = data[data.method == "same_model_dense_sparse"].sort_values(["alpha_u", "n"])
    table = rows[
        ["alpha_u", "n", "relative_jet_difference", "relative_energy_difference"]
    ].rename(columns={"alpha_u": "alpha"})
    table[["alpha", "n"]] = table[["alpha", "n"]].astype(int)
    table["dense_reference"] = np.where(rows.dense_precision == 53, "double", "100-digit")
    return table


def finest_grid(run):
    rows = []
    for case in ("exp3a", "exp3b"):
        data = pd.read_csv(run / f"{case}.csv", float_precision="round_trip")
        for method in METHODS:
            group = data[data.method == method].sort_values("n")
            if group.empty:
                continue
            a, b = group.iloc[-2], group.iloc[-1]
            if (a.n, b.n) != (32, 64):
                raise ValueError(f"Missing final refinement for {case}, {method}")
            rows.append(
                dict(
                    problem=case,
                    method=method,
                    n=int(b.n),
                    Eu=b.continuous_relative_L2,
                    Eq=b.flux_continuous_relative_L2,
                    rate_u=np.log2(a.continuous_relative_L2 / b.continuous_relative_L2),
                    rate_q=np.log2(
                        a.flux_continuous_relative_L2 / b.flux_continuous_relative_L2
                    ),
                )
            )
    return pd.DataFrame(rows)


def endpoints(interval):
    """Recover the exact bounds before taking ratios or rounding for print."""
    return tuple(
        Fraction((-1) ** x["sign"] * int(x["mantissa"])) * Fraction(2) ** x["exponent"]
        for x in interval["exact_binary"]
    )


def rounded(bounds, *, rate=False):
    with localcontext() as ctx:
        ctx.prec = 60
        values = [Decimal(x.numerator) / Decimal(x.denominator) for x in bounds]
        if rate:
            a, b = (f"{v.ln() / Decimal(2).ln():.4f}" for v in values)
        else:
            a, b = (f"{v:.5e}" for v in values)
    if a != b:
        raise ArithmeticError(f"Interval spans two displayed values: {a} and {b}")
    return a


def strong_norms(run, reports):
    """Integrate the squared derivatives on each cell using Appendix A."""
    from checks.kirchhoff import certify

    previous = {}
    rows = []
    for n in (8, 16, 32, 64):
        cert = certify(run, n)
        dump(reports / f"kirchhoff_n{n}.json", cert)
        row = {"n": n}
        for quantity in ("H2_state", "H1_flux"):
            bounds = endpoints(cert["absolute_" + quantity])
            row[quantity] = rounded(bounds)
            rate = ""
            if quantity in previous:
                low, high = previous[quantity]
                rate = rounded((low / bounds[1], high / bounds[0]), rate=True)
            row[quantity + "_rate"] = rate
            previous[quantity] = bounds
        rows.append(row)
    return pd.DataFrame(rows)


def paired_errors(reports, number):
    scene, comparison = {
        5: ("B", "EM_vs_P1"),
        6: ("A", "EM_vs_P1"),
        7: ("A", "alpha5_vs_alpha4"),
    }[number]
    data = pd.read_csv(reports / "accuracy_outcome.csv", float_precision="round_trip")
    rows = data[(data.scene == scene) & (data.comparison == comparison)]
    if len(rows) != (4 if number == 7 else 12) or not rows.comparison_complete.all():
        raise ValueError(f"Incomplete paired estimates for Table {number}")
    reference = "order4_pct" if number == 7 else "P1_pct"
    return pd.DataFrame(
        {
            "noise_pct": 100 * rows.noise,
            "quantity": rows.metric,
            "order5_pct": 100 * rows.main_mean,
            reference: 100 * rows.reference_mean,
            "change_pct": rows.relative_change_percent,
            "lower95_pp": 100 * rows.paired_95_lower,
            "upper95_pp": 100 * rows.paired_95_upper,
        }
    )


def intervals(reports):
    data = pd.read_csv(reports / "uq_summary.csv", float_precision="round_trip")
    return pd.DataFrame(
        {
            "layout": data.scene,
            "noise_pct": 100 * data.noise,
            "a_containment_pct": 100 * data.a_containment,
            "a_width": data.a_mean_interval_width,
            "gamma_containment_pct": 100 * data.gamma_containment,
            "gamma_width": data.gamma_mean_interval_width,
        }
    )


def numerical_tables(run, reports):
    """Include the final state and sensitivity evaluation in each fit time."""
    cost = []
    for scene in ("A", "B"):
        data = pd.read_csv(run / f"exp4{scene}.csv", float_precision="round_trip")
        data["estimation_seconds"] = data.MAP_seconds + data.final_recompute_seconds
        for (method, noise), group in data.groupby(["method", "noise"]):
            cost.append(
                dict(
                    scene=scene,
                    method=method,
                    noise=noise,
                    median_estimation_seconds=group.estimation_seconds.median(),
                    median_uq_seconds=group.UQ_seconds.median(),
                    fits=len(group),
                )
            )
    dump(reports / "cost_summary.json", cost)
    dump(reports / "forward_table.json", finest_grid(run).to_dict("records"))


def write_tables(run_id, number=None):
    run = ROOT / "results" / run_id
    reports = ROOT / "reports" / run_id
    reports.mkdir(parents=True, exist_ok=True)
    for i in range(1, 9) if number is None else [number]:
        if i == 1:
            table = graph_edges(run)
        elif i == 2:
            table = dense_comparison(run)
        elif i == 3:
            table = finest_grid(run).replace(
                {"problem": {"exp3a": "Kirchhoff", "exp3b": "Robin"}}
            )
        elif i == 4:
            table = strong_norms(run, reports)
        elif i in (5, 6, 7):
            table = paired_errors(reports, i)
        else:
            table = intervals(reports)
        path = reports / f"Table{i}.csv"
        table.to_csv(path, index=False)
        print(path)
    if number is None:
        numerical_tables(run, reports)


def interface_bounds(run_id):
    from checks.interfaces import enclose

    for scene in ("A", "B"):
        cert = enclose(ROOT / "results" / run_id, ROOT / "data", scene)
        dump(ROOT / "reports" / run_id / f"interfaces_{scene}.json", cert)
        for load in (0, 1):
            value = cert["upper_bounds"][f"load_{load}_weighted_interface_over_h6"]
            print(f"Layout {scene}, load {load + 1}: {value['display'][1]}")
