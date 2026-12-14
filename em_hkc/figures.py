"""Figures 3 to 9 from the CSV tables and saved fields of a completed run."""

import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter

root = Path(__file__).resolve().parents[1]
colors = ["#125c8c", "#cc6b32", "#28917c", "#87589a", "#6a6a6a"]
methods = ["EM_alpha5_closed", "EM_alpha4_closed", "EM_alpha4_open", "EM_alpha3_base", "P1_FEM"]
names = ["Order 5, closed", "Order 4, closed", "Order 4, open", "Order 3", "P1"]
markers = ["o", "s", "^", "D", "x"]
blue = "#125C8C"
orange = "#CC6B32"
green = "#28917C"
gray = "#343A40"


PLOT_STYLE = {
    "font.family": "serif",
    "font.size": 10.5,
    "axes.labelsize": 10.5,
    "axes.titlesize": 11,
    "legend.fontsize": 10,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "pdf.fonttype": 42,
    "axes.spines.top": False,
    "axes.spines.right": False,
}
DETAIL_STYLE = {
    **PLOT_STYLE,
    "font.serif": ["STIXGeneral"],
    "mathtext.fontset": "stix",
    "axes.linewidth": 0.6,
    "lines.linewidth": 1.2,
}


def letter(ax, label):
    ax.text(
        -0.16, 1.04, label, transform=ax.transAxes, fontweight="bold", fontsize=11, va="bottom"
    )


def save(fig, folder, number):
    for ax in fig.axes:
        if ax.get_xscale() == "log":
            ax.xaxis.set_minor_formatter(NullFormatter())
    for ext in ("pdf", "png"):
        fig.savefig(folder / f"Fig{number}.{ext}", dpi=220, bbox_inches="tight")
    plt.close(fig)


def local_energy(run, reports, art):
    with plt.rc_context(PLOT_STYLE):
        d = pd.read_csv(run / "exp1.csv", float_precision="round_trip")
        fig, ax = plt.subplots(3, 1, figsize=(4.9, 6.4), layout="constrained")
        for k, metric in enumerate(
            ["block_error", "low_mode_energy_error", "identity_residual"]
        ):
            for j, (a, g) in enumerate(d.groupby("alpha_u")):
                g = g.sort_values("z")
                y = g[metric].to_numpy(float)
                assert np.all(y > 0)
                ax[k].loglog(
                    g.z, y, "o-", ms=3, lw=1, color=colors[j], label=rf"$\alpha={int(a)}$"
                )
            if k == 0:
                for j, (a, g) in enumerate(d.groupby("alpha_u")):
                    g = g.sort_values("z")
                    ax[k].loglog(g.z, g.naive_error, "x--", ms=3, lw=0.8, color=colors[j])
            ax[k].set_xlabel(r"$z=\kappa h$")
            ax[k].grid(alpha=0.2, which="major")
            ax[k].set_title(["Energy block", "Weak polynomial mode", "Boundary identity"][k])
            ax[k].set_ylabel("Relative error")
            ax[k].legend()
        save(fig, art, 3)


def scaling(run, reports, art):
    with plt.rc_context(PLOT_STYLE):
        d = pd.read_csv(run / "exp2.csv")
        g = d[d.scaling_member.notna()].sort_values("n")
        fig, ax = plt.subplots(3, 1, figsize=(4.9, 5.8), layout="constrained")
        for j, col in enumerate(["continuous_relative_L2", "flux_continuous_relative_L2"]):
            ax[0].loglog(g.n, g[col], "o-", ms=4, color=colors[j], label=["State", "Flux"][j])
        ax[0].legend()
        ax[0].set_ylabel("Relative $L^2$ error")
        ax[0].set_title("Continuous reconstruction")
        ax[1].loglog(g.n, g.factor_nonzeros, "o-", color=colors[0], ms=4)
        ax[1].set_ylabel("LU nonzeros")
        ax[1].set_title("Sparse factor size")
        ax[2].loglog(g.n, g.total_seconds, "o-", color=colors[2], ms=4)
        ax[2].set_ylabel("Median time (s)")
        ax[2].set_title("Assembly and state solve")
        for a in ax:
            a.set_xlabel("$n$ (intervals per edge)")
            a.set_xticks(g.n, [str(int(x)) for x in g.n], rotation=45)
            a.grid(alpha=0.2)
        save(fig, art, 4)


def forward_error(run, reports, art):
    with plt.rc_context(PLOT_STYLE):
        fig, ax = plt.subplots(2, 2, figsize=(4.9, 5.3), layout="constrained")
        for col, case in enumerate(["exp3a", "exp3b"]):
            d = pd.read_csv(run / (case + ".csv"))
            for i, m in enumerate(methods):
                g = d[d.method == m].sort_values("n")
                if g.empty:
                    continue
                for row, metric in enumerate(
                    ["continuous_relative_L2", "flux_continuous_relative_L2"]
                ):
                    ax[row, col].loglog(
                        g.n,
                        g[metric],
                        marker=markers[i],
                        color=colors[i],
                        label=names[i],
                        ms=4,
                        lw=1.2,
                    )
            for row in range(2):
                ax[row, col].set_xlabel("$n$ (intervals per edge)")
                ax[row, col].set_xticks([8, 16, 32, 64], ["8", "16", "32", "64"])
                ax[row, col].set_ylabel([r"State error $E_u$", r"Flux error $E_q$"][row])
                ax[row, col].grid(alpha=0.2)
            ax[0, col].set_title(["Kirchhoff", "Variable diffusion / Robin"][col])
        handles, labels = ax[0, 0].get_legend_handles_labels()
        fig.legend(
            handles, labels, ncol=2, loc="outside lower center", fontsize=10, frameon=False
        )
        save(fig, art, 5)


def flux_error(run, reports, art):
    with plt.rc_context(PLOT_STYLE):
        fig, ax = plt.subplots(1, 2, figsize=(4.9, 2.8), layout="constrained")
        for col, sc in enumerate(["A", "B"]):
            d = pd.read_csv(run / ("exp4" + sc + ".csv"))
            for j, m in enumerate(["EM_alpha5_closed", "P1_FEM"]):
                t = d[d.method == m]
                if sc == "B":
                    t = t.groupby(
                        ["noise", "seed"], as_index=False
                    ).combined_two_load_flux_relative_L2.mean()
                g = t.groupby("noise").combined_two_load_flux_relative_L2.agg(["mean", "std"])
                ax[col].errorbar(
                    g.index * 100,
                    g["mean"] * 100,
                    yerr=g["std"] * 100,
                    marker=["o", "s"][j],
                    color=colors[j],
                    capsize=3,
                    label=["Order 5", "P1"][j],
                )
            ax[col].set_title(["Mixed layout A", "Interior layout B"][col])
            ax[col].set_xlabel("Noise (%)")
            ax[col].set_ylabel(r"Flux error $E_q$ (%)")
            ax[col].set_xticks([0.5, 2, 5])
            ax[col].legend()
            ax[col].grid(alpha=0.2)
        save(fig, art, 6)


def paired_intervals(run, reports, art):
    with plt.rc_context(DETAIL_STYLE):
        # All 24 prescribed main-method/P1 paired comparisons; one axis scale per physical output.
        d = pd.read_csv(reports / "accuracy_outcome.csv", float_precision="round_trip")
        d = d[d.comparison == "EM_vs_P1"].copy()
        assert len(d) == 24
        metrics = ["Ea", "Egamma", "Eu", "Eq"]
        mlab = [r"$E_a$", r"$E_\gamma$", r"$E_u$", r"$E_q$"]
        noises = [0.005, 0.02, 0.05]
        fig, axs = plt.subplots(4, 2, figsize=(4.9, 6.2), layout="constrained")
        for i, m in enumerate(metrics):
            allm = d[d.metric == m]
            lo = min(0, 100 * allm.paired_95_lower.min())
            hi = max(0, 100 * allm.paired_95_upper.max())
            pad = 0.10 * (hi - lo)
            for j, scene in enumerate(["A", "B"]):
                ax = axs[i, j]
                g = d[(d.metric == m) & (d.scene == scene)].set_index("noise")
                ax.axvline(0, color="#929AA2", lw=0.8, ls="--", zorder=0)
                for n, y in zip(noises, [2, 1, 0]):
                    r = g.loc[n]
                    mean = 100 * r.mean_difference
                    lower = 100 * r.paired_95_lower
                    upper = 100 * r.paired_95_upper
                    c = orange if lower <= 0 <= upper else blue
                    ax.errorbar(
                        mean,
                        y,
                        xerr=[[mean - lower], [upper - mean]],
                        fmt="o",
                        color=c,
                        mec=c,
                        mfc="white" if c == orange else c,
                        ms=4,
                        capsize=2,
                        lw=1.15,
                    )
                ax.set_xlim(lo - pad, hi + pad)
                ax.set_ylim(-0.55, 2.55)
                ax.set_yticks([2, 1, 0], ["0.5%", "2%", "5%"])
                ax.tick_params(axis="y", length=0)
                ax.set_axisbelow(True)
                ax.grid(axis="x", alpha=0.16)
                ax.set_ylabel(mlab[i] + " · noise")
                letter(ax, chr(97 + i * 2 + j))
                if i == 0:
                    ax.set_title(
                        "Mixed layout A" if scene == "A" else "Interior layout B", pad=16
                    )
                if i == 3:
                    ax.set_xlabel("Difference (pp)")
        fig.get_layout_engine().set(h_pad=0.07, w_pad=0.08, hspace=0.05, wspace=0.07)
        save(fig, art, 7)
        d.to_csv(reports / "paired_plot_data.csv", index=False)


def fields(run, reports, art):
    with plt.rc_context(DETAIL_STYLE):
        # Predetermined first antithetic pair in B; middle prescribed noise level, both signs, all edges.
        with np.load(root / "data/common_evaluation.npz") as z:
            common = {k: z[k] for k in z.files}
        with np.load(root / "data/flux_reference.npz") as z:
            truth_q = z["flux_truth"].reshape(2, -1)
        edges = yaml.safe_load((run / "frozen_config.yaml").read_text())["exp4"]["graph"][
            "edges"
        ]
        lengths = np.array([e[2] for e in edges])
        assert len(lengths) == 14
        edge = common["edge"]
        s = common["s"]
        x = edge + s / lengths[edge]
        records = {}
        for sign in ["plus", "minus"]:
            for method in ["EM_alpha5_closed", "P1_FEM"]:
                p = (
                    run
                    / "data"
                    / f"exp4B_{method}_fixed_R0_noise0.02_seed940001_sign{sign}.npz"
                )
                with np.load(p) as z:
                    records[sign, method] = {
                        "a": z["coefficient_eval"].copy(),
                        "q": z["flux_eval"].reshape(2, -1).copy(),
                        "data_id": str(z["data_id"]),
                    }
            assert (
                records[sign, "EM_alpha5_closed"]["data_id"]
                == records[sign, "P1_FEM"]["data_id"]
            )
        fig, axs = plt.subplots(
            3, 2, figsize=(4.9, 5.3), sharex=True, sharey="row", layout="constrained"
        )
        for j, sign in enumerate(["plus", "minus"]):
            for i in range(3):
                ax = axs[i, j]
                for e in range(14):
                    sel = edge == e
                    if e % 2 == 0:
                        ax.axvspan(e, e + 1, color="#EFF2F4", zorder=0)
                    tr = common["coefficient_truth"][sel] if i == 0 else truth_q[i - 1, sel]
                    ax.plot(
                        x[sel],
                        tr,
                        color=gray,
                        lw=1.25,
                        label="Reference" if e == 0 else None,
                        zorder=5,
                    )
                    for method, c, ls in [
                        ("P1_FEM", orange, "--"),
                        ("EM_alpha5_closed", blue, "-"),
                    ]:
                        r = records[sign, method]
                        v = r["a"][sel] if i == 0 else r["q"][i - 1, sel]
                        ax.plot(
                            x[sel],
                            v,
                            color=c,
                            lw=0.9,
                            ls=ls,
                            label=("P1" if method == "P1_FEM" else "Order 5")
                            if e == 0
                            else None,
                            zorder=3 if method == "P1_FEM" else 4,
                        )
                if i > 0:
                    ax.axhline(0, color="#BBC1C7", lw=0.55, zorder=1)
                ax.set_xlim(0, 14)
                ax.set_ylabel(["Conductivity $a$", "Flux $q_1$", "Flux $q_2$"][i])
                letter(ax, chr(97 + i * 2 + j))
                ax.set_xticks(np.arange(0, 14, 3) + 0.5, [str(e) for e in range(0, 14, 3)])
                ax.tick_params(axis="x", labelsize=10, length=2)
                if i == 2:
                    ax.set_xlabel("Edge index")
            axs[0, j].set_title(
                "Positive noise" if sign == "plus" else "Negative noise", pad=13
            )
        handles, labels = axs[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, ncol=3, loc="outside lower center", frameon=False)
        save(fig, art, 8)


def uncertainty(run, reports, art):
    with plt.rc_context(DETAIL_STYLE):
        # Conditional calibration: fixed summaries, no spatial-independence assumption.
        uq = pd.read_csv(reports / "uq_summary.csv", float_precision="round_trip")
        assert len(uq) == 6
        fig, axs = plt.subplots(2, 2, figsize=(4.9, 4.9), layout="constrained")
        for j, (contain, width, title) in enumerate(
            [
                ("a_containment", "a_mean_interval_width", "Conductivity"),
                ("gamma_containment", "gamma_mean_interval_width", "Robin coefficient"),
            ]
        ):
            for sc, c, m in [("A", green, "s"), ("B", blue, "o")]:
                g = uq[uq.scene == sc].sort_values("noise")
                x = 100 * g.noise.to_numpy()
                axs[0, j].plot(
                    x, 100 * g[contain], marker=m, color=c, label=f"Layout {sc}", ms=4
                )
                axs[1, j].plot(x, g[width], marker=m, color=c, label=f"Layout {sc}", ms=4)
            axs[0, j].axhline(95, color=gray, lw=0.85, ls="--", label="Nominal 95%")
            axs[0, j].set_ylim(82, 101)
            axs[0, j].set_title(title, pad=12)
            axs[0, j].set_ylabel("Containment (%)")
            axs[1, j].set_ylabel("Mean interval width")
            for i in [0, 1]:
                axs[i, j].set_xticks([0.5, 2, 5], ["0.5", "2", "5"])
                axs[i, j].set_xlabel("Noise (%)")
                axs[i, j].grid(alpha=0.15)
                letter(axs[i, j], chr(97 + i * 2 + j))

            axs[1, j].set_ylim(bottom=0)
        handles, labels = axs[0, 0].get_legend_handles_labels()
        fig.legend(
            handles, labels, ncol=3, loc="outside lower center", frameon=False, fontsize=10
        )
        save(fig, art, 9)
        uq.to_csv(reports / "uq_plot_data.csv", index=False)


def numerical_tables(run, reports):
    # Final-point inclusive estimation cost uses the sum per fit, before the median.
    cost = []
    for sc in ["A", "B"]:
        d = pd.read_csv(run / ("exp4" + sc + ".csv"))
        d["estimation_seconds"] = d.MAP_seconds + d.final_recompute_seconds
        for (m, n), g in d.groupby(["method", "noise"]):
            cost.append(
                dict(
                    scene=sc,
                    method=m,
                    noise=n,
                    median_estimation_seconds=float(g.estimation_seconds.median()),
                    median_uq_seconds=float(g.UQ_seconds.median()),
                    fits=len(g),
                )
            )
    (reports / "cost_summary.json").write_text(json.dumps(cost, indent=2))
    # Compact finest-grid table with state and flux empirical rates.
    rows = []
    for case in ["exp3a", "exp3b"]:
        d = pd.read_csv(run / (case + ".csv"))
        for m in methods:
            g = d[d.method == m].sort_values("n")
            if g.empty:
                continue
            a, b = g.iloc[-2], g.iloc[-1]
            rows.append(
                dict(
                    problem=case,
                    method=m,
                    n=int(b.n),
                    Eu=b.continuous_relative_L2,
                    Eq=b.flux_continuous_relative_L2,
                    rate_u=float(np.log2(a.continuous_relative_L2 / b.continuous_relative_L2)),
                    rate_q=float(
                        np.log2(a.flux_continuous_relative_L2 / b.flux_continuous_relative_L2)
                    ),
                )
            )
    (reports / "forward_table.json").write_text(json.dumps(rows, indent=2))


PLOTS = {
    3: local_energy,
    4: scaling,
    5: forward_error,
    6: flux_error,
    7: paired_intervals,
    8: fields,
    9: uncertainty,
}


def draw(run_id, figure=None):
    """Render a single figure or the complete set from a saved run."""
    run = root / "results" / run_id
    reports = root / "reports" / run_id
    art = root / "figures" / run_id
    if not run.is_dir():
        raise FileNotFoundError(
            f"No saved run at {run}. Check --run-id or run the experiments first."
        )
    art.mkdir(parents=True, exist_ok=True)
    reports.mkdir(parents=True, exist_ok=True)
    numbers = PLOTS if figure is None else [figure]
    for number in numbers:
        try:
            PLOTS[number](run, reports, art)
        except FileNotFoundError as exc:
            raise FileNotFoundError(f"Figure {number} needs {exc.filename}") from exc
        print(art / f"Fig{number}.pdf")
    if figure is None:
        numerical_tables(run, reports)
