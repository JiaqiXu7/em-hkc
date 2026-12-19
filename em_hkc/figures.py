"""Numerical figures in Section 6."""

import matplotlib
import numpy as np
import pandas as pd
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import NullFormatter, NullLocator

from .storage import ROOT


def frame(file):
    return pd.read_csv(file, float_precision="round_trip")


def read(run, experiment):
    df = frame(run / f"exp{experiment}.csv")
    if not df.status.eq("success").all():
        raise ValueError(f"Check the unsuccessful cases in exp{experiment}.csv")
    return df


blue, red, green, grey = "#09577f", "#bc551c", "#168269", "#4e5357"
STYLE = {
    "font.family": "serif",
    "font.serif": ["STIXGeneral"],
    "mathtext.fontset": "stix",
    "font.size": 9.5,
    "axes.labelsize": 9.5,
    "axes.titlesize": 10,
    "xtick.labelsize": 8.7,
    "ytick.labelsize": 8.7,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.6,
    "legend.fontsize": 9,
    "legend.frameon": False,
    "xtick.major.size": 2.8,
    "ytick.major.size": 2.8,
    "xtick.major.pad": 2,
    "ytick.major.pad": 2,
    "lines.linewidth": 1.12,
    "lines.markersize": 4,
    "pdf.fonttype": 42,
    "axes.labelpad": 2,
}


def style(ax):
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#dae0e4", lw=0.5)
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.yaxis.set_minor_formatter(NullFormatter())


def key(fig, handles, labels=None):
    fig.legend(
        handles,
        labels or [h.get_label() for h in handles],
        loc="upper center",
        ncol=len(handles),
        bbox_to_anchor=(0.53, 1.006),
        columnspacing=1.55,
        handlelength=1.9,
        handletextpad=0.5,
    )


def ticks(ax, positions, labels=None):
    ax.set_xticks(positions, labels or [str(int(n)) for n in positions])
    ax.xaxis.set_minor_locator(NullLocator())


methods = [
    ("EM_alpha5_closed", r"$\alpha=5$, closed", blue, "o", "-"),
    ("EM_alpha4_closed", r"$\alpha=4$, closed", red, "s", "-"),
    ("EM_alpha4_open", r"$\alpha=4$, open", red, "s", "--"),
    ("EM_alpha3_base", r"$\alpha=3$", green, "^", "-."),
    ("P1_FEM", "P1", grey, "x", ":"),
]


def energy_and_scaling(run, report):
    """Local energy on short intervals and sparse scaling on three parallel edges."""
    loc = read(run, "1")
    df = read(run, "2")
    sc = df[df.scaling_member.notna()].sort_values("n")
    assert len(loc) == 114 and len(sc) == 7
    fig, axs = plt.subplots(3, 2, figsize=(6.45, 4.24))
    fig.subplots_adjust(
        left=0.099, bottom=0.105, right=0.98, top=0.85, hspace=0.36, wspace=0.34
    )
    for i, (col, ylabel) in enumerate(
        zip(
            ["block_error", "low_mode_energy_error", "identity_residual"],
            ["Block error", "Weak mode", "Boundary identity"],
        )
    ):
        a = axs[i, 0]
        for j, (alpha, g) in enumerate(loc.groupby("alpha_u")):
            g = g.sort_values("z")
            c, m = [green, red, blue][j], ["^", "s", "o"][j]
            a.loglog(
                g.z,
                g[col],
                color=c,
                marker=m,
                label=rf"$\alpha={int(alpha)}$",
                ms=2.55,
                lw=0.78,
            )
            if i == 0:
                a.loglog(g.z, g.naive_error, "x--", color=c, lw=0.8, ms=2.8)
        a.set_ylabel(ylabel)
        a.set_xticks(10.0 ** np.arange(-6, 2))
        if i == 0:
            a.set_yticks([1, 1e-10, 1e-20, 1e-30])
        if i < 2:
            a.tick_params(labelbottom=False)
        else:
            a.set_xlabel(r"$z=\kappa h_I$")
        ax = axs[i, 1]
        for metric, color, marker, label in [
            [
                ("continuous_relative_L2", blue, "o", "State"),
                ("flux_continuous_relative_L2", red, "s", "Flux"),
            ],
            [("factor_nonzeros", blue, "o", "LU")],
            [("total_seconds", green, "^", "Wall time")],
        ][i]:
            ax.loglog(sc.n, sc[metric], color=color, marker=marker, ms=3.6, label=label)
        ticks(ax, sc.n)
        if i == 0:
            ax.legend(
                loc="upper right", handlelength=1.35, borderaxespad=0.13, labelspacing=0.14
            )
        ax.set_ylabel(["Relative error", "LU nonzeros", "Median time (s)"][i])
        if i < 2:
            ax.tick_params(labelbottom=False)
        else:
            ax.set_xlabel(r"Intervals per edge $n$")
    axs[0, 0].set_title("(a) Local energy", loc="left")
    axs[0, 1].set_title("(b) Three-edge graph", loc="left")
    key(
        fig,
        [
            *axs[0, 0].lines[::2],
            Line2D([], [], color=grey, ls="--", marker="x", label="Direct inversion"),
        ],
    )
    return fig


def convergence(run, report):
    """Use the same four flux errors for mesh, wall-time and system-size comparisons."""
    fig, axs = plt.subplots(4, 2, figsize=(6.45, 6.36))
    fig.subplots_adjust(
        left=0.10, bottom=0.070, right=0.98, top=0.895, hspace=0.53, wspace=0.22
    )
    for j, (ex, title) in enumerate(
        [("3a", "Kirchhoff"), ("3b", "Variable conductivity and Robin coupling")]
    ):
        df = read(run, ex)
        assert len(df) == [20, 12][j]
        for i, (xname, yname) in enumerate(
            [
                ("n", "continuous_relative_L2"),
                ("n", "flux_continuous_relative_L2"),
                ("total_seconds", "flux_continuous_relative_L2"),
                ("system_dimension", "flux_continuous_relative_L2"),
            ]
        ):
            ax = axs[i, j]
            for code, label, c, m, ls in methods:
                g = df[df.method == code].sort_values("n")
                if g.empty:
                    continue
                assert list(g.n) == [8, 16, 32, 64]
                ax.loglog(
                    g[xname],
                    g[yname],
                    marker=m,
                    color=c,
                    ls=ls,
                    mfc="white" if "open" in code else c,
                    label=label,
                )
            ax.set_ylim(3e-12 if i == 0 else 1e-11, 1)
            ax.set_yticks([1, 1e-3, 1e-6, 1e-9])
            if i == 0:
                ax.set_title(title, pad=5)
            if j == 0:
                ax.set_ylabel(r"State error $E_u$" if i == 0 else r"Flux error $E_q$")
            if i < 2:
                ticks(ax, [8, 16, 32, 64])
                ax.set_xlim(7.25, 70)
                ax.set_xlabel(r"Intervals per edge $n$")
            elif i == 2:
                ticks(ax, [0.01, 0.03, 0.1, 0.3, 0.8], ["0.01", "0.03", "0.1", "0.3", "0.8"])
                ax.set_xlim(
                    min(0.007, df.total_seconds.min() / 1.2),
                    max(0.9, df.total_seconds.max() * 1.15),
                )
                ax.set_xlabel("Model setup and state solve (s)")
            else:
                ticks(ax, [50, 100, 300, 1000, 3000, 10000])
                ax.set_xlim(40, 22000)
                ax.set_xlabel("Newton system dimension")
            ax.text(0.032, 0.075, "(" + chr(97 + 2 * i + j) + ")", transform=ax.transAxes)
    key(fig, list(axs[0, 0].lines))
    return fig


def inverse_errors(run, report):
    """Layout B uses the mean of the two errors for each seed before pairing methods."""
    pairs = frame(report / "accuracy_outcome.csv").query('comparison=="EM_vs_P1"')
    assert len(pairs) == 24
    fig = plt.figure(figsize=(6.5, 3.85))
    gs = fig.add_gridspec(
        2,
        4,
        top=0.88,
        left=0.099,
        right=0.99,
        bottom=0.119,
        wspace=0.42,
        hspace=0.68,
        height_ratios=(1.1, 1),
    )
    for j, s in enumerate("AB"):
        ax = fig.add_subplot(gs[0, 2 * j : 2 * j + 2])
        subset = pairs[(pairs.scene == s) & (pairs.metric == "Eq")].sort_values("noise")
        for prefix, c, m, label in [
            ("main", blue, "o", "Hermite"),
            ("reference", red, "s", "P1"),
        ]:
            ax.errorbar(
                100 * subset.noise,
                100 * subset[prefix + "_mean"],
                yerr=100 * subset[prefix + "_SD"],
                marker=m,
                color=c,
                label=label,
                capsize=2,
            )
        ax.set_title(
            "Mixed sensors (A)" if j == 0 else "Interior sensors (B)", loc="left", pad=5
        )
        ticks(ax, [0.5, 2, 5], ["0.5", "2", "5"])
        ax.set_xlabel("Noise (%)")
        ax.set_ylim(0, 41)
        ax.set_yticks([0, 10, 20, 30, 40])
        if j == 0:
            ax.set_ylabel(r"$E_q$ (%)")
        ax.legend(
            loc="center right",
            ncol=2,
            handlelength=1.6,
            columnspacing=1,
            borderaxespad=0.5,
            bbox_to_anchor=(0.98, 0.846 if j == 0 else 0.54),
        )
    for k, (metric, label) in enumerate(
        zip(["Ea", "Egamma", "Eu", "Eq"], [r"$E_a$", r"$E_\gamma$", r"$E_u$", r"$E_q$"])
    ):
        a = fig.add_subplot(gs[1, k])
        a.axvline(0, color=grey, lw=0.8, ls="--")
        for j, s in enumerate("AB"):
            g = pairs[(pairs.scene == s) & (pairs.metric == metric)].sort_values("noise")
            y = np.array([5, 4, 3]) - 3 * j
            mid = g.mean_difference.to_numpy() * 100
            a.errorbar(
                mid,
                y,
                xerr=[mid - 100 * g.paired_95_lower, 100 * g.paired_95_upper - mid],
                fmt=["s", "o"][j],
                color=[green, blue][j],
                ms=3.8,
                capsize=1.9,
            )
        a.set_title(label, pad=4)
        a.set_ylim(-0.5, 5.5)
        if k == 0:
            a.set_ylabel("Noise (%)")
        a.set_yticks(
            [5, 4, 3, 2, 1, 0], ["A  0.5", "2", "5", "B  0.5", "2", "5"] if k == 0 else [""] * 6
        )
        a.tick_params(axis="y", length=0)
        a.set_xlabel("Difference (pp)")
        a.margins(x=0.10)
        a.axhline(2.5, color="#b8bfc3", lw=0.7)
    return fig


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


def fields(run, report):
    """Both signs of the first noise pair at 2% in layout B."""
    gray, orange, blue = "#343A40", "#CC6B32", "#125C8C"
    with np.load(ROOT / "data/common_evaluation.npz") as z:
        common = {k: z[k] for k in z.files}
    with np.load(ROOT / "data/flux_reference.npz") as z:
        truth_q = z["flux_truth"].reshape(2, -1)
    edges = yaml.safe_load((run / "frozen_config.yaml").read_text())["exp4"]["graph"]["edges"]
    lengths = np.array([e[2] for e in edges])
    assert len(lengths) == 14
    edge = common["edge"]
    s = common["s"]
    x = edge + s / lengths[edge]
    records = {}
    for sign in ["plus", "minus"]:
        for method in ["EM_alpha5_closed", "P1_FEM"]:
            p = run / "data" / f"exp4B_{method}_fixed_R0_noise0.02_seed940001_sign{sign}.npz"
            with np.load(p) as z:
                records[sign, method] = {
                    "a": z["coefficient_eval"].copy(),
                    "q": z["flux_eval"].reshape(2, -1).copy(),
                    "data_id": str(z["data_id"]),
                }
        assert (
            records[sign, "EM_alpha5_closed"]["data_id"] == records[sign, "P1_FEM"]["data_id"]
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
                        label=("P1" if method == "P1_FEM" else "Order 5") if e == 0 else None,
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
        axs[0, j].set_title("Positive noise" if sign == "plus" else "Negative noise", pad=13)
    handles, labels = axs[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=3, loc="outside lower center", frameon=False)
    return fig


def uncertainty(run, report):
    """Empirical containment and mean interval width on the physical scale."""
    uq = frame(report / "uq_summary.csv")
    fig, axs = plt.subplots(1, 4, figsize=(6.52, 1.77))
    fig.subplots_adjust(left=0.06, right=0.988, wspace=0.43, bottom=0.235, top=0.68)
    for i, field in enumerate(
        [
            "a_containment",
            "gamma_containment",
            "a_mean_interval_width",
            "gamma_mean_interval_width",
        ]
    ):
        ax = axs[i]
        for j, s in enumerate("AB"):
            g = uq.query("scene==@s").sort_values("noise")
            ax.plot(
                100 * g.noise,
                g[field] * (100 if i < 2 else 1),
                marker=["s", "o"][j],
                color=[green, blue][j],
                label="Layout " + s,
            )
        if i < 2:
            ax.axhline(95, ls="--", lw=0.9, color=grey, label="Nominal 95%")
            ax.set_ylim(84, 101.3)
            ax.set_yticks([85, 90, 95, 100])
        else:
            ax.set_ylim(bottom=0)
        ticks(ax, [0.5, 2, 5], ["0.5", "2", "5"])
        ax.set_xlabel("Noise (%)")
        ax.set_title(
            [
                r"$a$ containment (%)",
                r"$\gamma$ containment (%)",
                r"$a$ width",
                r"$\gamma$ width",
            ][i]
        )
    key(fig, list(axs[0].lines))
    return fig


PLOTS = {
    3: energy_and_scaling,
    4: convergence,
    5: inverse_errors,
    6: fields,
    7: uncertainty,
}


def draw(run_id, figure=None):
    run = ROOT / "results" / run_id
    reports = ROOT / "reports" / run_id
    folder = ROOT / "figures" / run_id
    folder.mkdir(parents=True, exist_ok=True)
    for number in PLOTS if figure is None else [figure]:
        plot = PLOTS[number]
        with plt.rc_context(DETAIL_STYLE if number == 6 else STYLE):
            fig = plot(run, reports)
            if number != 6:
                for ax in fig.axes:
                    style(ax)
            options = {"bbox_inches": "tight"}
            if number != 6:
                options["pad_inches"] = 0.045
            for ext in ("pdf", "png"):
                fig.savefig(folder / f"Fig{number}.{ext}", dpi=220, **options)
            plt.close(fig)
        print(folder / f"Fig{number}.pdf")
