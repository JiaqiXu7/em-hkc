#!/usr/bin/env python3
"""Exact source-jet recurrence, polynomial reproduction and actual factor ordering."""

import csv
import json
import math
from pathlib import Path

import numpy as np
import sympy as sp
import yaml
from em_hkc.kernel import construct
from em_hkc.observation import scene_setup
from scipy.linalg import solve_triangular

from checks.hermite import hermite_certificate

ROOT = Path(__file__).resolve().parents[1]


def recurrence():
    x = sp.Symbol("x")
    a, d, r, z = [sp.Function(s)(x) for s in ["a", "d", "r", "z"]]
    basic = -r / a - sp.diff(a, x) * sp.diff(z, x) / a + d * z / a
    B = {0: -1 / a}
    P = -sp.diff(a, x) / a
    Q = d / a
    known = {2: basic}
    checks = []
    for k in range(2, 6):
        expected = sum(B[j] * sp.diff(r, x, j) for j in B) + P * sp.diff(z, x) + Q * z
        actual = sp.diff(basic, x, k - 2)
        for j in range(k - 1, 1, -1):
            actual = actual.subs(sp.diff(z, x, j), known[j])
        residual = sp.simplify(actual - expected)
        checks.append(dict(k=k, exact_residual=str(residual), passed=residual == 0))
        known[k] = expected
        B = {
            j: sp.diff(B.get(j, 0), x) + B.get(j - 1, 0) - (P / a if j == 0 else 0)
            for j in range(k)
        }
        P, Q = sp.diff(P, x) - sp.diff(a, x) * P / a + Q, sp.diff(Q, x) + d * P / a
    return checks


def polynomial(alpha):
    x = sp.Symbol("x")
    mon = sp.Matrix([[x**k for k in range(2 * alpha)]])
    trace = sp.Matrix(
        [
            [sp.diff(x**k, x, j).subs(x, end) for k in range(2 * alpha)]
            for end in [0, 1]
            for j in range(alpha)
        ]
    )
    basis = mon * trace.inv()
    res = [sp.expand((basis * trace[:, k])[0] - x**k) for k in range(2 * alpha)]
    return dict(
        alpha=alpha,
        max_degree=2 * alpha - 1,
        exact_polynomial_residuals=list(map(str, res)),
        passed=all(v == 0 for v in res),
    )


def balance(alpha):
    certificate = hermite_certificate(alpha)
    limit = np.array(certificate["balanced_G_limit"], dtype=float)
    L = np.linalg.cholesky(limit)
    rows = []
    S = np.eye(2 * alpha)
    for r in range(alpha):
        for j in range(r, alpha):
            S[alpha + r, j] = 1 / math.factorial(j - r)
    for z in [1e-3, 1e-4, 1e-5]:
        native = construct(alpha, z, dps=120)
        A = native["A"] + native["A_lo"]
        C = native["C"] + native["C_lo"]
        D = np.r_[z ** np.arange(alpha, 0, -1), np.ones(alpha)]
        W = C / D[None, :]
        G = W.T @ W
        scaled = solve_triangular(L, (G - limit), lower=True)
        scaled = solve_triangular(L, scaled.T, lower=True).T
        rows.append(
            dict(
                alpha=alpha,
                z=z,
                A_S_error=float(np.linalg.norm(A @ S - np.eye(2 * alpha))),
                balanced_relative_error=float(np.linalg.norm(scaled, 2)),
                minimum_G_eigenvalue=float(np.linalg.eigvalsh(G).min()),
                factor_congruence_relative_error=float(
                    np.linalg.norm((C @ A).T @ (C @ A) - (native["E"] + native["E_lo"]))
                    / np.linalg.norm(native["E"])
                ),
            )
        )
    assert all(
        x["A_S_error"] < 1e-12
        and x["factor_congruence_relative_error"] < 1e-12
        and x["minimum_G_eigenvalue"] > 0
        for x in rows
    )
    assert all(
        rows[i + 1]["balanced_relative_error"] < 0.2 * rows[i]["balanced_relative_error"]
        for i in range(2)
    )
    return rows


def code_map():
    cfg = yaml.safe_load((ROOT / "experiments.yaml").read_text())
    rows = []
    for scene in ["A", "B"]:
        graph, coef, prior, pts, loads, models, obs = scene_setup(cfg, scene)
        for name in [m for m in models if m.startswith("EM")]:
            m = models[name][0]
            ns = m.space.ns
            for e, (_, _, length) in enumerate(graph.edges):
                for end in [0, 1]:
                    idx = 2 * e + end
                    rows.append(
                        dict(
                            scene=scene,
                            method=name,
                            location="original_edge_end",
                            edge=e,
                            coordinate=end * length,
                            ordinary_to_inward_first_derivative_sign=1 if end == 0 else -1,
                            shared_value=True,
                            shared_higher_jets=False,
                            jet_ids=str(m.space.ids[e][ns * end].tolist()),
                            PDE_row=e * (ns + 1) + ns * end,
                            r_prime_row=m.nc + idx if m.closure_order >= 1 else "",
                            r_double_prime_row=m.nc + m.nd + idx
                            if m.closure_order >= 2
                            else "",
                            physical_vertex_row=m.nc + m.ne + graph.edges[e][end],
                            state_dofs=m.n,
                            closure_rows=m.ne,
                            code_symbol="forward.EMModel.physical; graph.JetSpace.__init__",
                        )
                    )
                rows.append(
                    dict(
                        scene=scene,
                        method=name,
                        location="artificial_nodes_j=1..ns-1",
                        edge=e,
                        coordinate=f"j*{length}/{ns}",
                        ordinary_to_inward_first_derivative_sign="same original coordinate on both sides",
                        shared_value=True,
                        shared_higher_jets=True,
                        jet_ids=f"space.ids[{e}][j,0:{m.space.alpha}]",
                        PDE_row=f"{e * (ns + 1)}+j",
                        r_prime_row="",
                        r_double_prime_row="",
                        physical_vertex_row="",
                        state_dofs=m.n,
                        closure_rows=m.ne,
                        code_symbol="graph.JetSpace.__init__; forward.EMModel.__init__",
                    )
                )
    path = Path("trace_indices.csv")
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return len(rows)


def main():
    rec = recurrence()
    poly = [polynomial(a) for a in [3, 4, 5]]
    balanced = [x for a in [3, 4, 5] for x in balance(a)]
    result = dict(
        passed=all(x["passed"] for x in rec + poly),
        variable_coefficient_source_recurrence=rec,
        flat_hermite_polynomial_reproduction=poly,
        native_factor_ordering_and_limit=balanced,
        code_map_rows=code_map(),
        scope="Finite exact identities and local factor consistency; the analytic statements and their hypotheses are provided in the associated paper.",
    )
    Path("trace_identities.json").write_text(json.dumps(result, indent=2) + "\n")
    print(
        json.dumps(
            {
                "passed": result["passed"],
                "recurrences": len(rec),
                "polynomial_orders": [3, 4, 5],
                "balanced_checks": len(balanced),
            }
        )
    )
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
