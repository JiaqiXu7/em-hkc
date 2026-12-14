"""Sparse index, derivative and algebra checks for the fixed prior experiments."""

import json
import os
import subprocess
import sys
from pathlib import Path

import mpmath as mp
import numpy as np
import scipy.sparse as sp

from .dd import DD, Operator
from .storage import ROOT, dump


def sparse_index_checks():
    rows = np.array([0, 1, 42949, 42950, 49999, 50002, 50002, 42950], dtype=np.int64)
    cols = np.array([50010, 4, 50009, 7, 40001, 50020, 3, 7], dtype=np.int64)
    data = np.array([1.0, -2.0, 3.0, 0.4, -0.7, 2.0, 1.0, 0.6])
    shape = (50003, 50021)
    high = sp.coo_matrix((data, (rows, cols)), shape=shape).tocsr()
    low = sp.coo_matrix((data * 2**-58, (rows, cols)), shape=shape).tocsr()
    checks = []
    for transpose in [False, True]:
        H = high.T.tocsr() if transpose else high
        L = low.T.tocsr() if transpose else low
        op = Operator(H, L)
        xh = np.linspace(-0.7, 0.9, H.shape[1])
        xl = np.sin(np.arange(H.shape[1])) * 1e-18
        actual = op.apply(DD(xh, xl))
        with mp.workdps(90):
            reference = {}
            cooh = H.tocoo()
            cool = L.tocoo()
            for matrix in [cooh, cool]:
                for r, c, v in zip(matrix.row, matrix.col, matrix.data):
                    reference[int(r)] = reference.get(int(r), mp.mpf(0)) + mp.mpf(float(v)) * (
                        mp.mpf(float(xh[c])) + mp.mpf(float(xl[c]))
                    )
            error = max(
                float(
                    abs(mp.mpf(float(actual.h[i])) + mp.mpf(float(actual.l[i])) - v)
                    / max(1, abs(v))
                )
                for i, v in reference.items()
            )
        checks.append(
            dict(
                shape=list(H.shape),
                transpose=transpose,
                COO_row_dtype=str(cooh.row.dtype),
                max_packed_key=int(
                    np.max(
                        cooh.row.astype(np.int64) * np.int64(H.shape[1])
                        + cooh.col.astype(np.int64)
                    )
                ),
                high_precision_action_relative_error=error,
            )
        )
    overflow = False
    try:
        Operator(
            sp.csr_matrix(
                (
                    np.array([1.0]),
                    np.array([0], dtype=np.int64),
                    np.array([0, 1, 1], dtype=np.int64),
                ),
                shape=(2, 2**62 + 1),
            )
        )
    except OverflowError:
        overflow = True
    # A square problem explicitly straddles 2^31 packed keys.
    H = sp.coo_matrix(
        ([1.0, -3.0, 0.5], ([49999, 48000, 0], [49999, 4, 13])), shape=(50000, 50000)
    ).tocsr()
    L = H * 2**-55
    x = np.linspace(0.2, 0.8, 50000)
    square = float(
        np.linalg.norm(Operator(H, L).apply(x).value() - (H @ x + L @ x))
        / np.linalg.norm(H @ x + L @ x)
    )
    return dict(
        passed=all(x["high_precision_action_relative_error"] < 1e-28 for x in checks)
        and square < 1e-14
        and overflow,
        cases=checks,
        square_action_relative_difference=square,
        int64_capacity_guard=overflow,
    )


def matrix_action_diagnostic(K, Kl, seed):
    K = K.tocsr()
    Kl = Kl.tocsr()
    pattern = (abs(K) + abs(Kl)).tocsr()
    pattern.sort_indices()
    n, m = pattern.shape
    count = np.diff(pattern.indptr)
    rows = np.repeat(np.arange(n, dtype=np.int64), count)
    keys = rows * np.int64(m) + pattern.indices.astype(np.int64)
    wrong = []
    overflows = []
    misplaced = []
    for M in [K, Kl]:
        coo = M.tocoo()
        mask = coo.data != 0
        lookup = coo.row[mask] * np.int32(m) + coo.col[mask]
        exact = coo.row[mask].astype(np.int64) * np.int64(m) + coo.col[mask].astype(np.int64)
        overflows.append(int(np.count_nonzero(lookup.astype(np.int64) != exact)))
        ix = np.searchsorted(keys, lookup)
        values = np.zeros(pattern.nnz)
        valid = ix < pattern.nnz
        values[ix[valid]] = coo.data[mask][valid]
        W = sp.csr_matrix(
            (values, pattern.indices.copy(), pattern.indptr.copy()), shape=K.shape
        )
        wrong.append(W)
        misplaced.append(int(np.count_nonzero((M - W).data)))
    rng = np.random.default_rng(seed)
    x = rng.standard_normal(n)
    reference = K @ x + Kl @ x
    new = Operator(K, Kl).apply(x).value()
    old = wrong[0] @ x + wrong[1] @ x
    return dict(
        shape=[n, m],
        COO_dtype=str(K.tocoo().row.dtype),
        max_packed_key=int(keys[-1]),
        overflow_high=overflows[0],
        overflow_low=overflows[1],
        misplaced_high=misplaced[0],
        misplaced_low=misplaced[1],
        old_action_relative_error=float(
            np.linalg.norm(old - reference) / np.linalg.norm(reference)
        ),
        new_action_relative_error=float(
            np.linalg.norm(new - reference) / np.linalg.norm(reference)
        ),
        probe_seed=seed,
    )


def validate_experiments(cfg, out):
    from .cases import Manufactured, graph_from
    from .consistency import forward_metric, validate
    from .forward import EMModel
    from .inverse import ReducedInverse
    from .observation import scene_setup, verify_inputs

    result = validate(cfg, out)
    datasets = verify_inputs(cfg)
    prior = scene_setup(cfg, "A")[2]
    result["prior_and_dense"]["prior"] = prior.info()
    index = sparse_index_checks()
    scaling = []
    c = cfg["exp2"]
    case = Manufactured(graph_from(c), c["cycle_flux"])
    for n in [256, 512]:
        model = EMModel(
            case.graph, n, alpha=5, kappa=c["state_kappa"], spectral=False, closure=True
        )
        sol = model.solve(case.f, a_fn=case.a, gamma=case.gamma)
        scaling.append(
            dict(
                n=n,
                metrics=sol.metrics,
                independent=model.independent_check(sol),
                operator_action=matrix_action_diagnostic(sol.K, sol.K_lo, 6000 + n),
                **forward_metric(model, sol, case, n),
            )
        )
    observations = []
    for d in datasets:
        a = d
        z = (
            np.random.default_rng(d["seed"]).standard_normal(104)
            if d["scene"] == "A"
            else d["sign"]
            * np.random.default_rng(
                np.random.SeedSequence([d["seed"], d["noise_index"]])
            ).standard_normal(112)
        )
        assert np.array_equal(a["standard_normal"], z)
        assert np.allclose(a["y"], a["clean"] + float(a["sigma"]) * z, rtol=5e-15, atol=1e-15)
        observations.append(dict(key=d["key"], passed=True))
    g, coef, prior, points, loads, models, obs = scene_setup(cfg, "B")
    a = next(d for d in datasets if d["scene"] == "B")
    checks = []
    for name in ["EM_alpha5_closed", "P1_FEM"]:
        ans = ReducedInverse(
            models[name], loads, obs[name], prior, float(a["sigma"]), a["y"], cfg["numerics"]
        ).fit()
        rng = np.random.default_rng(61209)
        direction = prior.physical(rng.standard_normal(prior.n))
        direction /= np.linalg.norm(direction)
        errors = []
        for step in [3e-4, 1e-4]:
            pred = []
            for sign in [1, -1]:
                pred.append(
                    np.concatenate(
                        [
                            H
                            @ m.solve(
                                f,
                                p=ans["p"] + sign * step * direction,
                                initial=s,
                                ctol=1e-12,
                                stol=2e-10,
                            ).x
                            for m, H, f, s in zip(models[name], obs[name], loads, ans["states"])
                        ]
                    )
                )
            errors.append(
                float(
                    np.linalg.norm((pred[0] - pred[1]) / (2 * step) - ans["S"] @ direction)
                    / np.linalg.norm(ans["S"] @ direction)
                )
            )
        row = dict(
            method=name,
            MAP_status=ans["status"],
            gradient=ans["gradient_scaled"],
            sensitivity_errors=errors,
        )
        if name == "P1_FEM":
            from .fem import FEMModel

            fine = FEMModel(
                g,
                4,
                c=cfg["exp4"]["reaction_c"],
                beta=cfg["exp4"]["reaction_beta"],
                coefficient=coef,
                unknown_vertices=cfg["exp4"]["unknown_robin_vertices"],
                qorder=16,
            )
            s = fine.solve(loads[0], p=ans["p"], ctol=1e-12)
            row["Gauss8_vs16_state_difference"] = float(
                np.linalg.norm(s.x - ans["states"][0].x) / np.linalg.norm(s.x)
            )
        checks.append(row)
    algebra, theory = check_algebra(out)
    result["joint_inversion"] = dict(
        observation_count=len(datasets),
        observations_checked=observations,
        index=index,
        cold_scaling=scaling,
        B_checks=checks,
        symbolic_passed=algebra["all_checks_passed"] and theory["passed"],
        frozen_prior_id=prior.prior_id,
    )
    result["passed"] = bool(
        result["passed"]
        and index["passed"]
        and all(
            s["metrics"]["status"] == "success"
            and s["metrics"]["iterations"] > 0
            and s["independent"]["independent_stationarity"] < 1e-9
            for s in scaling
        )
        and all(
            x["MAP_status"] == "success"
            and max(x["sensitivity_errors"]) < 2e-5
            and x.get("Gauss8_vs16_state_difference", 0) < 1e-8
            for x in checks
        )
        and result["joint_inversion"]["symbolic_passed"]
    )
    result["validated"] = result["passed"]
    dump(Path(out) / "validation.json", result)
    return result


def check_algebra(out):
    """Write symbolic checks to the run directory, keeping the checkout read-only."""
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    for name in ["hermite", "source_closure", "trace_identities"]:
        with (out / (name + ".log")).open("w") as log:
            subprocess.run(
                [sys.executable, "-m", f"checks.{name}"],
                env={
                    **os.environ,
                    "PYTHONPATH": str(ROOT) + os.pathsep + os.environ.get("PYTHONPATH", ""),
                },
                cwd=out,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
            )
    return (
        json.loads((out / "hermite.json").read_text()),
        json.loads((out / "trace_identities.json").read_text()),
    )
