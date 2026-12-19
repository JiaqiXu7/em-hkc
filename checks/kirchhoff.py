"""Broken H² and H¹ errors of the Kirchhoff solution and its flux (Table 4)."""

from fractions import Fraction
from math import factorial

import mpmath as mp
import numpy as np
import yaml

from .intervals import (
    LocalCertificate,
    dyadic,
    exact_binary,
    global_dual_witness,
    lower,
    midpoint,
    upper,
)

N = 32  # Taylor degree for the continuous error integrals
iv = mp.iv


def setup():
    mp.mp.dps = 180
    iv.dps = 150


def encode(lo, hi):
    if not (mp.isfinite(lo) and mp.isfinite(hi) and lo <= hi):
        raise ArithmeticError("invalid interval")
    return {
        "display": [mp.nstr(lo, 22), mp.nstr(hi, 22)],
        "exact_binary": [exact_binary(lo), exact_binary(hi)],
    }


def enc(a):
    return encode(lower(a), upper(a))


def up(a):
    return encode(mp.mpf(0), upper(a))


def l2(vals):
    return iv.sqrt(sum((x**2 for x in vals), iv.mpf(0)))


def graph_ids(edges, n, nv, order=5):
    ids = []
    k = nv
    for v, w, L in edges:
        row = []
        for j in range(n + 1):
            if j in (0, n):
                row.append([v if j == 0 else w] + list(range(k, k + order - 1)))
                k += order - 1
            else:
                row.append(list(range(k, k + order)))
                k += order
        ids.append(row)
    return ids, k


def trial_vector(blocks, gradient, nv):
    """Eliminate edge interiors first to construct the trial vector in Proposition A.6."""
    n = len(gradient)
    order = list(range(nv, n)) + list(range(nv))
    perm = {k: i for i, k in enumerate(order)}
    A = [{} for _ in range(n)]
    b = [midpoint(gradient[k]) for k in order]
    for indices, E, cert in blocks:
        for i, u in enumerate(indices):
            ku = perm[u]
            for j, v in enumerate(indices):
                kv = perm[v]
                if ku <= kv:
                    A[ku][kv] = A[ku].get(kv, 0) + midpoint(E[i, j])
    for i, row in enumerate(A):
        pivot = row[i]
        if pivot <= 0:
            raise ArithmeticError("Increase point precision for witness")
        rest = sorted(k for k in row if k > i)
        for a, j in enumerate(rest):
            m = row[j] / pivot
            b[j] -= m * b[i]
            for k in rest[a:]:
                A[j][k] = A[j].get(k, 0) - m * row[k]
    x = [mp.mpf(0) for _ in range(n)]
    for i in reversed(range(n)):
        x[i] = (b[i] - sum(c * x[k] for k, c in A[i].items() if k > i)) / A[i][i]
    return [dyadic(x[perm[i]]) for i in range(n)]


def riesz_bounds(blocks, gradient, nv):
    y = trial_vector(blocks, gradient, nv)
    residual = gradient.copy()
    energy = iv.mpf(0)
    for indices, E, cert in blocks:
        v = iv.matrix([y[i] for i in indices])
        Ev = E * v
        energy += (v.T * Ev)[0]
        for k, i in enumerate(indices):
            residual[i] -= Ev[k]
    if lower(energy) <= 0:
        raise ArithmeticError("Inconclusive witness")
    norm = iv.sqrt(energy)
    rem = global_dual_witness(
        [c for ix, E, c in blocks], [ix for ix, E, c in blocks], residual
    )
    return {
        "epsilon_K": encode(
            max(mp.mpf(0), lower(norm - dyadic(rem))), upper(norm + dyadic(rem))
        ),
        "witness_energy_norm": enc(norm),
        "remainder_dual_upper": up(dyadic(rem)),
    }


def harmonic(L, b, n, j):
    # Real pi and exact rational 3/10 as in the displayed manufactured state.
    w = 2 * iv.pi / L
    amp = iv.mpf(3) / 10
    constant = 1 + 1 / (2 * w * w) + 3 * amp / 8
    A1 = -1 / (2 * w * w) - amp / 2
    A2 = amp / 8
    B1 = 4 * b / (3 * w)
    B2 = -b / (6 * w)
    # Each tuple is (frequency, phase coefficients for r mod 4, amplitude bound).
    terms = []
    for k, A, B in [(1, A1, B1), (2, A2, B2)]:
        phi = 2 * iv.pi * (j * k) / n
        C, S = iv.cos(phi), iv.sin(phi)
        u = A * C + B * S
        v = -A * S + B * C
        terms.append((w * k, [u, v, -u, -v], abs(A) + abs(B)))
    deriv = [constant + sum(t[1][0] for t in terms)]
    for r in range(1, N + 1):
        deriv.append(sum(t[0] ** r * t[1][r % 4] for t in terms))
    M = sum(t[0] ** (N + 1) * t[2] for t in terms)
    return deriv, M


def poly_integral_square(coeff):
    """Integrate the squared polynomial on [0,1] using its monomial coefficients."""
    return sum(
        (
            x
            * (
                x / (2 * i + 1)
                + 2 * sum((coeff[j] / (i + j + 1) for j in range(i)), iv.mpf(0))
            )
            for i, x in enumerate(coeff)
        ),
        iv.mpf(0),
    )


def continuum_cell(cert, physical, g, M):
    h = cert.h
    beta = cert.T_inverse * iv.matrix(
        [v * h ** (k % 5) for k, v in enumerate(physical)]
    )
    c = cert.F[: N + 1, :] * beta
    amp = sum(abs(x) for x in beta)
    delta = [c[k] - g[k] * h**k / factorial(k) for k in range(N + 1)]
    out = []
    for r in (0, 1, 2):
        coeff = [
            delta[k] * (factorial(k) // factorial(k - r)) / h**r
            for k in range(r, N + 1)
        ]
        tail = amp * cert.tail(r, N) / h**r + M * h ** (N + 1 - r) / factorial(
            N + 1 - r
        )
        local = iv.sqrt(poly_integral_square(coeff))
        # For this test each cell norm exceeds the analytic truncation radius.
        if lower(local - tail) <= 0:
            raise ArithmeticError("Increase Taylor degree for separated lower bound")
        out.append(h * (local + iv.mpf([-upper(tail), upper(tail)])) ** 2)
    return out


def reference_norms(L, b):
    w = 2 * iv.pi / L
    amp = iv.mpf(3) / 10
    C = 1 + 1 / (2 * w * w) + 3 * amp / 8
    A1 = -1 / (2 * w * w) - amp / 2
    A2 = amp / 8
    B1 = 4 * b / (3 * w)
    B2 = -b / (6 * w)
    return [
        L
        * (
            (C * C if r == 0 else 0)
            + (w ** (2 * r) * (A1**2 + B1**2) + (2 * w) ** (2 * r) * (A2**2 + B2**2))
            / 2
        )
        for r in (0, 1, 2)
    ]


def row_map(u, k):
    v, d, dd, t, f = u[:5]
    if k == 0:
        return -dd + v + v**3, [1 + 3 * v**2, 0, -1, 0, 0]
    if k == 1:
        return -t + (1 + 3 * v**2) * d, [6 * v * d, 1 + 3 * v**2, 0, -1, 0]
    return -f + (1 + 3 * v**2) * dd + 6 * v * d * d, [
        6 * (v * dd + d**2),
        12 * v * d,
        1 + 3 * v**2,
        0,
        -1,
    ]


def certify(base, n):
    """Enclose the continuous errors for n intervals on each of the seven edges."""
    setup()
    cfg = yaml.safe_load((base / "frozen_config.yaml").read_text())["exp3"]
    f = base / "data" / f"exp3a_EM_alpha5_closed_n{n}.npz"
    with np.load(f, allow_pickle=False) as z:
        arr = {
            k: z[k]
            for k in (
                "state_order",
                "subdivisions",
                "state_scale",
                "x",
                "x_lo",
                "lambda",
                "lam_lo",
                "kappa",
            )
        }
    assert int(arr["state_order"]) == 5 and int(arr["subdivisions"]) == n
    assert cfg["reaction_c"] == cfg["reaction_beta"] == cfg["state_tau"] == 1
    assert cfg["case_a"]["conductivity"] == "constant_one" and not any(
        cfg["case_a"]["robin_gamma"]
    )
    edges = cfg["graph"]["edges"]
    nv = cfg["graph"]["n_vertices"]
    flux = cfg["case_a"]["cycle_flux"]
    for v in range(nv):
        assert (
            sum(
                (int(i == v) - int(k == v)) * Fraction(x)
                for (i, k, L), x in zip(edges, flux)
            )
            == 0
        )
    ids, dof = graph_ids(edges, n, nv)
    jet = [
        dyadic(float(s)) * (dyadic(float(h)) + dyadic(float(l)))
        for s, h, l in zip(arr["state_scale"], arr["x"], arr["x_lo"])
    ]
    assert len(jet) == dof
    # Undo the row scaling and the common energy factor in the forward solve.
    hbar = float(np.mean([length / n for _, _, length in edges]))
    qscale = hbar**9
    nc = len(edges) * (n + 1)
    nd = 2 * len(edges)
    rs = [hbar**2] * nc + [hbar**3] * nd + [hbar**4] * nd + [hbar] * nv
    lam = [
        (dyadic(float(h)) + dyadic(float(l))) * dyadic(float(s)) / dyadic(qscale)
        for h, l, s in zip(arr["lambda"], arr["lam_lo"], rs)
    ]
    assert len(lam) == len(rs)
    gradient = [iv.mpf(0) for _ in jet]
    residual = [[] for _ in range(3)]
    vb = [iv.mpf(0) for _ in range(nv)]
    err2 = [iv.mpf(0) for _ in range(3)]
    ref2 = [iv.mpf(0) for _ in range(3)]
    K = dyadic(float(arr["kappa"]))
    assert lower(K) == upper(K) == 1.5
    blocks = []
    row0 = nc + 2 * nd
    for e, (left, right, length) in enumerate(edges):
        h = float(length) / n
        assert Fraction(h) * n == Fraction(length)
        c = LocalCertificate(5, h, 1.5, dps=150)
        E = c.physical_energy()
        b = dyadic(float(flux[e]))
        L = dyadic(float(length))
        norms = reference_norms(L, b)
        ref2 = [x + y for x, y in zip(ref2, norms)]
        for j in range(n + 1):
            ix = ids[e][j]
            truth, M = harmonic(L, b, n, j)
            for k in [0, 1, 2] if j in (0, n) else [0]:
                idx = (
                    e * (n + 1) + j
                    if k == 0
                    else nc + (k - 1) * nd + 2 * e + int(j == n)
                )
                val, jac = row_map([jet[i] for i in ix], k)
                target = row_map(truth, k)[0]
                residual[k].append(val - target)
                for i, d in zip(ix, jac):
                    gradient[i] += d * lam[idx]
            if j in (0, n):
                v = left if j == 0 else right
                sign = 1 if j == 0 else -1
                vb[v] += sign * jet[ix[1]]
                gradient[ix[1]] += sign * lam[row0 + v]
            if j == n:
                continue
            indices = ix + ids[e][j + 1]
            blocks.append((indices, E, c))
            p = [jet[i] for i in indices]
            v = E * iv.matrix(p)
            for k, i in enumerate(indices):
                gradient[i] += v[k]
            sq = continuum_cell(c, p, truth, M)
            err2 = [x + y for x, y in zip(err2, sq)]
    witness = riesz_bounds(blocks, gradient, nv)
    hmax = dyadic(max(float(length) / n for _, _, length in edges))
    d = iv.sqrt(
        sum((hmax ** (1 + 2 * k) * l2(residual[k]) ** 2 for k in range(3)), iv.mpf(0))
    )
    eps = iv.mpf(
        [
            mp.mpf((-1 if u["sign"] else 1) * int(u["mantissa"]))
            * mp.mpf(2) ** u["exponent"]
            for u in witness["epsilon_K"]["exact_binary"]
        ]
    )
    budget = hmax**6 + d + hmax**3 * eps + l2(vb)
    result = {
        "experiment": f.stem,
        "run": base.name,
        "target": "Minimum-energy extension of the stored two-part Hermite jets",
        "interval_backend": "mpmath.iv " + mp.__version__,
        "precision": 150,
        "Taylor_degree": N,
        "row_scales_binary64_hex": [
            float(x).hex() for x in (hbar**2, hbar**3, hbar**4, hbar, qscale)
        ],
        **witness,
        "epsilon_rep": 0,
        "row_norms": [enc(l2(x)) for x in residual],
        "physical_weighted_trace": enc(d),
        "vertex_2_norm": enc(l2(vb)),
        "raw_inexact_bracket_before_unknown_constant": enc(budget),
        "hmax": enc(hmax),
        "hmax_cubed_epsilonK": enc(hmax**3 * eps),
        "hmax_sixth": enc(hmax**6),
        "relative_L2_state": enc(iv.sqrt(err2[0] / ref2[0])),
        "relative_L2_flux": enc(iv.sqrt(err2[1] / ref2[1])),
        "absolute_H2_state": enc(iv.sqrt(sum(err2))),
        "absolute_H1_flux": enc(iv.sqrt(sum(err2[1:]))),
        "absolute_L2_derivative_errors": [enc(iv.sqrt(z)) for z in err2],
        "truth_L2_derivative_norms": [enc(iv.sqrt(z)) for z in ref2],
    }
    return result
