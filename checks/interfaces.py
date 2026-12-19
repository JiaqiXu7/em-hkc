"""One-sided derivatives at conductivity knots for the two fits in Section 6.5."""

import json
from fractions import Fraction

import mpmath as mp
import numpy as np
import yaml

from . import kirchhoff as c
from .intervals import LocalCertificate, dyadic, lower, upper

iv = mp.iv


def scalar(v):
    return dyadic(float(v))


def vector(x):
    return [scalar(v) for v in x]


def action(M, v):
    y = [iv.mpf(0) for i in range(M.shape[0])]
    for i, j in zip(*np.nonzero(M)):
        y[i] += scalar(M[i, j]) * v[j]
    return y


def norminf(x):
    return max(upper(abs(t)) for t in x)


def sym(B):
    t = upper(B)
    return iv.mpf([-t, t])


def coefficient(cert, physical):
    h = cert.h
    b = cert.T_inverse * iv.matrix([v * h ** (k % 4) for k, v in enumerate(physical)])
    N = 32
    v = cert.F[: N + 1, :] * b
    max_theta = (
        v[0]
        + sum(abs(v[k]) for k in range(1, N + 1))
        + sum(abs(x) for x in b) * cert.tail(0, N)
    )
    jets = []
    for end in (0, 1):
        jets.append(
            physical[4 * end : 4 * end + 4]
            + [
                (cert.fundamental_derivative(iv.mpf(end), r) * b)[0] / h**r
                for r in range(4, 8)
            ]
        )
    return jets, iv.exp(max_theta)


def physical_coefficients(left, right, a_max, L, xi, e, load, c0, beta, ku):
    # f and f' are exact analytic expressions with rational decimal constants.
    w = iv.pi / L
    if load == 0:
        t = w * xi + iv.mpf(2) * e / 5
        f = 3 + 5 * iv.sin(t) / 2 + 3 * iv.cos(2 * w * xi) / 2
        fp = 5 * w * iv.cos(t) / 2 - 3 * w * iv.sin(2 * w * xi)
    else:
        t = w * xi - iv.mpf(3) * e / 10
        f = -iv.mpf(11) / 5 + 3 * iv.cos(t) + 9 * iv.sin(2 * w * xi) / 5
        fp = -3 * w * iv.sin(t) + 18 * w * iv.cos(2 * w * xi) / 5
    h4, h5, h6 = [right[k] - left[k] for k in (4, 5, 6)]
    a = iv.exp(left[0])
    A = left[1]
    Ap = left[2]
    a1 = a * A
    a2 = a * (Ap + A * A)
    a4 = a * h4
    a5 = a * (h5 + 5 * A * h4)
    a6 = a * (h6 + 6 * A * h5 + 15 * (Ap + A**2) * h4)
    # |f| <= 7, c=1/2, beta=1, gamma>=0 and b=0 give |u|<=2.
    u = iv.mpf([-2, 2])
    u1 = sym((4 * a_max / L + 16 * L) / a)
    d = c0 + 3 * beta * u**2
    u2 = (c0 * u + beta * u**3 - f - a1 * u1) / a
    u3 = (d * u1 - fp - 2 * a1 * u2 - a2 * u1) / a
    U5 = -u1 * a4 / a
    U6 = -(5 * a1 * U5 + 5 * u2 * a4 + u1 * a5) / a
    U7 = (
        d * U5 - 6 * a1 * U6 - 15 * a2 * U5 - 15 * u3 * a4 - 6 * u2 * a5 - u1 * a6
    ) / a
    c2 = U5 / a
    c1 = -(U6 + 3 * A * U5) / a
    cz = (U7 + 2 * A * U6 + (3 * A**2 - 3 * Ap + d / a - 5 * ku**2) * U5) / a
    return [cz, c1, c2]


def enclose(base, source, scene):
    """Evaluate the first low-noise fit in A or the positive member in B."""
    c.setup()
    cfg = yaml.safe_load((base / "frozen_config.yaml").read_text())["exp4"]
    assert cfg["coefficient_order"] == 4 and cfg["coefficient_base_tau"] == 1
    assert (cfg["reaction_c"], cfg["reaction_beta"], cfg["state_tau"]) == (
        0.5,
        1.0,
        1.0,
    )
    assert cfg["prior"]["theta_mean"] == cfg["prior"]["eta_mean"] == 0
    spec = cfg["scenes"][scene]
    n = spec["coefficient_subdivisions"]
    ns = spec["state_subdivisions"]
    assert n == 8 and ns == {"A": 8, "B": 4}[scene]
    seed = "202601" if scene == "A" else "940001_signplus"
    f = (
        base
        / "data"
        / f"exp4{scene}_EM_alpha5_closed_fixed_R0_noise0.005_seed{seed}.npz"
    )
    with np.load(f, allow_pickle=False) as z:
        arrays = {
            k: z[k]
            for k in (
                "p_scaled",
                "parameter_scale",
                "gradient_white",
                "sigma",
                "prediction",
                "y",
                "S",
            )
        }
    with np.load(source / "prior_factor.npz", allow_pickle=False) as z:
        prior = z["R"]
    lam = scalar(json.loads((source / "frozen_prior.json").read_text())["theta_lambda"])
    p = vector(arrays["p_scaled"])
    scale = vector(arrays["parameter_scale"][:486])
    theta = [x * s for x, s in zip(p, scale)]
    g_f = action(prior.T, action(prior, p))
    g_white = action(prior.T, vector(arrays["gradient_white"]))
    noise = scalar(arrays["sigma"])
    ys = [
        (scalar(a) - scalar(b)) / noise**2
        for a, b in zip(arrays["prediction"], arrays["y"])
    ]
    ell = action(arrays["S"].T, ys)
    edges = cfg["graph"]["edges"]
    ids, dofs = c.graph_ids(edges, n, cfg["graph"]["n_vertices"], order=4)
    assert dofs == len(theta) == 486
    kappa = cfg["coefficient_kappa"]
    ku = scalar(cfg["state_kappa"])
    cm = [iv.mpf(0) for x in theta]
    jumps = {r: [] for r in range(4, 8)}
    hidden = []
    matching = []
    J = [[iv.mpf(0) for k in range(3)] for load in (0, 1)]
    a_max_list = []
    for e, (_, _, length) in enumerate(edges):
        h = length / n
        assert Fraction(h) * n == Fraction(length)
        cert = LocalCertificate(4, float(h), float(kappa), dps=150)
        E = cert.physical_energy()
        tr = []
        max_a = mp.mpf(0)
        for j in range(n):
            ix = ids[e][j] + ids[e][j + 1]
            pjet = [theta[i] for i in ix]
            t, amax = coefficient(cert, pjet)
            max_a = max(max_a, upper(amax))
            tr.append(t)
            v = E * iv.matrix(pjet)
            for index, w in zip(ix, v):
                cm[index] += w * lam
        a_max_list.append(max_a)
        for j in range(1, n):
            left = tr[j - 1][1]
            right = tr[j][0]
            on_state = j % (n // ns) == 0
            indices = ids[e][j]
            hidden.extend(indices[2:] if on_state else indices)
            T4, T5, T6, T7 = [right[k] - left[k] for k in range(4, 8)]
            nt = [
                T7 - 4 * scalar(kappa) ** 2 * T5,
                4 * scalar(kappa) ** 2 * T4 - T6,
                T5,
                -T4,
            ]
            for i, v in zip(indices, nt):
                delta = cm[i] - lam * v
                assert lower(delta) <= 0 <= upper(delta)
                matching.append(delta)
            for r, t in zip(range(4, 8), (T4, T5, T6, T7)):
                if r <= 5 or not on_state:
                    jumps[r].append(t)
            for load in (0, 1):
                cs = physical_coefficients(
                    left,
                    right,
                    dyadic(max_a),
                    scalar(length),
                    scalar(h) * j,
                    e,
                    load,
                    scalar(0.5),
                    scalar(1.0),
                    ku,
                )
                for k, cv in enumerate(cs):
                    if k > 0 or not on_state:
                        J[load][k] += abs(cv)
    assert len(hidden) == {"A": 196, "B": 308}[scene] and len(set(hidden)) == len(
        hidden
    )
    deltaQ = [v - s * w for v, s, w in zip(g_f, scale, cm)]
    mismatch = [g_white[i] - ell[i] - g_f[i] for i in range(486)]
    maxima = {
        "max_a_upper": max(a_max_list),
        "CM_traction_difference_upper": norminf(matching),
        "DeltaQp_scaled": norminf(deltaQ),
        "hidden_DeltaQp_physical": norminf(deltaQ[i] / scale[i] for i in hidden),
        "hidden_stored_sensitivity_likelihood_action_physical": norminf(
            ell[i] / scale[i] for i in hidden
        ),
        "hidden_transformed_stored_gradient_physical": norminf(
            g_white[i] / scale[i] for i in hidden
        ),
        "hidden_stored_gradient_reconstruction_discrepancy_physical": norminf(
            mismatch[i] / scale[i] for i in hidden
        ),
        "all_stored_gradient_reconstruction_discrepancy_scaled": norminf(mismatch),
        **{
            f"jump_theta_{k}" + ("_off_state" if k >= 6 else ""): norminf(v)
            for k, v in jumps.items()
            if v
        },
    }
    hmax = scalar(max(L / ns for _, _, L in edges))
    for load in (0, 1):
        budget = iv.mpf(0)
        for k in range(3):
            maxima[f"load_{load}_J{k}"] = upper(J[load][k])
            budget += hmax ** (5 - k) * iv.sqrt(hmax) * J[load][k]
        maxima[f"load_{load}_weighted_interface"] = upper(budget)
        maxima[f"load_{load}_weighted_interface_over_h6"] = upper(budget / hmax**6)
    return {
        "case": f.stem,
        "interval_backend": "mpmath.iv " + mp.__version__,
        "precision": 150,
        "upper_bounds": {k: c.up(dyadic(v)) for k, v in maxima.items()},
        "hidden_directions": len(hidden),
        "internal_interfaces": len(matching) // 4,
    }
