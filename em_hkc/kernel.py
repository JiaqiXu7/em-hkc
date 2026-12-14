"""Local Hermite energies, covariance references and continuous reconstruction."""

import json
from fractions import Fraction
from functools import lru_cache
from math import comb, factorial
from pathlib import Path

import mpmath as mp
import numpy as np

from .basis import basis_mp
from .dd import DD, split_mp

CALLS = []
ASSET = Path(__file__).resolve().parents[1] / "data/kernel.npz"


@lru_cache(None)
def matern_coefficients(alpha):
    # Green function of (k^2-D^2)^alpha, obtained by differentiating rho_1 in k.
    return tuple(
        Fraction(
            factorial(2 * alpha - 2 - j) * 2**j,
            factorial(j)
            * factorial(alpha - 1 - j)
            * factorial(alpha - 1)
            * 2 ** (2 * alpha - 1),
        )
        for j in range(alpha)
    )


@lru_cache(None)
def boundary_coefficients(alpha):
    # Half-line minimizer exp(-s)*sum c_j s^j, with c_j=sum b_r/[r!(j-r)!].
    M = [
        [
            Fraction(1, factorial(r) * factorial(j - r)) if j >= r else Fraction(0)
            for r in range(alpha)
        ]
        for j in range(alpha)
    ]
    H = [[Fraction(0) for _ in range(alpha)] for _ in range(alpha)]
    for r in range(alpha + 1):
        P = [
            [
                sum(
                    (
                        Fraction(comb(r, k) * (-1) ** (r - k) * factorial(n + k), factorial(n))
                        * M[n + k][j]
                        for k in range(r + 1)
                        if n + k < alpha
                    ),
                    Fraction(0),
                )
                for j in range(alpha)
            ]
            for n in range(alpha)
        ]
        for i in range(alpha):
            for j in range(alpha):
                H[i][j] += comb(alpha, r) * sum(
                    (
                        P[n][i] * P[m][j] * Fraction(factorial(n + m), 2 ** (n + m + 1))
                        for n in range(alpha)
                        for m in range(alpha)
                    ),
                    Fraction(0),
                )
    return tuple(
        tuple(H[i][j] if (i + j) % 2 else Fraction(0) for j in range(alpha))
        for i in range(alpha)
    )


def flux_J(alpha, k=1.0, mp_backend=False):
    m = 2 * alpha
    J = mp.matrix(m) if mp_backend else np.zeros((m, m))
    coef = boundary_coefficients(alpha)
    for i in range(alpha):
        for j in range(alpha):
            c = coef[i][j]
            v = (mp.mpf(c.numerator) / c.denominator if mp_backend else float(c)) * k ** (
                2 * alpha - 1 - i - j
            )
            J[i, j] = v
            J[alpha + i, alpha + j] = -v
    return J


def covariance_reference(alpha, h, k=1.0, dps=120, naive=False):
    with mp.workdps(dps):
        cast = float if naive else lambda v: mp.mpf(float(v))
        kk = cast(k)
        hh = cast(h)
        poly = [cast(c.numerator) / cast(c.denominator) for c in matern_coefficients(alpha)]
        ders = []
        for _ in range(2 * alpha):
            ders.append(poly)
            poly = [
                (i + 1) * poly[i + 1] - poly[i] if i + 1 < len(poly) else -poly[i]
                for i in range(len(poly))
            ]
        exp = np.exp if naive else mp.exp

        def rho(d, s):
            return (
                kk ** (d + 1 - 2 * alpha)
                * exp(-kk * s)
                * sum(v * (kk * s) ** i for i, v in enumerate(ders[d]))
            )

        R = np.zeros((alpha, alpha)) if naive else mp.matrix(alpha)
        Sig = np.zeros((2 * alpha, 2 * alpha)) if naive else mp.matrix(2 * alpha)
        for i in range(alpha):
            for j in range(alpha):
                R[i, j] = (-1) ** j * rho(i + j, 0) if (i + j) % 2 == 0 else 0
                Sig[i, j] = Sig[alpha + i, alpha + j] = R[i, j]
                Sig[i, alpha + j] = (-1) ** i * rho(i + j, hh)
                Sig[alpha + i, j] = (-1) ** j * rho(i + j, hh)
        if naive:
            Qt = np.linalg.inv(Sig) - 0.5 * np.kron(np.eye(2), np.linalg.inv(R))
            return Qt + flux_J(alpha, kk), Qt
        Q = Sig**-1
        Ri = R**-1
        for i in range(alpha):
            for j in range(alpha):
                Q[i, j] -= Ri[i, j] / 2
                Q[alpha + i, alpha + j] -= Ri[i, j] / 2
        return Q + flux_J(alpha, kk, True), Q


def key(alpha, z):
    return f"a{alpha}_" + float(z).hex().replace(".", "d").replace("+", "p").replace("-", "m")


def construct(alpha, z, dps=120, tail_target=1e-38):
    with mp.workdps(dps):
        C, E = basis_mp(alpha, mp.mpf(float(z)), dps)
        m = 2 * alpha
        S = mp.eye(m)
        for r in range(alpha):
            for j in range(r, alpha):
                S[alpha + r, j] = mp.mpf(1) / factorial(j - r)
        A = S**-1
        zz = mp.mpf(float(z))
        D = [zz ** (alpha - j) for j in range(alpha)] + [mp.mpf(1)] * alpha
        ES = S.T * E * S
        G = mp.matrix([[ES[i, j] / D[i] / D[j] for j in range(m)] for i in range(m)])
        W = mp.cholesky(G).T
        R = W * mp.diag(D)
        Ceta = C * S
        # Bound the omitted Taylor tail and derivatives through alpha on [0,1].
        tail = [mp.mpf(0)] * (Ceta.rows + 1)
        for n in range(Ceta.rows - 1, -1, -1):
            weight = (
                mp.factorial(n) / mp.factorial(n - alpha) if n >= alpha else mp.factorial(n)
            )
            tail[n] = tail[n + 1] + weight * sum(abs(Ceta[n, j]) for j in range(m))
        keep = next(
            (n for n in range(2 * alpha, Ceta.rows) if tail[n + 1] < mp.mpf(str(tail_target))),
            Ceta.rows - 1,
        )
        Ct = Ceta[: keep + 1, :]
        ah, al = split_mp(A)
        rh, rl = split_mp(R)
        ch, cl = split_mp(Ct)
        eh, el = split_mp(E)
        return dict(
            A=ah,
            A_lo=al,
            C=rh,
            C_lo=rl,
            recovery=ch,
            recovery_lo=cl,
            E=eh,
            E_lo=el,
            degree=np.array(keep),
            tail_bound=np.array(float(tail[keep + 1])),
            dps=np.array(dps),
        )


@lru_cache(1)
def assets():
    with np.load(ASSET) as a:
        data = {k: a[k] for k in a.files}
    return data, json.loads(ASSET.with_suffix(".json").read_text())


@lru_cache(1024)
def local(alpha, z):
    if alpha not in (2, 3, 4, 5):
        raise ValueError(alpha)
    data, meta = assets()
    tag = key(alpha, z)
    if tag + "_A" in data:
        result = {
            name: data[tag + "_" + name]
            for name in [
                "A",
                "A_lo",
                "C",
                "C_lo",
                "recovery",
                "recovery_lo",
                "E",
                "E_lo",
                "degree",
                "tail_bound",
                "dps",
            ]
        }
        backend = "native_asset_dd"
    else:
        result = construct(alpha, z)
        backend = "explicit_mp_local_fallback"
    CALLS.append(
        dict(
            alpha=alpha,
            z=float(z),
            backend=backend,
            precision=int(result["dps"]),
            retained_degree=int(result["degree"]),
            tail_bound=float(result["tail_bound"]),
        )
    )
    return result


def local_action(alpha, z, b):
    o = local(alpha, float(z))
    b = DD.wrap(b)
    eta = matvec(o["A"], o["A_lo"], b)
    return matvec(o["C"], o["C_lo"], eta)


def matvec(M, L, x):
    x = DD.wrap(x)
    out = DD(np.zeros(M.shape[0]))
    for j in range(M.shape[1]):
        out = out + DD(M[:, j], L[:, j]) * x[j]
    return out


def reconstruction(alpha, h, kappa, t, derivative=0):
    o = local(alpha, float(kappa * h))
    tt = DD.wrap(t)
    if tt.h.ndim == 0:
        tt = DD(tt.h[None], tt.l[None])
    x = tt / float(h)
    flip = x.h > 0.5
    reflected = 1.0 - x
    x = DD(np.where(flip, reflected.h, x.h), np.where(flip, reflected.l, x.l))
    a = alpha
    d = derivative
    poly = DD(np.zeros((len(x.h), 2 * a)))
    for n in range(len(o["recovery"]) - 1, d - 1, -1):
        poly = poly * x[:, None] + DD(o["recovery"][n], o["recovery_lo"][n]) * (
            factorial(n) // factorial(n - d)
        )
    value = DD(np.zeros((len(x.h), 2 * a)))
    for j in range(2 * a):
        value = value + DD(o["A"][j], o["A_lo"][j]) * poly[:, j : j + 1]
    perm = np.r_[np.arange(a, 2 * a), np.arange(a)]
    sign = (-1.0) ** d * np.tile((-1.0) ** np.arange(a), 2)
    value.h[flip] = value.h[flip][:, perm] * sign
    value.l[flip] = value.l[flip][:, perm] * sign
    value = value * (np.tile(h ** np.arange(a), 2) / h**d)
    if d < a:
        for end in [0, 1]:
            mask = (tt.h == end * h) & (tt.l == 0)
            value.h[mask] = 0
            value.l[mask] = 0
            value.h[mask, end * a + d] = 1
    return value.h, value.l
