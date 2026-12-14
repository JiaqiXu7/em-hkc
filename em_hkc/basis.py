"""High-precision basis and endpoint energy for an interval of unit length."""

from math import comb

import mpmath as mp


def _deriv(C, r, x):
    return mp.matrix(
        [
            [
                mp.fsum(
                    C[n, j] * mp.factorial(n) / mp.factorial(n - r) * x ** (n - r)
                    for n in range(r, C.rows)
                )
                for j in range(C.cols)
            ]
        ]
    )


def basis_mp(alpha, z, dps=65):
    with mp.workdps(dps):
        z = mp.mpf(str(z))
        m = 2 * alpha
        # A generous analytic-series tail for z<=10, checked independently.
        degree = max(56, int(2 * float(abs(z)) + dps * 1.5))
        F = mp.matrix(degree + 1, m)
        for j in range(m):
            F[j, j] = 1
        for n in range(degree + 1 - m):
            for j in range(m):
                F[n + m, j] = mp.fsum(
                    (-1) ** (alpha + r + 1)
                    * comb(alpha, r)
                    * z ** (2 * (alpha - r))
                    * mp.factorial(n + 2 * r)
                    / mp.factorial(n + m)
                    * F[n + 2 * r, j]
                    for r in range(alpha)
                )
        T = mp.matrix(m, m)
        for end in range(2):
            for r in range(alpha):
                v = _deriv(F, r, mp.mpf(end))
                for j in range(m):
                    T[end * alpha + r, j] = v[j]
        C = F * T**-1
        # Green identity: the interior integral cancels by the Euler equation.
        E = mp.matrix(m, m)
        for r in range(1, alpha + 1):
            weight = comb(alpha, r) * z ** (2 * (alpha - r))
            for j in range(r):
                for end, sign in [(0, -1), (1, 1)]:
                    left = _deriv(C, r + j, mp.mpf(end))
                    right = _deriv(C, r - 1 - j, mp.mpf(end))
                    E += sign * (-1) ** j * weight * (left.T * right)
        return C, (E + E.T) / 2
