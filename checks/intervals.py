"""Interval arithmetic for the local Hermite boundary problem in Appendix A."""

from math import ceil, comb, factorial

import mpmath as mp


def dyadic(value):
    """An interval containing the exact binary value, without decimal recoding."""
    if isinstance(value, int):
        return mp.iv.mpf(value)
    if isinstance(value, float):
        n, d = value.as_integer_ratio()
        return mp.iv.mpf(n) / d
    if isinstance(value, mp.mpf):
        sign, man, exp, _ = value._mpf_
        a = mp.iv.mpf(-man if sign else man)
        return a * (mp.iv.mpf(2) ** exp)
    if hasattr(value, "_mpi_"):
        return value
    raise TypeError("Use int, float, mp.mpf or interval, with explicit real semantics")


def lower(a):
    return mp.mpf(a._mpi_[0])


def upper(a):
    return mp.mpf(a._mpi_[1])


def midpoint(a):
    return (lower(a) + upper(a)) / 2


def exact_binary(value):
    """Binary interval endpoint: (-1)^sign * int(mantissa) * 2^exponent."""
    value = mp.mpf(value)
    if not mp.isfinite(value):
        raise ValueError("Expected a finite endpoint")
    sign, man, exponent, bits = value._mpf_
    return {
        "sign": int(sign),
        "mantissa": str(man),
        "exponent": int(exponent),
        "significant_bits": int(bits),
    }


def centered_interval(center, radius):
    return dyadic(center) + mp.iv.mpf([-radius, radius])


def norm_inf_upper(M):
    return max(
        (
            upper(sum((abs(M[i, j]) for j in range(M.cols)), mp.iv.mpf(0)))
            for i in range(M.rows)
        ),
        default=mp.mpf(0),
    )


def point_matrix(M):
    return mp.matrix(
        [[midpoint(M[i, j]) for j in range(M.cols)] for i in range(M.rows)]
    )


def interval_point_matrix(M):
    return mp.iv.matrix(
        [[dyadic(M[i, j]) for j in range(M.cols)] for i in range(M.rows)]
    )


def verified_inverse(M):
    """Use the residual of a point inverse in the Neumann bound."""
    Y = interval_point_matrix(point_matrix(M) ** -1)
    defect = mp.iv.eye(M.rows) - Y * M
    eta = norm_inf_upper(defect)
    if eta >= 1:
        raise ArithmeticError(
            "Endpoint inverse enclosure failed: increase interval precision"
        )
    radius = upper(dyadic(eta) / (1 - dyadic(eta)) * dyadic(norm_inf_upper(Y)))
    enclosure = mp.iv.matrix(
        [
            [Y[i, j] + mp.iv.mpf([-radius, radius]) for j in range(Y.cols)]
            for i in range(Y.rows)
        ]
    )
    return enclosure, eta


def upper_triangular_solve(R, b, transpose=False):
    n = R.rows
    x = mp.iv.matrix(n, b.cols)
    indices = range(n) if transpose else range(n - 1, -1, -1)
    for i in indices:
        if lower(R[i, i]) <= 0:
            raise ArithmeticError(
                "The chosen triangular witness must have positive diagonal"
            )
        for k in range(b.cols):
            js = range(i) if transpose else range(i + 1, n)
            total = sum(
                ((R[j, i] if transpose else R[i, j]) * x[j, k] for j in js),
                mp.iv.mpf(0),
            )
            x[i, k] = (b[i, k] - total) / R[i, i]
    return x


class LocalCertificate:
    """Certify the exact local BVP at z=kappa*h, with 2*alpha <= 10."""

    def __init__(self, alpha, h, kappa, dps=120, tau=1.0):
        if alpha not in (2, 3, 4, 5):
            raise ValueError("The stated companion-norm bound is for alpha <= 5")
        mp.mp.dps = dps + 30
        mp.iv.dps = dps
        self.alpha = alpha
        self.size = 2 * alpha
        self.h = dyadic(h)
        self.kappa = dyadic(kappa)
        self.tau = dyadic(tau)
        self.z = self.h * self.kappa
        if lower(self.h) <= 0 or lower(self.z) <= 0 or lower(self.tau) <= 0:
            raise ValueError("Positive h, kappa, tau required")
        self.beta = max(1, ceil(3 * upper(abs(self.z))))
        self.rmax = self.size - 1
        self.degree = max(2 * alpha, self.beta + 20)
        target = mp.mpf(10) ** (-(dps - 30))
        while upper(self.tail(self.rmax, self.degree)) > target:
            self.degree += 1
        N = self.degree
        m = self.size
        F = mp.iv.matrix(N + 1, m)
        for j in range(m):
            F[j, j] = 1
        for n in range(N + 1 - m):
            for j in range(m):
                F[n + m, j] = sum(
                    (
                        (-1) ** (alpha + r + 1)
                        * comb(alpha, r)
                        * self.z ** (2 * (alpha - r))
                        * mp.iv.mpf(factorial(n + 2 * r))
                        / factorial(n + m)
                        * F[n + 2 * r, j]
                        for r in range(alpha)
                    ),
                    mp.iv.mpf(0),
                )
        self.F = F
        M = mp.iv.matrix(m, m)
        for r in range(alpha):
            M[r, r] = factorial(r)
            row = self.fundamental_derivative(mp.iv.mpf(1), r)
            for j in range(m):
                M[alpha + r, j] = row[0, j]
        self.T_inverse, self.endpoint_inverse_defect = verified_inverse(M)
        self.endpoint_matrix = M
        deriv = {}
        for endpoint in (0, 1):
            for r in range(alpha, 2 * alpha):
                deriv[endpoint, r] = (
                    self.fundamental_derivative(mp.iv.mpf(endpoint), r) * self.T_inverse
                )
        E = mp.iv.matrix(m, m)
        for r in range(1, alpha + 1):
            weight = comb(alpha, r) * self.z ** (2 * (alpha - r))
            for j in range(r):
                for endpoint, sign in ((0, -1), (1, 1)):
                    # Lower endpoint jets are exactly the cardinal row.
                    hi = deriv.get((endpoint, r + j))
                    if hi is None:
                        hi = mp.iv.matrix(1, m)
                        hi[0, endpoint * alpha + r + j] = 1
                    col = endpoint * alpha + r - 1 - j
                    for i in range(m):
                        E[i, col] += sign * (-1) ** j * weight * hi[0, i]
        self.E = (E + E.T) / 2
        S = mp.iv.eye(m)
        for r in range(alpha):
            for j in range(r, alpha):
                S[alpha + r, j] = mp.iv.mpf(1) / factorial(j - r)
        self.S = S
        Dinv = mp.iv.eye(m)
        for j in range(alpha):
            Dinv[j, j] = self.z ** (-(alpha - j))
        self.Dinv = Dinv
        G = Dinv * S.T * self.E * S * Dinv
        self.G = G
        # Any positive-diagonal triangular point witness is permitted.
        R = interval_point_matrix(mp.cholesky(point_matrix(G)).T)
        Ri = upper_triangular_solve(R, mp.iv.eye(m))
        delta = norm_inf_upper(Ri.T * G * Ri - mp.iv.eye(m))
        if delta >= 1:
            raise ArithmeticError(
                "Balanced energy enclosure failed: increase interval precision"
            )
        self.R = R
        self.relative_energy_defect = delta

    def tail(self, r, N=None, extent=1):
        """Uniform exact infinite-series derivative tail for |t| <= extent."""
        N = self.degree if N is None else N
        if N < r:
            return mp.iv.mpf([0, mp.inf])
        b = mp.iv.mpf(self.beta)
        x = dyadic(extent)
        return (
            mp.iv.mpf(factorial(self.size - 1))
            * mp.iv.exp(b * x)
            * b ** (N + 1)
            * x ** (N - r + 1)
            / factorial(N - r + 1)
        )

    def fundamental_derivative(self, t, r):
        """Exact normalized fundamental derivative, enclosed by polynomial plus tail."""
        out = mp.iv.matrix(1, self.size)
        if lower(t) == upper(t) == 0:
            if r < self.size:
                out[0, r] = factorial(r)
            return out
        extent = max(abs(lower(t)), abs(upper(t)))
        rad = upper(self.tail(r, extent=extent))
        for j in range(self.size):
            v = mp.iv.mpf(0)
            for n in range(self.degree, r - 1, -1):
                v = v * t + self.F[n, j] * (factorial(n) // factorial(n - r))
            out[0, j] = v + mp.iv.mpf([-rad, rad])
        return out

    def native_row(self, coordinate, derivative=0):
        """Physical cardinal row acting on physical endpoint jets."""
        t = dyadic(coordinate) / self.h
        if lower(t) < 0 or upper(t) > 1:
            raise ValueError("Coordinate must lie in this exact local interval")
        row = self.fundamental_derivative(t, derivative) * self.T_inverse
        for j in range(self.size):
            row[0, j] *= self.h ** (j % self.alpha - derivative)
        return row

    def physical_energy(self):
        H = mp.iv.eye(self.size)
        for j in range(self.size):
            H[j, j] = self.h ** (j % self.alpha)
        return self.tau**2 * self.h ** (1 - 2 * self.alpha) * H * self.E * H

    def dual_square_upper(self, t):
        """Enclose t^T E_phys^{-1} t by triangular solves in Taylor coordinates."""
        v = mp.iv.matrix([dyadic(v) for v in t])
        for j in range(self.size):
            v[j, 0] *= self.h ** (-(j % self.alpha))
        v = self.Dinv * self.S.T * v
        w = upper_triangular_solve(self.R, v, transpose=True)
        value = (
            self.h ** (2 * self.alpha - 1)
            / self.tau**2
            * sum((w[j, 0] ** 2 for j in range(self.size)), mp.iv.mpf(0))
            / (1 - dyadic(self.relative_energy_defect))
        )
        return upper(value)


def global_dual_witness(local_certificates, local_ids, gradient_intervals):
    """A certified upper bound on sqrt(s^T Q^-1 s) by local dual witnesses."""
    n = len(gradient_intervals)
    counts = [0] * n
    for ids in local_ids:
        for i in ids:
            counts[i] += 1
    if any(c == 0 for c in counts):
        raise ValueError("Every global jet must occur in an element")
    total = mp.iv.mpf(0)
    for certificate, ids in zip(local_certificates, local_ids):
        t = [dyadic(gradient_intervals[i]) / counts[i] for i in ids]
        total += dyadic(certificate.dual_square_upper(t))
    return upper(mp.iv.sqrt(total))
