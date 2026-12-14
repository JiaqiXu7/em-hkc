"""Vectorized double-double arithmetic for residuals and accumulated iterates.

Sparse LU remains float64; its corrections are accumulated and checked with
error-free transforms. This also works on platforms where longdouble has the precision of float64.
"""

import numpy as np
import scipy.sparse as sp

SPLIT = 134217729.0


def two_sum(a, b):
    s = a + b
    v = s - a
    e = (a - (s - v)) + (b - v)
    return s, e


def two_prod(a, b):
    p = a * b
    aa = SPLIT * a
    ah = aa - (aa - a)
    al = a - ah
    bb = SPLIT * b
    bh = bb - (bb - b)
    bl = b - bh
    e = ((ah * bh - p) + ah * bl + al * bh) + al * bl
    return p, e


class DD:
    __array_priority__ = 1000

    def __init__(self, hi, lo=0.0):
        self.h = np.asarray(hi, dtype=float)
        self.l = np.broadcast_to(np.asarray(lo, dtype=float), self.h.shape).copy()

    @staticmethod
    def wrap(x):
        return x if isinstance(x, DD) else DD(x)

    def copy(self):
        return DD(self.h.copy(), self.l.copy())

    def __getitem__(self, k):
        return DD(self.h[k], self.l[k])

    def __neg__(self):
        return DD(-self.h, -self.l)

    def __add__(self, b):
        b = DD.wrap(b)
        s, e = two_sum(self.h, b.h)
        h, low = two_sum(s, e + self.l + b.l)
        return DD(h, low)

    __radd__ = __add__

    def __sub__(self, b):
        return self + -DD.wrap(b)

    def __rsub__(self, b):
        return DD.wrap(b) + -self

    def __mul__(self, b):
        b = DD.wrap(b)
        p, e = two_prod(self.h, b.h)
        h, low = two_sum(p, e + self.h * b.l + self.l * b.h + self.l * b.l)
        return DD(h, low)

    __rmul__ = __mul__

    def __truediv__(self, b):
        b = DD.wrap(b)
        q = self.h / b.h
        r = self - b * q
        return DD(q) + DD((r.h + r.l) / b.h)

    def __pow__(self, n):
        if n < 0:
            return DD(1.0) / (self ** (-n))
        out = DD(np.ones_like(self.h))
        for _ in range(n):
            out = out * self
        return out

    def value(self):
        return self.h + self.l

    def norminf(self):
        return float(np.max(abs(self.value()), initial=0))


def cat(xs):
    return DD(
        np.concatenate([DD.wrap(x).h for x in xs]), np.concatenate([DD.wrap(x).l for x in xs])
    )


class Operator:
    def __init__(self, hi, lo=None):
        self.h = hi.tocsr().copy()
        self.l = sp.csr_matrix(self.h.shape) if lo is None else lo.tocsr().copy()
        if self.h.shape != self.l.shape:
            raise ValueError("High/low sparse shapes differ")
        n, m = map(int, self.h.shape)
        limit = np.iinfo(np.int64).max
        if n > limit or m > limit or (n and m and n * m - 1 > limit):
            raise OverflowError("Sparse coordinate key exceeds int64 range")
        for matrix in [self.h, self.l]:
            matrix.sum_duplicates()
            matrix.sort_indices()
            matrix.eliminate_zeros()
        # Union pattern, preserving even very small low coefficients.
        pattern = (abs(self.h) + abs(self.l)).tocsr()
        pattern.sum_duplicates()
        pattern.sort_indices()
        width = int(np.diff(pattern.indptr).max(initial=0))
        self.indices = np.zeros((n, width), np.int64)
        self.hh = np.zeros((n, width))
        self.ll = np.zeros((n, width))
        count = np.diff(pattern.indptr).astype(np.int64)
        rows = np.repeat(np.arange(n, dtype=np.int64), count)
        positions = np.arange(pattern.nnz, dtype=np.int64) - np.repeat(
            pattern.indptr[:-1].astype(np.int64), count
        )
        self.indices[rows, positions] = pattern.indices
        keys = rows * np.int64(m) + pattern.indices.astype(np.int64)
        for matrix, dest in [(self.h, self.hh), (self.l, self.ll)]:
            coo = matrix.tocoo()
            mask = coo.data != 0
            lookup = coo.row[mask].astype(np.int64) * np.int64(m) + coo.col[mask].astype(
                np.int64
            )
            ix = np.searchsorted(keys, lookup)
            if np.any(ix >= keys.size):
                raise ValueError("DD sparse coordinate lookup exceeds union pattern")
            if not np.array_equal(keys[ix], lookup):
                raise ValueError("DD sparse coordinate lookup mismatch")
            dest[rows[ix], positions[ix]] = coo.data[mask]
        self.shape = hi.shape

    def apply(self, x):
        x = DD.wrap(x)
        out = DD(np.zeros(self.shape[0]))
        for j in range(self.indices.shape[1]):
            out = out + DD(self.hh[:, j], self.ll[:, j]) * x[self.indices[:, j]]
        return out

    def transpose(self):
        return Operator(self.h.T, self.l.T)


def split_mp(matrix):
    import mpmath as mp

    hi = np.array(matrix.tolist(), float)
    lo = np.array(
        [
            [float(matrix[i, j] - mp.mpf(float(hi[i, j]))) for j in range(matrix.cols)]
            for i in range(matrix.rows)
        ]
    )
    return hi, lo
