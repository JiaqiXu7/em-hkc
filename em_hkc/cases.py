"""Manufactured states, analytic derivatives and the two inverse loads."""

import numpy as np

from .graph import Graph


def graph_from(cfg):
    return Graph(cfg["graph"]["n_vertices"], cfg["graph"]["edges"])


class Manufactured:
    def __init__(
        self, graph, flux=None, offsets=None, amplitude=0.35, gamma=None, c=1.0, beta=1.0
    ):
        self.graph = graph
        self.flux = flux
        self.offsets = offsets
        self.amp = amplitude
        self.c = c
        self.beta = beta
        self.gamma = np.zeros(graph.n_vertices) if gamma is None else np.array(gamma)
        if offsets is not None:
            A = np.zeros((graph.n_vertices, 2 * len(graph.edges)))
            for v, inc in enumerate(graph.inc):
                for e, end, sign in inc:
                    z = offsets[e] * np.pi / graph.edges[e][2]
                    A[v, e] += z
                    A[v, len(graph.edges) + e] += z * (2 if end == 0 else -2)
            self.p, self.q = np.split(np.linalg.lstsq(A, self.gamma, rcond=None)[0], 2)

    def u(self, e, s, r=0):
        L = self.graph.edges[e][2]
        w = 2 * np.pi / L
        s = np.asarray(s)

        def cos(freq):
            return freq**r * np.cos(freq * s + r * np.pi / 2)

        def sin(freq):
            return freq**r * np.sin(freq * s + r * np.pi / 2)

        if self.offsets is None:
            # sin(pi*s/L)^4 = (3-4*cos(w*s)+cos(2*w*s))/8.
            constant = (1 + 0.5 / w**2 + 0.3 * 3 / 8) if r == 0 else 0.0
            return (
                constant
                + (-0.5 / w**2 - 0.3 / 2) * cos(w)
                + 0.3 / 8 * cos(2 * w)
                + self.flux[e] * (4 / (3 * w) * sin(w) - 1 / (6 * w) * sin(2 * w))
            )
        return (
            (1.2 if r == 0 else 0) + self.p[e] * sin(w / 2) + self.q[e] * sin(w) - 0.2 * cos(w)
        )

    def a(self, e, s, r=0):
        s = np.asarray(s)
        if self.offsets is None:
            return np.ones_like(s) if r == 0 else np.zeros_like(s)
        w = np.pi / self.graph.edges[e][2]
        return (self.offsets[e] if r == 0 else 0) + self.amp * w**r * np.sin(
            w * s + r * np.pi / 2
        )

    def f(self, e, s, r=0):
        if r == 2:
            u, u1, u2, u3, u4 = [self.u(e, s, j) for j in range(5)]
            a, a1, a2, a3 = [self.a(e, s, j) for j in range(4)]
            return (
                -a * u4
                - 3 * a1 * u3
                - 3 * a2 * u2
                - a3 * u1
                + (self.c + 3 * self.beta * u * u) * u2
                + 6 * self.beta * u * u1 * u1
            )
        if r not in (0, 1):
            raise ValueError("Source derivative must be 0, 1 or 2")
        u, u1, u2, u3 = [self.u(e, s, j) for j in range(4)]
        a, a1, a2 = [self.a(e, s, j) for j in range(3)]
        if r == 0:
            return -a * u2 - a1 * u1 + self.c * u + self.beta * u**3
        return -a * u3 - 2 * a1 * u2 - a2 * u1 + (self.c + 3 * self.beta * u**2) * u1


class InverseTruth:
    def __init__(self, cfg):
        self.cfg = cfg
        self.graph = graph_from(cfg)
        self.v = np.array(cfg["truth"]["vertex_theta"])
        self.bump = np.array(cfg["truth"]["edge_bump"])
        self.gamma = np.zeros(self.graph.n_vertices)
        self.gamma[cfg["unknown_robin_vertices"]] = cfg["true_robin_values"]

    def theta(self, e, s, r=0):
        a, b, L = self.graph.edges[e]
        t = np.asarray(s) / L
        if r == 0:
            return (1 - t) * self.v[a] + t * self.v[b] + self.bump[e] * np.sin(np.pi * t)
        return ((self.v[b] - self.v[a]) / L if r == 1 else 0) + self.bump[e] * (
            np.pi / L
        ) ** r * np.sin(np.pi * t + r * np.pi / 2)

    def a(self, e, s, r=0):
        if r == 3:
            t1, t2, t3 = [self.theta(e, s, j) for j in range(1, 4)]
            return np.exp(self.theta(e, s)) * (t3 + 3 * t1 * t2 + t1**3)
        if r not in (0, 1, 2):
            raise ValueError("Conductivity derivative must be between 0 and 3")
        a = np.exp(self.theta(e, s))
        if r == 0:
            return a
        if r == 1:
            return a * self.theta(e, s, 1)
        return a * (self.theta(e, s, 1) ** 2 + self.theta(e, s, 2))

    def load(self, k):
        def f(e, s, r=0):
            w = np.pi / self.graph.edges[e][2]
            s = np.asarray(s)
            if k == 0:
                return (
                    (3 if r == 0 else 0)
                    + 2.5 * w**r * np.sin(w * s + 0.4 * e + r * np.pi / 2)
                    + 1.5 * (2 * w) ** r * np.cos(2 * w * s + r * np.pi / 2)
                )
            return (
                (-2.2 if r == 0 else 0)
                + 3 * w**r * np.cos(w * s - 0.3 * e + r * np.pi / 2)
                + 1.8 * (2 * w) ** r * np.sin(2 * w * s + r * np.pi / 2)
            )

        return f
