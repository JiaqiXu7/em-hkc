"""Edge incidence, shared trace indices and quadrature on a metric graph."""

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp

from .dd import DD, Operator
from .kernel import local, reconstruction


@dataclass
class Graph:
    n_vertices: int
    edges: list

    def __post_init__(self):
        self.inc = [[] for _ in range(self.n_vertices)]
        for e, (a, b, L) in enumerate(self.edges):
            self.inc[a].append((e, 0, 1))
            self.inc[b].append((e, 1, -1))


class JetSpace:
    """Only the value index is shared at a graph vertex. Interior knots share the entire jet."""

    def __init__(self, graph, ns, alpha, kappa=1.0, assemble_precision=False):
        self.graph = graph
        self.ns = ns
        self.alpha = alpha
        self.kappa = kappa
        ids = []
        counter = graph.n_vertices
        for e, (a, b, L) in enumerate(graph.edges):
            arr = np.empty((ns + 1, alpha), int)
            for j in range(ns + 1):
                if j in (0, ns):
                    arr[j, 0] = a if j == 0 else b
                    arr[j, 1:] = np.arange(counter, counter + alpha - 1)
                    counter += alpha - 1
                else:
                    arr[j] = np.arange(counter, counter + alpha)
                    counter += alpha
            ids.append(arr)
        self.ids = ids
        self.n = counter
        self.scale = np.ones(counter)
        self.h = np.array([L / ns for a, b, L in graph.edges])
        self.hbar = float(np.mean(self.h))
        self.value_ids = list(range(graph.n_vertices)) + [
            int(x) for arr in ids for x in arr[1:-1, 0]
        ]
        for e, arr in enumerate(ids):
            self.scale[arr] = self.h[e] ** (-np.arange(alpha))[None, :]
        if assemble_precision:
            raise ValueError("Use factors() for the graph energy.")

    def unique_points(self):
        pts = []
        for v in range(self.graph.n_vertices):
            e, end, _ = self.graph.inc[v][0]
            pts.append((e, self.graph.edges[e][2] * end))
        pts.extend((e, j * self.h[e]) for e in range(len(self.ids)) for j in range(1, self.ns))
        return pts

    def factors(self, qscale=1.0):
        ar = []
        ac = []
        ah = []
        al = []
        cr = []
        cc = []
        ch = []
        cl = []
        row = 0
        m = 2 * self.alpha
        for e, ids in enumerate(self.ids):
            o = local(self.alpha, float(self.kappa * self.h[e]))
            g = (qscale * self.h[e] ** (1 - 2 * self.alpha)) ** 0.5
            C = DD(o["C"], o["C_lo"]) * g
            for j in range(self.ns):
                ix = np.r_[ids[j], ids[j + 1]]
                rr = np.arange(row, row + m)
                ar.extend(np.repeat(rr, m))
                ac.extend(np.tile(ix, m))
                ah.extend(o["A"].ravel())
                al.extend(o["A_lo"].ravel())
                cr.extend(np.repeat(rr, m))
                cc.extend(np.tile(rr, m))
                ch.extend(C.h.ravel())
                cl.extend(C.l.ravel())
                row += m
        A = sp.coo_matrix((ah, (ar, ac)), shape=(row, self.n)).tocsr()
        Al = sp.coo_matrix((al, (ar, ac)), shape=(row, self.n)).tocsr()
        C = sp.coo_matrix((ch, (cr, cc)), shape=(row, row)).tocsr()
        Cl = sp.coo_matrix((cl, (cr, cc)), shape=(row, row)).tocsr()
        return A, Al, C, Cl

    def evaluation_pair(self, points, derivative=0):
        rows = []
        cols = []
        hi = []
        lo = []
        edges = np.array([e for e, t in points])
        locations = np.array([t for e, t in points])
        for e, arr in enumerate(self.ids):
            rr = np.flatnonzero(edges == e)
            if not len(rr):
                continue
            h = self.h[e]
            j = np.minimum((locations[rr] / h).astype(int), self.ns - 1)
            t = DD(locations[rr]) - DD(j.astype(float)) * h
            ix = np.concatenate([arr[j], arr[j + 1]], axis=1)
            H, L = reconstruction(self.alpha, h, self.kappa, t, derivative)
            v = DD(H, L) * self.scale[ix]
            rows.extend(np.repeat(rr, 2 * self.alpha))
            cols.extend(ix.ravel())
            hi.extend(v.h.ravel())
            lo.extend(v.l.ravel())
        shape = (len(points), self.n)
        return sp.coo_matrix((hi, (rows, cols)), shape=shape).tocsr(), sp.coo_matrix(
            (lo, (rows, cols)), shape=shape
        ).tocsr()

    def evaluate_matrix(self, points, derivative=0):
        return self.evaluation_pair(points, derivative)[0]

    def evaluate(self, x, points, derivative=0, x_lo=None):
        H, L = self.evaluation_pair(points, derivative)
        return Operator(H, L).apply(DD(x, 0.0 if x_lo is None else x_lo)).value()


def quadrature(graph, ns, order=8):
    x, w = np.polynomial.legendre.leggauss(order)
    x = (x + 1) / 2
    w = w / 2
    pts = []
    weights = []
    for e, (_, _, L) in enumerate(graph.edges):
        h = L / ns
        for j in range(ns):
            pts.extend((e, float((j + q) * h)) for q in x)
            weights.extend(h * w)
    return pts, np.array(weights)
