"""Published family controls and P1 method registry."""

from .fem import FEMModel
from .forward import EMModel

METHODS = {
    "EM_alpha5_closed": (5, True),
    "EM_alpha4_closed": (4, True),
    "EM_alpha4_open": (4, False),
    "EM_alpha3_base": (3, False),
}


def make_model(
    name,
    graph,
    ns,
    *,
    c=1.0,
    beta=1.0,
    kappa=1.5,
    coefficient=None,
    unknown_vertices=(),
    qorder=8,
    spectral=False,
):
    common = dict(c=c, beta=beta, coefficient=coefficient, unknown_vertices=unknown_vertices)
    if name == "P1_FEM":
        return FEMModel(graph, ns, degree=1, qorder=qorder, **common)
    if name not in METHODS:
        raise ValueError("Unknown discretization: " + name)
    alpha, closure = METHODS[name]
    return EMModel(
        graph, ns, alpha=alpha, kappa=kappa, closure=closure, spectral=spectral, **common
    )
