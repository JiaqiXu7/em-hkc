"""Two-load observations and continuous reconstruction of conductivity, state and flux."""

import numpy as np

from .dd import DD, Operator
from .forward import EMModel
from .graph import Graph, JetSpace
from .methods import make_model
from .prior import frozen_prior
from .storage import ROOT


def input_root(cfg):
    return ROOT / "data"


def observation_rows(scene):
    """Read one row per fit input. B stores both signs at every noise level."""
    with np.load(ROOT / "data" / f"observations_{scene}.npz") as archive:
        columns = {k: archive[k] for k in archive.files}
    for i in range(len(columns["seed"])):
        row = {k: values[i] for k, values in columns.items()}
        for k, v in row.items():
            if v.ndim == 0:
                row[k] = v.item()
        row["scene"] = scene
        if not row["pair_id"]:
            row.pop("pair_id")
        yield row


def verify_inputs(cfg):
    """Check the pairing and noise model before any state solves."""
    from .coefficients import check_coefficients

    check_coefficients(cfg)
    datasets = []
    for scene, spec in cfg["exp4"]["scenes"].items():
        seen = set()
        expected = {
            (index, seed, sign)
            for index in range(len(spec["noise_levels"]))
            for seed in spec["seeds"]
            for sign in spec["signs"]
        }
        for row in observation_rows(scene):
            sample = (row["noise_index"], row["seed"], row["sign"])
            if sample in seen or sample not in expected:
                raise ValueError(f"Unexpected observation row {scene} {sample}")
            seen.add(sample)
            if row["noise"] != spec["noise_levels"][sample[0]] or row["y"].shape != (
                2 * spec["observations_per_load"],
            ):
                raise ValueError(f"Observation layout mismatch for {row['key']}")
            np.testing.assert_allclose(
                row["y"],
                row["clean"] + row["sigma"] * row["standard_normal"],
                rtol=5e-15,
                atol=1e-15,
            )
            datasets.append(row)
        if seen != expected:
            raise ValueError(f"Missing observations for layout {scene}")
    with np.load(ROOT / "data" / "prior_factor.npz") as prior:
        if prior["R"].shape != (490, 490):
            raise ValueError(
                "The prior must act on 486 coefficient jets and four Robin parameters."
            )
    with (
        np.load(ROOT / "data" / "common_evaluation.npz") as common,
        np.load(ROOT / "data" / "flux_reference.npz") as flux,
    ):
        if not (
            common["state_truth"].size == flux["flux_truth"].size == 2 * common["weights"].size
        ):
            raise ValueError("State and flux references must share the quadrature grid.")
    return datasets


def known_loads(graph):
    def load(k):
        def f(e, s, r=0):
            w = np.pi / graph.edges[e][2]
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

    return [load(0), load(1)]


def sensor_points(graph, spec):
    points = []
    if spec["original_vertices"] == "all":
        for inc in graph.inc:
            e, end, _ = inc[0]
            points.append((int(e), float(end * graph.edges[e][2])))
    else:
        assert spec["original_vertices"] == "none"
    for e, (_, _, length) in enumerate(graph.edges):
        points.extend((e, float(t * length)) for t in spec["edge_interior_fractions"])
    return points


def scene_setup(cfg, scene):
    c = cfg["exp4"]
    spec = c["scenes"][scene]
    g = Graph(c["graph"]["n_vertices"], [tuple(e) for e in c["graph"]["edges"]])
    coefficient = JetSpace(g, spec["coefficient_subdivisions"], 4, c["coefficient_kappa"])
    folder = input_root(cfg)
    prior = frozen_prior(coefficient, folder / "prior_factor.npz", folder / "frozen_prior.json")
    points = sensor_points(g, spec["sensors"])
    loads = known_loads(g)
    models = {}
    observations = {}
    assert coefficient.n == 486 and prior.n == 490 and len(coefficient.value_ids) == 108
    assert len(points) == spec["observations_per_load"] and coefficient.ns == 8
    for name in ["EM_alpha5_closed", "P1_FEM"] + (["EM_alpha4_closed"] if scene == "A" else []):
        models[name] = [
            make_model(
                name,
                g,
                spec["state_subdivisions"],
                c=c["reaction_c"],
                beta=c["reaction_beta"],
                kappa=c["state_kappa"],
                coefficient=coefficient,
                unknown_vertices=c["unknown_robin_vertices"],
            )
            for _ in [0, 1]
        ]
        observations[name] = [
            m.space.evaluate_matrix(points)
            if isinstance(m, EMModel)
            else m.evaluate_matrix(points)
            for m in models[name]
        ]
    return g, coefficient, prior, points, loads, models, observations


def case_key(scene, method, noise, seed, sign=1):
    return f"exp4{scene}_{method}_fixed_R0_noise{noise:g}_seed{seed}" + (
        f"_sign{'plus' if sign == 1 else 'minus'}" if scene == "B" else ""
    )


class FieldEvaluator:
    """Arbitrary continuous field evaluation at the supplied physical points."""

    def __init__(self, models, observations, coefficient, points):
        self.models = models
        self.obs = observations
        self.coef = coefficient
        self.T = coefficient.evaluate_matrix(points)
        self.E = [
            Operator(*m.space.evaluation_pair(points))
            if isinstance(m, EMModel)
            else m.evaluate_matrix(points)
            for m in models
        ]
        self.D = [
            Operator(*m.space.evaluation_pair(points, 1))
            if isinstance(m, EMModel)
            else m.evaluate_matrix(points, 1)
            for m in models
        ]

    def fields(self, p, states):
        a = np.exp(self.T @ p[: self.coef.n])
        u = []
        q = []
        prediction = []
        for m, s, E, D, H in zip(self.models, states, self.E, self.D, self.obs):
            value = E.apply(DD(s.x, s.x_lo)).value() if isinstance(m, EMModel) else E @ s.x
            derivative = D.apply(DD(s.x, s.x_lo)).value() if isinstance(m, EMModel) else D @ s.x
            u.append(value)
            q.append(-a * derivative)
            prediction.append(H @ s.x)
        return dict(
            coefficient_eval=a,
            state_eval=np.concatenate(u),
            flux_eval=np.concatenate(q),
            prediction=np.concatenate(prediction),
            gamma_at_log_map=np.exp(p[-4:]),
        )
