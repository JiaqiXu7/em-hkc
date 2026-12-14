"""Parameter pairs needed by the local energy and reconstruction routines."""

from .kernel import assets, key


def points(cfg):
    pairs = set()
    for a in [2, 3, 4, 5]:
        for z in cfg["exp1"]["explicit_z_values"]:
            pairs.add((a, float(z)))
    e2 = cfg["exp2"]
    for a in [3, 4, 5]:
        ns = e2["dense_equivalence"][f"alpha{a}_subdivisions"] + (
            e2["sparse_scaling"]["subdivisions"] if a == e2.get("scaling_order", 4) else []
        )
        for n in ns:
            for _, _, L in e2["graph"]["edges"]:
                pairs.add((a, e2["state_kappa"] * (L / n)))
    e3 = cfg["exp3"]
    for a in [3, 4, 5]:
        for n in e3["subdivisions"]:
            for _, _, L in e3["graph"]["edges"]:
                pairs.add((a, e3["state_kappa"] * (L / n)))
    e4 = cfg["exp4"]
    for a, k, ns in [
        (4, e4["coefficient_kappa"], [1, e4["inverse_subdivisions"]]),
        (4, e4["state_kappa"], [8, 32, 64]),
        (5, e4["state_kappa"], [4, 8, 16, 32, 64]),
    ]:
        for n in ns:
            for _, _, L in e4["graph"]["edges"]:
                pairs.add((a, k * (L / n)))
    for a, k, ns in [(3, 1.5, [2]), (4, 1.5, [1, 2, 8]), (4, e4["coefficient_kappa"], [2])]:
        for n in ns:
            for _, _, L in e4["graph"]["edges"]:
                pairs.add((a, k * (L / n)))
    return sorted(pairs)


def check_coefficients(cfg):
    tables, _ = assets()
    missing = [(a, z) for a, z in points(cfg) if key(a, z) + "_A" not in tables]
    if missing:
        raise ValueError(f"Missing local coefficients for {missing[:3]}")
