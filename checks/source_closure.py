"""Check residual cancellation by exact integration of polynomial test functions."""

import json
from pathlib import Path

import sympy as sp

x = sp.symbols("x")
k, d = sp.symbols("k d")
u = sp.Function("u")(x)
# z'' = d*z-r for L=-D^2+d.
Z, Z1 = sp.symbols("Z Z1")
rr = sp.symbols("R0:4")
out = []
for alpha in (3, 4, 5):
    m = alpha - 2
    jet = [Z, Z1]
    for j in range(2, alpha + 1):
        jet.append(sp.expand(d * jet[j - 2] - rr[j - 2]))
    energy = sum(
        sp.binomial(alpha, j) * k ** (2 * (alpha - j)) * sp.diff(u, x, j) * jet[j]
        for j in range(alpha + 1)
    )
    Rcoef = [sp.expand(energy).coeff(rr[j]) for j in range(m + 1)]
    after = sum((-1) ** j * sp.diff(Rcoef[j], x, j) for j in range(m + 1))
    A0 = sp.expand(energy).coeff(Z)
    A1 = sp.expand(energy).coeff(Z1)
    # Choose polynomial z with enough zero boundary derivatives; r is then exact.
    z = x**alpha * (1 - x) ** alpha
    rv = -sp.diff(z, x, 2) + 2 * z
    uv = (
        1
        + x * x * (1 - x) ** 2
        + sum(sp.Rational(1, j + 1) * x**j for j in range(5, 2 * alpha - 1))
    )
    lhs = sum(
        sp.binomial(alpha, j)
        * sp.Rational(3, 2) ** (2 * (alpha - j))
        * sp.diff(uv, x, j)
        * sp.diff(z, x, j)
        for j in range(alpha + 1)
    )
    sub = {k: sp.Rational(3, 2), d: sp.Integer(2), u: uv}
    rhs = (
        after.subs(sub).doit() * rv
        + A0.subs(sub).doit() * z
        + A1.subs(sub).doit() * sp.diff(z, x)
    )
    difference = sp.integrate(sp.expand(lhs - rhs), (x, 0, 1))
    boundary = [sp.simplify(sp.diff(rv, x, j).subs(x, end)) for end in (0, 1) for j in range(m)]
    assert difference == 0 and all(v == 0 for v in boundary)
    out.append(
        {
            "alpha": alpha,
            "m": m,
            "r_coefficient_after_integration": str(sp.simplify(after)),
            "z_coefficient": str(A0),
            "z_prime_coefficient": str(A1),
            "exact_integrated_difference": str(difference),
            "endpoint_residual_derivatives_zero": True,
            "scope": "constant-coefficient identity only; no assertion of nonlinear theorem",
        }
    )
where = Path("source_closure.json")
where.write_text(json.dumps(out, indent=2))
print(json.dumps(out, indent=2))
