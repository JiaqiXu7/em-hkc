"""Exact SymPy checks of Hermite interpolation and the five-block equations."""

from __future__ import annotations

import json
from pathlib import Path

import sympy as sp


def exact_zero(expr: sp.Expr) -> bool:
    return sp.simplify(sp.expand(expr)) == 0


def matrix_zero(matrix: sp.Matrix) -> bool:
    return all(exact_zero(entry) for entry in matrix)


def rational_matrix(matrix: sp.Matrix) -> list[list[str]]:
    return [[str(matrix[i, j]) for j in range(matrix.cols)] for i in range(matrix.rows)]


def check_differential_identities() -> dict:
    s = sp.Symbol("s", real=True)
    c, beta = sp.symbols("c beta", real=True)
    a, u, f, theta = [sp.Function(name)(s) for name in ("a", "u", "f", "theta")]
    residual = -sp.diff(a * sp.diff(u, s), s) + c * u + beta * u**3 - f
    expected_first = (
        -a * sp.diff(u, s, 3)
        - 2 * sp.diff(a, s) * sp.diff(u, s, 2)
        - sp.diff(a, s, 2) * sp.diff(u, s)
        + (c + 3 * beta * u**2) * sp.diff(u, s)
        - sp.diff(f, s)
    )
    expected_second = (
        -a * sp.diff(u, s, 4)
        - 3 * sp.diff(a, s) * sp.diff(u, s, 3)
        - 3 * sp.diff(a, s, 2) * sp.diff(u, s, 2)
        - sp.diff(a, s, 3) * sp.diff(u, s)
        + (c + 3 * beta * u**2) * sp.diff(u, s, 2)
        + 6 * beta * u * sp.diff(u, s) ** 2
        - sp.diff(f, s, 2)
    )
    expected_a = [
        sp.exp(theta) * sp.diff(theta, s),
        sp.exp(theta) * (sp.diff(theta, s, 2) + sp.diff(theta, s) ** 2),
        sp.exp(theta)
        * (
            sp.diff(theta, s, 3)
            + 3 * sp.diff(theta, s) * sp.diff(theta, s, 2)
            + sp.diff(theta, s) ** 3
        ),
    ]
    checks = {
        "r_prime": exact_zero(sp.diff(residual, s) - expected_first),
        "r_double_prime": exact_zero(sp.diff(residual, s, 2) - expected_second),
        **{
            f"exp_theta_derivative_{order}": exact_zero(
                sp.diff(sp.exp(theta), s, order) - expected_a[order - 1]
            )
            for order in (1, 2, 3)
        },
    }
    return {
        "assumptions": "c and beta are constants; a, u, f, theta are smooth on one edge",
        "checks": checks,
        "r_prime_formula": str(expected_first),
        "r_double_prime_formula": str(expected_second),
        "exp_theta_derivatives": [str(expr) for expr in expected_a],
        "passed": all(checks.values()),
    }


def hermite_certificate(alpha: int) -> dict:
    """Compute H_delta with left jet 0 and right jet delta exactly.

    H_delta(t) = sum_j delta_j * basis_j(t), degree <= 2*alpha-1.
    There are no factorial-normalized jet coordinates: delta_j = H^(j)(1).
    """
    t = sp.Symbol("t", real=True)
    delta = sp.symbols(f"delta0:{alpha}")
    degrees = list(range(alpha, 2 * alpha))
    right_trace = sp.Matrix(
        [[sp.factorial(k) / sp.factorial(k - r) for k in degrees] for r in range(alpha)]
    )
    monomials = sp.Matrix([[t**k for k in degrees]])
    basis_row = monomials * right_trace.inv()
    basis = [sp.expand(basis_row[j]) for j in range(alpha)]
    H_delta = sp.expand(sum(delta[j] * basis[j] for j in range(alpha)))
    kth = [sp.diff(poly, t, alpha) for poly in basis]
    K_def = sp.Matrix(
        [[sp.integrate(kth[i] * kth[j], (t, 0, 1)) for j in range(alpha)] for i in range(alpha)]
    )
    leading_minors = [sp.factor(K_def[:k, :k].det()) for k in range(1, alpha + 1)]
    expected_00 = {3: 720, 4: 100800, 5: 25401600}[alpha]
    left_ok = all(
        exact_zero(sp.diff(basis[j], t, r).subs(t, 0))
        for r in range(alpha)
        for j in range(alpha)
    )
    right_ok = all(
        exact_zero(sp.diff(basis[j], t, r).subs(t, 1) - int(r == j))
        for r in range(alpha)
        for j in range(alpha)
    )
    checks = {
        "left_complete_jet_zero": left_ok,
        "right_complete_jet_identity": right_ok,
        "degree_bound": all(sp.degree(poly, t) <= 2 * alpha - 1 for poly in basis),
        "Euler_D_2alpha_zero": all(exact_zero(sp.diff(poly, t, 2 * alpha)) for poly in basis),
        "K_def_symmetric": K_def == K_def.T,
        "all_coefficients_exact_rational": all(entry.is_Rational for entry in K_def),
        "Sylvester_leading_principal_minors_positive": all(
            value > 0 for value in leading_minors
        ),
        "K_def_00_expected": K_def[0, 0] == expected_00,
    }
    G_limit = sp.diag(*[sp.binomial(alpha, r) for r in range(alpha)], K_def)
    return {
        "alpha": alpha,
        "jet_order": "ordinary derivatives, not Taylor coefficients",
        "basis_polynomials": [str(poly) for poly in basis],
        "H_delta": str(H_delta),
        "K_def": rational_matrix(K_def),
        "Sylvester_leading_principal_minors": [str(value) for value in leading_minors],
        "K_def_00": str(K_def[0, 0]),
        "K_def_00_expected": str(expected_00),
        "balanced_G_limit": rational_matrix(G_limit),
        "checks": {key: bool(value) for key, value in checks.items()},
        "passed": all(bool(value) for value in checks.values()),
    }


def check_five_block_identities() -> dict:
    """Generic symbolic A,C and a small nonlinear constraint, exact arithmetic."""
    nx, nc, nf = 2, 1, 3
    x = sp.Matrix(sp.symbols("x0:2"))
    lam = sp.Matrix(sp.symbols("lam0:1"))
    mu = sp.Matrix(sp.symbols("mu0:3"))
    xi = sp.Matrix(sp.symbols("xi0:3"))
    r = sp.Matrix(sp.symbols("rf0:3"))
    p = sp.Symbol("p", real=True)
    A = sp.Matrix(nf, nx, sp.symbols("A0:6"))
    C = sp.Matrix(nf, nf, sp.symbols("C0:9"))
    F = sp.Matrix([x[0] ** 2 + x[1] ** 2 + p * x[0] - 1])
    J = F.jacobian(x)
    residual = sp.Matrix.vstack(
        J.T * lam + A.T * mu,
        F,
        A * x - xi,
        C.T * r - mu,
        C * xi - r,
    )
    xi_value = A * x
    r_value = C * xi_value
    mu_value = C.T * r_value
    substitution = {
        **dict(zip(xi, xi_value)),
        **dict(zip(r, r_value)),
        **dict(zip(mu, mu_value)),
    }
    eliminated = residual.subs(substitution, simultaneous=True)
    expected_reduced = sp.Matrix.vstack(
        A.T * C.T * C * A * x + J.T * lam,
        F,
        sp.zeros(3 * nf, 1),
    )
    H = lam[0] * sp.hessian(F[0], list(x))
    expected_jacobian = sp.BlockMatrix(
        [
            [H, J.T, A.T, sp.zeros(nx, nf), sp.zeros(nx, nf)],
            [J, sp.zeros(nc), sp.zeros(nc, nf), sp.zeros(nc, nf), sp.zeros(nc, nf)],
            [A, sp.zeros(nf, nc), sp.zeros(nf), -sp.eye(nf), sp.zeros(nf)],
            [sp.zeros(nf, nx), sp.zeros(nf, nc), -sp.eye(nf), sp.zeros(nf), C.T],
            [sp.zeros(nf, nx), sp.zeros(nf, nc), sp.zeros(nf), C, -sp.eye(nf)],
        ]
    ).as_explicit()
    z = sp.Matrix.vstack(x, lam, mu, xi, r)
    expected_parameter_derivative = sp.Matrix.vstack(
        sp.diff(J.T * lam, p),
        sp.diff(F, p),
        sp.zeros(3 * nf, 1),
    )
    factor_energy = (r_value.T * r_value)[0]
    quadratic_energy = (x.T * A.T * C.T * C * A * x)[0]
    checks = {
        "auxiliary_elimination_recovers_original_KKT": matrix_zero(
            eliminated - expected_reduced
        ),
        "factor_energy_equals_quadratic_energy": exact_zero(factor_energy - quadratic_energy),
        "complete_five_block_Newton_jacobian": matrix_zero(
            residual.jacobian(z) - expected_jacobian
        ),
        "complete_parameter_cross_terms": matrix_zero(
            sp.diff(residual, p) - expected_parameter_derivative
        ),
    }
    return {
        "dimensions": {"x": nx, "constraint": nc, "local_factor": nf, "total": len(z)},
        "constraint": str(F[0]),
        "matrices": "all entries of A and C are independent symbolic variables",
        "parameter_cross_term": [str(entry) for entry in sp.diff(J.T * lam, p)],
        "checks": checks,
        "passed": all(checks.values()),
    }


def main() -> int:
    certificate = {
        "purpose": "Independent exact algebra checks for Round 1 EM-HKC foundations",
        "dependencies": {"sympy": sp.__version__},
        "precision": "exact symbolic and rational arithmetic; no floating-point approximation",
        "project_files_read": [],
        "limitations": [
            "Does not prove sixth-order global convergence.",
            "Does not prove global Newton convergence or global KKT conditioning.",
            "Does not evaluate data, truth, fitted parameters, or experimental win/loss metrics.",
            "The G(z) limit is an analytical theorem; this file certifies its finite rational limit matrices.",
        ],
        "differential_identities": check_differential_identities(),
        "Hermite_defect_certificates": [hermite_certificate(alpha) for alpha in (3, 4, 5)],
        "five_block_identities": check_five_block_identities(),
    }
    certificate["all_checks_passed"] = (
        certificate["differential_identities"]["passed"]
        and all(item["passed"] for item in certificate["Hermite_defect_certificates"])
        and certificate["five_block_identities"]["passed"]
    )
    target = Path("hermite.json")
    target.write_text(
        json.dumps(certificate, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "all_checks_passed": certificate["all_checks_passed"],
                "K_def_00": {
                    str(item["alpha"]): item["K_def_00"]
                    for item in certificate["Hermite_defect_certificates"]
                },
                "certificate": str(target),
            },
            ensure_ascii=False,
        )
    )
    return 0 if certificate["all_checks_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
