"""Reduced MAP with a shared calibrated CM prior and GN--Laplace Woodbury UQ."""

from time import perf_counter

import numpy as np
import scipy.sparse as sp
from scipy.linalg import cho_factor, cho_solve

from .state import inf


class ReducedInverse:
    def __init__(self, models, loads, obs, prior, sigma, y, numerics, warm_start=True):
        self.models = models
        self.loads = loads
        self.obs = obs
        self.prior = prior
        self.sigma = sigma
        self.y = y
        self.num = numerics
        self.last = None
        self.accepted = None
        self.warm_start = warm_start
        self.forward_count = 0
        self.factor_count = 0
        self.trial_count = 0
        self.inner_trials = 0
        self.derivative_seconds = 0.0

    def evaluate(self, w, sensitivity=True, force=False):
        cached = self.last is not None and np.array_equal(w, self.last["w"]) and not force
        if cached:
            e = self.last
        else:
            p = self.prior.physical(w)
            sols = []
            pred = []
            for k, (model, f, H) in enumerate(zip(self.models, self.loads, self.obs)):
                initial = (
                    self.accepted["sols"][k]
                    if self.warm_start and self.accepted is not None
                    else None
                )
                sol = model.solve(
                    f,
                    p=p,
                    initial=initial,
                    ctol=min(1e-12, self.num["forward_scaled_constraint_target"]),
                    stol=min(2e-10, self.num["forward_scaled_stationarity_target"]),
                    maxiter=self.num["forward_max_iterations"],
                )
                self.forward_count += 1
                self.factor_count += sol.metrics["factorization_count"]
                self.inner_trials += sol.metrics["line_search_trial_count"]
                if sol.status != "success":
                    raise RuntimeError(f"Inner solve failed: {sol.metrics}")
                if sol.tag[1] != p.tobytes():
                    raise RuntimeError("Final factor parameter mismatch")
                sols.append(sol)
                pred.append(H @ sol.x)
            pred = np.concatenate(pred)
            r = pred - self.y
            value = 0.5 * (r @ r / self.sigma**2 + w @ w)
            e = dict(w=w.copy(), p=p, sols=sols, pred=pred, r=r, value=value)
            self.last = e
        if sensitivity and "S" not in e:
            start = perf_counter()
            S = np.vstack(
                [m.sensitivity(sol, H) for m, sol, H in zip(self.models, e["sols"], self.obs)]
            )
            J = self.prior.whiten_jac(S)
            g = J.T @ e["r"] / self.sigma**2 + w
            e.update(S=S, J=J, g=g)
            e["sensitivity_seconds"] = perf_counter() - start
            self.derivative_seconds += e["sensitivity_seconds"]
        if not sensitivity:
            return e["value"], e["p"], e["sols"], e["pred"]
        return e["value"], e["g"], e["J"], e["p"], e["sols"], e["pred"], e["S"]

    def fit(self, w0=None, initial_states=None):
        start = perf_counter()
        w = np.zeros(self.prior.n) if w0 is None else np.array(w0, dtype=float, copy=True)
        history = []
        status = "max_iterations"
        rejected = 0
        if initial_states is not None:
            self.accepted = {"sols": initial_states}
        target = self.num["inverse_scaled_gradient_target"]
        maxiter = self.num["inverse_max_iterations"]
        for it in range(maxiter + 1):
            value, g, J, p, sols, pred, S = self.evaluate(w)
            self.accepted = self.last
            scaled = inf(g) / max(1.0, np.linalg.norm(w))
            history.append(
                dict(iteration=it, objective=value, scaled_gradient=scaled, gradient_inf=inf(g))
            )
            if scaled <= 0.8 * target:
                status = "success"
                break
            if it == maxiter:
                break
            r = pred - self.y
            damping = 0.0
            accepted = False
            for retry in range(8):
                lam = 1 + damping
                C = self.sigma**2 * np.eye(len(r)) + (J @ J.T) / lam
                d = -w / lam - J.T @ cho_solve(cho_factor(C, lower=True), r - J @ w / lam) / lam
                slope = float(g @ d)
                step = 1.0
                acceptance_mode = "Armijo"
                resolution = 2e-10 * (1 + abs(value))
                for ls in range(16):
                    self.trial_count += 1
                    try:
                        nv, _, _, _ = self.evaluate(w + step * d, False)
                    except (RuntimeError, OverflowError, ValueError):
                        nv = np.inf
                    if np.isfinite(nv) and nv <= value + 1e-4 * step * slope:
                        accepted = True
                        break
                    if (
                        np.isfinite(nv)
                        and abs(step * slope) < 20 * resolution
                        and nv <= value + resolution
                    ):
                        trial = self.evaluate(w + step * d)
                        ng = inf(trial[1]) / max(1.0, np.linalg.norm(w + step * d))
                        if ng < scaled * (1 - 0.05 * step) or ng <= 0.8 * target:
                            accepted = True
                            acceptance_mode = "gradient_merit_at_objective_resolution"
                            break
                    step *= 0.5
                    rejected += 1
                if accepted:
                    break
                damping = 10**retry
            history[-1].update(
                step=step,
                damping=damping,
                accepted=accepted,
                acceptance_mode=acceptance_mode,
                objective_resolution=resolution,
            )
            if not accepted:
                status = "line_search_failed"
                break
            w += step * d
            self.accepted = self.last
        map_seconds = perf_counter() - start
        # Explicit final-point consistency refresh, with its fresh factor reused for S.
        final_start = perf_counter()
        value, g, J, p, sols, pred, S = self.evaluate(w, force=True)
        final_seconds = perf_counter() - final_start
        scaled = inf(g) / max(1.0, np.linalg.norm(w))
        status = "success" if scaled <= target else "final_gradient_target_missed"
        return dict(
            status=status,
            w=w,
            p=p,
            states=sols,
            pred=pred,
            S=S,
            J=J,
            objective=value,
            gradient_scaled=scaled,
            iterations=it,
            history=history,
            MAP_seconds=map_seconds,
            rejected_trials=rejected,
            final_recompute_seconds=final_seconds,
            final_sensitivity_seconds=self.last["sensitivity_seconds"],
            all_sensitivity_seconds=self.derivative_seconds,
            forward_solve_count=self.forward_count,
            factorization_count=self.factor_count,
            line_search_trial_count=self.trial_count,
            inner_line_search_trial_count=self.inner_trials,
        )


def woodbury_uq(prior, S, sigma, p, level=1.959963984540054):
    start = perf_counter()
    space = prior.space
    # Prior-precision action + observation-sized factor. Query only unique nodes/eta.
    ids = space.value_ids + list(range(space.n, prior.n))
    M = sp.eye(prior.n, format="csr")[ids].toarray()
    A = prior.solve(S.T)
    C = cho_factor(sigma**2 * np.eye(S.shape[0]) + S @ A, lower=True)
    QM = prior.solve(M.T)
    B = M @ A
    var = np.sum(M * QM.T, axis=1) - np.sum(B * cho_solve(C, B.T).T, axis=1)
    if np.min(var) < 0:
        raise ArithmeticError("Negative Woodbury variance")
    mean = p[ids]
    sd = np.sqrt(var)
    lower = mean - level * sd
    upper = mean + level * sd
    n = len(space.value_ids)
    return dict(
        theta_mean=mean[:n],
        theta_var=var[:n],
        theta_lower=lower[:n],
        theta_upper=upper[:n],
        a_lower=np.exp(lower[:n]),
        a_upper=np.exp(upper[:n]),
        gamma_mean=np.exp(mean[n:]),
        gamma_at_log_map=np.exp(mean[n:]),
        gamma_lower=np.exp(lower[n:]),
        gamma_upper=np.exp(upper[n:]),
        eta_var=var[n:],
        UQ_seconds=perf_counter() - start,
        uq_model="finite_jet_GN_Laplace",
    )
