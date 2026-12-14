"""Per-case checkpoints and run metadata."""

import hashlib
import json
import shutil
import sys
import traceback
from datetime import datetime
from pathlib import Path

import numpy as np
import scipy
import yaml

ROOT = Path(__file__).resolve().parents[1]


def sha_bytes(value):
    return hashlib.sha256(value).hexdigest()


def plain(v):
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, np.generic):
        return v.item()
    if isinstance(v, Path):
        return str(v)
    raise TypeError(type(v).__name__)


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, default=plain))
    tmp.replace(path)


class Run:
    """One directory per run, with one recoverable record per experiment."""

    def __init__(self, cfg, args):
        self.cfg = cfg
        self.id = args.run_id
        self.resume = args.resume
        self.path = ROOT / "results" / self.id
        self.report = ROOT / "reports" / self.id
        self.fig = ROOT / "figures" / self.id
        self.data = self.path / "data"
        self.records = self.path / "records"
        self.calibration_id = None
        self.code_id = sha_bytes(
            b"".join(p.read_bytes() for p in sorted((ROOT / "em_hkc").glob("*.py")))
        )
        self.config_id = sha_bytes(json.dumps(cfg, sort_keys=True).encode())
        log_path = self.path / "manifest.json"
        if self.resume:
            self.manifest = json.loads(log_path.read_text())
            if (
                self.manifest["code_id"] != self.code_id
                or self.manifest["configuration_id"] != self.config_id
            ):
                raise ValueError(
                    "Use a fresh run name after changing the code or configuration."
                )
        else:
            if self.path.exists():
                raise FileExistsError(
                    f"{self.path} already exists. Select a new run name or use --resume."
                )
            self.manifest = dict(
                run_id=self.id,
                code_id=self.code_id,
                configuration_id=self.config_id,
                python=sys.version,
                numpy=np.__version__,
                scipy=scipy.__version__,
            )
        for folder in [self.path, self.report, self.fig, self.data, self.records]:
            folder.mkdir(parents=True, exist_ok=True)
        dump(log_path, self.manifest)
        (self.path / "frozen_config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))

    def log(self, message):
        line = f"{datetime.now().isoformat(timespec='seconds')} {message}"
        print(line, flush=True)
        with (self.path / "run.log").open("a") as f:
            f.write(line + "\n")

    def freeze(self, validation):
        self.prior_id = validation["prior_and_dense"]["prior"]["prior_id"]
        self.manifest.update(prior_id=self.prior_id, validated=validation["passed"])
        dump(self.path / "manifest.json", self.manifest)

    def case(self, key, fn, metadata):
        metadata = dict(metadata)
        metadata.setdefault(
            "calibration_id",
            self.calibration_id if metadata.get("experiment") == "exp4" else None,
        )
        path = self.records / (key + ".json")
        if self.resume and path.exists():
            q = json.loads(path.read_text())
            if (
                q.get("code_id") == self.code_id
                and q.get("configuration_id") == self.config_id
                and q.get("prior_id") == metadata.get("prior_id")
                and q.get("data_id") == metadata.get("data_id")
                and q.get("calibration_id") == metadata.get("calibration_id")
                and q.get("status") == "success"
            ):
                return q
        if path.exists():
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            history = self.data / "attempt_history"
            history.mkdir(exist_ok=True)
            shutil.copy(path, history / (key + "_" + stamp + "_record.json"))
            for suffix in [".npz", "_iterations.json"]:
                previous = self.data / (key + suffix)
                if previous.exists():
                    shutil.copy(previous, history / (key + "_" + stamp + suffix))
        common = dict(
            case_id=key,
            experiment=None,
            method=None,
            alpha_u=None,
            alpha_theta=None,
            graph_id=None,
            mesh=None,
            status="pending",
            code_id=self.code_id,
            configuration_id=self.config_id,
            data_id=None,
            prior_id=None,
            numerical_backend=None,
            precision=None,
            iterations=None,
        )
        common.update(metadata)
        try:
            common.update(fn())
        except KeyboardInterrupt:
            common.update(status="interrupted", reason="KeyboardInterrupt during this case")
            dump(path, common)
            raise
        except Exception as exc:
            common.update(
                status="implementation_or_solver_failure",
                reason=str(exc),
                traceback=traceback.format_exc(),
            )
        dump(path, common)
        self.log(key + " " + common["status"])
        return common

    def save_solution(self, key, model, sol):
        values = solution_arrays(sol)
        values.update(
            state_scale=model.space.scale if hasattr(model, "space") else np.ones(model.n),
            state_order=model.space.alpha if hasattr(model, "space") else 1,
            subdivisions=model.space.ns if hasattr(model, "space") else model.ns,
            kappa=model.space.kappa if hasattr(model, "space") else np.nan,
        )
        np.savez_compressed(self.data / (key + ".npz"), **values)
        dump(self.data / (key + "_iterations.json"), sol.history)


def solution_arrays(sol, prefix=""):
    result = {prefix + "x": sol.x, prefix + "lambda": sol.lam}
    for name in ["x_lo", "lam_lo", "mu", "mu_lo", "eta_f", "eta_f_lo", "r_f", "r_f_lo"]:
        value = getattr(sol, name, None)
        result[prefix + name] = (
            np.asarray(value)
            if value is not None
            else (
                np.zeros_like(sol.x)
                if name == "x_lo"
                else np.zeros_like(sol.lam)
                if name == "lam_lo"
                else np.empty(0)
            )
        )
    return result


def state_arrays(states):
    result = {}
    for k, s in enumerate(states):
        result.update(solution_arrays(s, prefix=f"load{k}_"))
    return result
