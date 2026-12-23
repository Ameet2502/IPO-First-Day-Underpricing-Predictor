"""Model registry: one place that says which model runs, built from what,
and whether it is allowed to run.

`register()` refuses to train unless the frozen spec still matches the code
and the training data (src.holdout.verify_spec). It saves the fitted model,
a metadata file with every hash and number a validator needs, and an entry
in models/registry.json. `load_champion()` refuses to load a model whose
artefact no longer matches its recorded hash, or whose spec no longer
matches the code.

Status workflow (every change goes to the governance log):
  CANDIDATE -> SHADOW -> LIMITED -> ACTIVE, and any of them -> REVIEW / BLOCKED.
  LIMITED and ACTIVE need sign-off by someone other than the model owner,
  so the developer cannot validate their own model.
"""
from __future__ import annotations

import hashlib
import json
import math
import platform
import warnings
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
import scipy
import sklearn

from .. import holdout as hold
from .. import model as m
from .config import SPEC_PATH, get_paths, load_config
from .domain import DomainChecker
from .ledger import Ledger, utc_now

STATUSES = ("CANDIDATE", "SHADOW", "LIMITED", "ACTIVE", "REVIEW", "BLOCKED")
CAN_PREDICT = ("SHADOW", "LIMITED", "ACTIVE")
NEEDS_INDEPENDENT_SIGNOFF = ("LIMITED", "ACTIVE")


class RegistryError(RuntimeError):
    pass


def _file_sha(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def conformal_half_width(abs_residuals, alpha: float) -> float:
    """Split-conformal quantile with the finite-sample correction: the
    ceil((n+1)(1-alpha))-th smallest absolute out-of-fold residual. Infinite
    when n is too small for the requested coverage."""
    r = np.sort(np.asarray(abs_residuals, float))
    n = len(r)
    k = math.ceil((n + 1) * (1 - alpha))
    return float("inf") if k > n else float(r[k - 1])


def _versions() -> dict:
    return {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
            "scipy": scipy.__version__, "scikit-learn": sklearn.__version__, "joblib": joblib.__version__}


def _read_index(paths) -> dict:
    if paths.registry_index.exists():
        return json.loads(paths.registry_index.read_text())
    return {"champion": None, "models": {}}


def _write_index(paths, idx: dict) -> None:
    paths.registry_index.write_text(json.dumps(idx, indent=2))


def training_matrix(train: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    X = train[list(m.BASELINE_FEATURES)].apply(pd.to_numeric, errors="coerce")
    if X.isna().any().any():
        bad = train.loc[X.isna().any(axis=1), "ticker"].tolist()
        raise RegistryError(f"training rows with missing features (refusing to impute): {bad}")
    return X.astype(float), train["day1_return"].astype(float)


def register(note: str = "", cfg: dict | None = None) -> dict:
    cfg = cfg or load_config()
    paths = get_paths()
    spec = json.loads(SPEC_PATH.read_text())
    train = m.load_dataset()
    problems = hold.verify_spec(spec, train)
    if problems:
        raise RegistryError("refusing to train: frozen spec does not match\n  - " + "\n  - ".join(problems))

    X, y = training_matrix(train)
    factory = m.gpr_ard_factory(list(m.BASELINE_FEATURES), n_restarts=int(spec["n_restarts_optimizer"]))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pipe = factory()
        pipe.fit(X, y)
        loo_pred, loo_std = m.loocv_predict_gpr(X, y, factory)

    resid = np.abs(y.to_numpy() - loo_pred)
    alpha = float(cfg["uncertainty"]["conformal_alpha"])
    half = conformal_half_width(resid, alpha)
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    q2 = float(1 - np.sum((y.to_numpy() - loo_pred) ** 2) / ss_tot)
    line = np.polyfit(X["price_revision_pct"].to_numpy(), y.to_numpy(), 1)
    kern = pipe.named_steps["gpr"].kernel_
    length_scales = [float(v) for v in np.atleast_1d(kern.k1.k2.length_scale)]

    created = datetime.now(timezone.utc)
    model_id = f"gp6-v{spec['version']}-{spec['spec_sha256'][:8]}-{created.strftime('%Y%m%dT%H%M%SZ')}"
    mdir = paths.registry_dir / model_id
    mdir.mkdir(parents=True, exist_ok=False)
    joblib.dump(pipe, mdir / "model.joblib")

    holdout_summary = None
    if hold.REPORT_PATH.exists():
        hr = json.loads(hold.REPORT_PATH.read_text())
        holdout_summary = {k: hr.get(k) for k in (
            "spec_sha256", "n_holdout_deals", "r2_os_vs_training_mean", "r2_os_bootstrap_ci95",
            "spearman_rho", "spearman_one_sided_p", "mae_model", "mae_benchmark", "verdict", "scored_at_utc")}

    meta = {
        "model_id": model_id,
        "created_at_utc": created.isoformat(timespec="seconds"),
        "note": note,
        "owner": cfg["model"]["owner"],
        "validator": cfg["model"]["validator"],
        "intended_use": cfg["model"]["intended_use"],
        "spec_path": str(SPEC_PATH.relative_to(SPEC_PATH.parents[1])),
        "spec_sha256": spec["spec_sha256"],
        "training_data_sha256": spec["training_data"]["data_sha256"],
        "features": list(m.BASELINE_FEATURES),
        "fitted_kernel": str(kern),
        "ard_length_scales": dict(zip(m.BASELINE_FEATURES, length_scales)),
        "library_versions": _versions(),
        "training": {
            "n": int(len(y)),
            "tickers": train["ticker"].tolist(),
            "X": X.round(10).to_dict(orient="list"),
            "y": [float(v) for v in y],
            "benchmark_mean_return": float(y.mean()),
        },
        "validation": {"loocv_q2": q2, "loocv_pred": [float(v) for v in loo_pred],
                       "loocv_std": [float(v) for v in loo_std]},
        "conformal": {"alpha": alpha, "n_calibration": int(len(resid)), "half_width": half,
                      "abs_residuals": [float(v) for v in resid]},
        "simple_rule": {"feature": "price_revision_pct", "slope": float(line[0]), "intercept": float(line[1])},
        "domain": DomainChecker.fit(X, cfg["domain"]).to_dict(),
        "holdout": holdout_summary,
    }
    meta["artefact_sha256"] = _file_sha(mdir / "model.joblib")
    (mdir / "metadata.json").write_text(json.dumps(meta, indent=2))

    idx = _read_index(paths)
    first = idx["champion"] is None
    status = cfg["model"]["initial_status"] if first else "CANDIDATE"
    idx["models"][model_id] = {"status": status, "created_at_utc": meta["created_at_utc"],
                               "metadata_sha256": _file_sha(mdir / "metadata.json")}
    if first:
        idx["champion"] = model_id
    _write_index(paths, idx)
    Ledger(paths.governance_log).append("register", {
        "model_id": model_id, "status": status, "champion": first, "spec_sha256": spec["spec_sha256"],
        "artefact_sha256": meta["artefact_sha256"], "note": note})
    return {"model_id": model_id, "status": status, "champion": first, "loocv_q2": q2,
            "conformal_half_width": half}


def load_model(model_id: str) -> tuple[object, dict, list[str]]:
    paths = get_paths()
    idx = _read_index(paths)
    if model_id not in idx["models"]:
        raise RegistryError(f"unknown model {model_id}")
    mdir = paths.registry_dir / model_id
    meta_path, art = mdir / "metadata.json", mdir / "model.joblib"
    if _file_sha(meta_path) != idx["models"][model_id]["metadata_sha256"]:
        raise RegistryError(f"{model_id}: metadata.json was changed after registration")
    meta = json.loads(meta_path.read_text())
    if _file_sha(art) != meta["artefact_sha256"]:
        raise RegistryError(f"{model_id}: model artefact does not match its recorded hash")
    spec = json.loads(SPEC_PATH.read_text())
    if spec.get("spec_sha256") != meta["spec_sha256"]:
        raise RegistryError(f"{model_id}: built from a different frozen spec than the one in configs/")
    problems = hold.verify_spec(spec, m.load_dataset())
    if problems:
        raise RegistryError("frozen spec no longer matches the code or data\n  - " + "\n  - ".join(problems))
    warn = []
    now = _versions()
    for lib, v in meta["library_versions"].items():
        if now.get(lib) != v:
            warn.append(f"{lib} {now.get(lib)} differs from training environment {v}")
    return joblib.load(art), meta, warn


def champion_id() -> str:
    idx = _read_index(get_paths())
    if not idx["champion"]:
        raise RegistryError("no champion registered: run `python -m src.production register`")
    return idx["champion"]


def status_of(model_id: str) -> str:
    return _read_index(get_paths())["models"][model_id]["status"]


def set_status(model_id: str, status: str, by: str, note: str, cfg: dict | None = None,
               make_champion: bool = False) -> dict:
    cfg = cfg or load_config()
    status = status.upper()
    if status not in STATUSES:
        raise RegistryError(f"status must be one of {STATUSES}")
    if not by.strip() or not note.strip():
        raise RegistryError("a status change needs a name (--by) and a reason (--note)")
    if status in NEEDS_INDEPENDENT_SIGNOFF and by.strip().lower() == cfg["model"]["owner"].strip().lower():
        raise RegistryError(f"{status} needs sign-off by someone other than the model owner "
                            f"({cfg['model']['owner']}): the developer cannot validate their own model")
    paths = get_paths()
    idx = _read_index(paths)
    if model_id not in idx["models"]:
        raise RegistryError(f"unknown model {model_id}")
    old = idx["models"][model_id]["status"]
    idx["models"][model_id]["status"] = status
    if make_champion:
        idx["champion"] = model_id
    _write_index(paths, idx)
    entry = Ledger(paths.governance_log).append("status_change", {
        "model_id": model_id, "from": old, "to": status, "by": by, "note": note,
        "champion": idx["champion"] == model_id})
    return entry["payload"]


def describe() -> dict:
    paths = get_paths()
    idx = _read_index(paths)
    gov_ok, gov_bad, gov_n = Ledger(paths.governance_log).verify()
    return {"index": idx, "governance_log": {"ok": gov_ok, "first_broken": gov_bad, "entries": gov_n},
            "checked_at_utc": utc_now()}
