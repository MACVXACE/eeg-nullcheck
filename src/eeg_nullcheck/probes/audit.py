"""audit(): the universal researcher entry point (SPEC §2.1). LOCKED at Gate 2."""

from __future__ import annotations

import hashlib
import platform
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.base import clone

from eeg_nullcheck import __version__
from eeg_nullcheck.config import LOCKED_CONFIG, locked
from eeg_nullcheck.container import AuditDataset
from eeg_nullcheck.core import verdicts
from eeg_nullcheck.core.splits import Fold, honest_split, infer_claim, infer_fit_scope, naive_split
from eeg_nullcheck.errors import EstimatorIncompatible
from eeg_nullcheck.pipelines import make_ts_lr
from eeg_nullcheck.probes import p1_split, p2_resplit, p3_identity, p4_time, p5_prestim, p6_nonneural
from eeg_nullcheck.probes.context import AuditContext
from eeg_nullcheck.probes.engine import Engine
from eeg_nullcheck.probes.result import AuditResult, ProbeResult
from eeg_nullcheck.probes.scoring import per_subject_scores, score

PROBES = {"P1": p1_split.run, "P2": p2_resplit.run, "P3": p3_identity.run,
          "P4": p4_time.run, "P5": p5_prestim.run, "P6": p6_nonneural.run}


def _check_estimator(est: Any) -> Any:
    if not (hasattr(est, "fit") and hasattr(est, "predict")):
        raise EstimatorIncompatible(f"{type(est).__name__} lacks fit/predict")
    try:
        return clone(est)
    except Exception as exc:
        raise EstimatorIncompatible(f"sklearn.base.clone failed: {type(exc).__name__}: {exc}") from exc


def _user_folds(ds: AuditDataset, cv: Any, fit_scope: str, seed: int) -> tuple[list[Fold], str]:
    y, n = np.asarray(ds.y), ds.n_epochs
    if cv is None:
        return naive_split(ds.meta, y, fit_scope, seed), "Naive shuffled 5-fold (common practice)"  # type: ignore[arg-type]
    subj = ds.meta["subject"].astype(str).to_numpy()
    if isinstance(cv, Sequence) and not hasattr(cv, "split"):
        folds = []
        for i, (tr, te) in enumerate(cv):
            tr, te = np.asarray(tr, dtype=np.int64), np.asarray(te, dtype=np.int64)
            if len(np.intersect1d(tr, te)) or tr.min() < 0 or te.max() >= n:
                raise EstimatorIncompatible(f"user fold {i}: overlapping or out-of-range indices")
            units = np.unique(subj[np.concatenate([tr, te])])
            folds.append(Fold(tr, te, str(units[0]) if len(units) == 1 else "pooled", f"user/{i}"))
        return folds, f"user-supplied fold list ({len(folds)} folds)"
    if not hasattr(cv, "split"):
        raise EstimatorIncompatible("cv must be a scikit-learn splitter or a list of (train, test) index pairs")
    folds = []
    if fit_scope == "pooled":
        for i, (tr, te) in enumerate(cv.split(np.zeros(n), y, subj)):
            folds.append(Fold(np.asarray(tr, np.int64), np.asarray(te, np.int64), "pooled", f"user/{i}"))
    else:
        for s in np.unique(subj):
            idx = np.flatnonzero(subj == s).astype(np.int64)
            for i, (tr, te) in enumerate(cv.split(np.zeros(len(idx)), y[idx], ds.run_key[idx])):
                folds.append(Fold(idx[tr], idx[te], str(s), f"user/{s}/{i}"))
    return folds, f"user splitter {cv!r} ({'pooled' if fit_scope == 'pooled' else 'within each subject'})"


NEEDS_HEADLINE = {"P2", "P3", "P5", "P6"}


def build_context(ds: AuditDataset, estimator: Any = None, cv: Any = None, claim: str = "auto",
                  fit_scope: str = "auto", n_permutations: int | None = None, random_state: int | None = None,
                  n_jobs: int = 1, cache_dir: str | Path | None = None, record_fits: bool = False
                  ) -> tuple[AuditContext, list[str]]:
    """Resolve scopes, splits and the engine. Defaults are the locked oracle; overrides are returned
    as deviations."""
    cfg = locked()
    deviations: list[str] = []
    seed = int(cfg["seed"]) if random_state is None else int(random_state)
    if random_state is not None and seed != int(cfg["seed"]):
        deviations.append(f"random_state={seed} (locked: {cfg['seed']})")
    n_perm = int(cfg["stats"]["n_perm_estimator"]) if n_permutations is None else int(n_permutations)
    if n_permutations is not None and n_perm != int(cfg["stats"]["n_perm_estimator"]):
        deviations.append(f"n_permutations={n_perm} (locked: {cfg['stats']['n_perm_estimator']})")
    est = _check_estimator(make_ts_lr(seed) if estimator is None else estimator)
    label_scope = ds.label_scope
    auto_claim = infer_claim(ds.meta, label_scope)
    if claim == "auto":
        claim = auto_claim
    elif claim != auto_claim:
        deviations.append(f"claim={claim} (auto: {auto_claim})")
    auto_scope = infer_fit_scope(label_scope)
    if fit_scope == "auto":
        fit_scope = auto_scope
    elif fit_scope != auto_scope:
        deviations.append(f"fit_scope={fit_scope} (auto: {auto_scope})")
    user_folds, user_name = _user_folds(ds, cv, fit_scope, seed)
    engine = Engine(seed, n_jobs, Path(cache_dir) if cache_dir else None, record_fits)
    ctx = AuditContext(
        ds=ds, estimator=est, engine=engine, seed=seed, n_perm_estimator=n_perm,
        n_perm_cheap=int(cfg["stats"]["n_perm_cheap"]), bootstrap_b=int(cfg["stats"]["bootstrap_b"]),
        ci=(float(cfg["stats"]["ci"][0]), float(cfg["stats"]["ci"][1])),
        label_scope=label_scope, claim=claim, fit_scope=fit_scope,  # type: ignore[arg-type]
        user_folds=user_folds, honest_folds=honest_split(ds.meta, np.asarray(ds.y), claim, seed),  # type: ignore[arg-type]
        user_split_name=user_name,
    )
    return ctx, deviations


def compute_headline(ctx: AuditContext) -> dict[str, Any]:
    """Fit the user's estimator under the user split; score with a subject-level bootstrap CI."""
    t0 = time.perf_counter()
    feats, tail = ctx.engine.prepare(ctx.ds.eeg, ctx.estimator, ctx.user_folds, "headline")
    ctx.headline_preds = ctx.engine.predict(feats, tail, ctx.y, ctx.ds.n_epochs, "headline")
    ctx.headline_table = ctx.table(ctx.headline_preds)
    ctx.headline = score(ctx.headline_table, ctx.fit_scope)
    ctx.headline_ci = ctx.bootstrap_ci(ctx.headline_table, "headline")
    return {"score": ctx.headline, "ci": list(ctx.headline_ci), "chance": ctx.chance,
            "n_tested": int(ctx.headline_preds.tested.sum()),
            "n_convergence_warnings": ctx.headline_preds.n_convergence_warnings,
            "per_subject": per_subject_scores(ctx.headline_table), "runtime_s": time.perf_counter() - t0}


def audit(ds: AuditDataset, estimator: Any = None, cv: Any = None, claim: str = "auto",
          fit_scope: str = "auto", n_permutations: int | None = None, random_state: int | None = None,
          probes: str | Sequence[str] = "all", n_jobs: int = 1, cache_dir: str | Path | None = None,
          record_fits: bool = False) -> AuditResult:
    """Run the NullCheck probes on `ds` with `estimator` under the user split `cv`.

    Defaults are the locked oracle. Any override (random_state, n_permutations, claim, fit_scope)
    is listed in AuditResult.deviations and shown in the report. The headline is fitted only if a
    requested probe needs it (P2, P3, P5, P6).
    """
    ctx, deviations = build_context(ds, estimator, cv, claim, fit_scope, n_permutations, random_state,
                                    n_jobs, cache_dir, record_fits)
    wanted = list(PROBES) if probes == "all" else list(probes)
    unknown = [p for p in wanted if p not in PROBES]
    if unknown:
        raise ValueError(f"unknown probes {unknown}; choose from {list(PROBES)}")
    headline: dict[str, Any] = {}
    if NEEDS_HEADLINE & set(wanted):
        headline = compute_headline(ctx)
    results: dict[str, ProbeResult] = {name: PROBES[name](ctx) for name in wanted}
    state, not_scored = verdicts.summary({k: r.verdict for k, r in results.items()})
    honest = dict(results["P2"].metrics) if "P2" in results else {}
    return AuditResult(
        dataset=ds.summary(), provenance=ds.provenance,
        scopes={"label_scope": ctx.label_scope, "claim": ctx.claim, "fit_scope": ctx.fit_scope},
        estimator=repr(ctx.estimator), user_split=ctx.user_split_name, headline=headline,
        honest={k: honest.get(k) for k in ("honest", "honest_ci", "gap_pp", "gap_ci_pp", "honest_split")},
        probes=results, summary_state=state, not_scored=not_scored,
        oracle={"locked_config_sha256": hashlib.sha256(LOCKED_CONFIG.read_bytes()).hexdigest(),
                "seed": ctx.seed, "n_perm_estimator": ctx.n_perm_estimator, "n_perm_cheap": ctx.n_perm_cheap,
                "bootstrap_b": ctx.bootstrap_b, "version": __version__,
                "python": platform.python_version(), "n_jobs": n_jobs},
        deviations=deviations,
    )
