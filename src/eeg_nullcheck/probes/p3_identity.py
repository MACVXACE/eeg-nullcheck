"""P3 — Identity probe and Identity-Lookup shortcut (SPEC §4.1, NC-04, NC-11). LOCKED at Gate 2."""

from __future__ import annotations

import time
import warnings
from typing import Any

import numpy as np
from joblib import Parallel, delayed
from numpy.typing import NDArray
from sklearn.base import clone
from sklearn.exceptions import ConvergenceWarning
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from eeg_nullcheck.core import verdicts
from eeg_nullcheck.core.stats import derive_int_seed, make_rng, p_value, permute_labels_by_subject
from eeg_nullcheck.pipelines import make_lr, make_psd_lr
from eeg_nullcheck.probes.context import AuditContext
from eeg_nullcheck.probes.engine import aligned
from eeg_nullcheck.probes.result import ProbeResult
from eeg_nullcheck.probes.scoring import count_table, score


def _identity_fold(f_tr: Any, f_te: Any, subj_tr: NDArray[Any], seed: int) -> tuple[NDArray[Any], int]:
    model = make_pipeline(StandardScaler(), make_lr(seed))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        model.fit(aligned(f_tr), subj_tr)
        pred = model.predict(aligned(f_te))
    return np.asarray(pred), sum(1 for w in caught if issubclass(w.category, ConvergenceWarning))


def _lookup_ba(y_true: NDArray[Any], lookup: NDArray[Any], seen: NDArray[np.bool_], classes: list[Any]) -> float:
    one = np.zeros(len(y_true), dtype=object)  # single pseudo-subject: pooled balanced accuracy
    one[:] = "all"
    return score(count_table(y_true, lookup, seen, one, classes), "pooled")


def run(ctx: AuditContext) -> ProbeResult:
    t0 = time.perf_counter()
    subj, y, n = ctx.subject, ctx.y, ctx.ds.n_epochs
    seen = np.zeros(n, dtype=bool)
    for f in ctx.user_folds:
        train_subj = set(np.unique(subj[f.train]).tolist())
        seen[f.test] = np.isin(subj[f.test], list(train_subj))
    tested = np.zeros(n, dtype=bool)
    for f in ctx.user_folds:
        tested[f.test] = True
    seen_fraction = float(seen.sum() / max(1, tested.sum()))
    base: dict[str, Any] = {"seen_fraction": seen_fraction, "label_scope": ctx.label_scope}

    if ctx.label_scope == "subject" and seen_fraction == 0.0:
        return ProbeResult("P3", verdicts.p3_lookup(float("nan"), ctx.headline, ctx.chance, 1.0, 0.0, "subject"),
                           metrics=base, runtime_s=time.perf_counter() - t0)
    if ctx.label_scope == "trial" and ctx.fit_scope == "per-subject":
        return ProbeResult("P3", verdicts.na("labels vary within subject"),
                           metrics={**base, "subject_id": "not applicable to per-subject models"},
                           runtime_s=time.perf_counter() - t0)

    est = ctx.estimator
    source = "estimator[:-1] (the decoder's own features)"
    if not (isinstance(est, Pipeline) and len(est.steps) >= 2):
        est = make_psd_lr(ctx.seed)
        source = "psd-lr feature steps (estimator is not a >=2-step Pipeline)"
    feats, tail = ctx.engine.prepare(ctx.ds.eeg, est, ctx.user_folds, "P3")
    sup = tail[:-1]
    f_trains, f_tests = [], []
    for ff in feats:
        f_tr, f_te = ff.train, ff.test
        if sup:  # supervised feature steps (e.g. CSP) are fitted on task labels of the training fold only
            pipe = make_pipeline(*[clone(s) for s in sup]).fit(f_tr, y[ff.fold.train])
            ctx.engine._log("P3", ff.fold.name, ff.fold.train, ff.fold.test)
            f_tr, f_te = pipe.transform(f_tr), pipe.transform(f_te)
        f_trains.append(f_tr)
        f_tests.append(f_te)
        ctx.engine._log("P3/identity", ff.fold.name, ff.fold.train, ff.fold.test)
    out = Parallel(n_jobs=ctx.engine.n_jobs)(
        delayed(_identity_fold)(f_trains[i], f_tests[i], subj[ff.fold.train],
                                derive_int_seed(ctx.seed, "P3", ff.fold.name))
        for i, ff in enumerate(feats))
    pred_subj = np.empty(n, dtype=object)
    n_warn = 0
    for (p, w), ff in zip(out, feats, strict=True):
        pred_subj[ff.fold.test] = p
        n_warn += w
    id_acc = float(np.mean(pred_subj[seen] == subj[seen])) if seen.any() else float("nan")
    n_train_subj = float(np.mean([len(np.unique(subj[f.train])) for f in ctx.user_folds]))
    uniq = np.unique(subj)
    confusion = {"subjects": uniq.tolist(), "counts": np.zeros((len(uniq), len(uniq)), dtype=int)}
    if seen.any():
        ti, pi = np.searchsorted(uniq, subj[seen]), np.searchsorted(uniq, pred_subj[seen].astype(str))
        np.add.at(confusion["counts"], (ti, pi), 1)
    metrics = {**base, "identity_feature_source": source, "subject_id_accuracy": id_acc,
               "subject_id_chance": 1.0 / n_train_subj, "subject_confusion": confusion}

    if ctx.label_scope != "subject":
        return ProbeResult("P3", verdicts.na("labels vary within subject"), metrics=metrics,
                           n_convergence_warnings=n_warn, runtime_s=time.perf_counter() - t0)

    # lookup: predicted subject -> that subject's training label (constant per subject)
    label_of = {s: y[subj == s][0] for s in uniq.tolist()}
    lookup = np.array([label_of.get(s) for s in pred_subj], dtype=object)
    classes = list(ctx.classes)
    observed = _lookup_ba(y, lookup, seen, classes)
    s_index = np.searchsorted(uniq, pred_subj[seen].astype(str))
    first_idx = np.array([np.flatnonzero(subj == s)[0] for s in uniq.tolist()])
    null = np.empty(ctx.n_perm_cheap)
    for k in range(ctx.n_perm_cheap):
        y_perm = permute_labels_by_subject(y, subj, make_rng(ctx.seed, "P3", "perm", k))
        perm_label = np.asarray(y_perm[first_idx], dtype=object)
        lk = np.empty(n, dtype=object)
        lk[seen] = perm_label[s_index]
        null[k] = _lookup_ba(y, lk, seen, classes)   # NC-11: against the UNPERMUTED y_true
    p = p_value(null, observed)
    v = verdicts.p3_lookup(observed, ctx.headline, ctx.chance, p, seen_fraction, ctx.label_scope)
    return ProbeResult("P3", v, metrics={**metrics, "lookup_accuracy": observed, "lookup_p": p,
                                         "headline": ctx.headline},
                       null=null.tolist(), n_convergence_warnings=n_warn, runtime_s=time.perf_counter() - t0)
