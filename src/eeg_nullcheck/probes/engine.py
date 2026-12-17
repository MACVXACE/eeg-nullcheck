"""Fold execution, feature caching and permutation nulls (SPEC §4.2, NC-11, NC-25). LOCKED at Gate 2.

Cache levels (pipelines.cache_plan):
  L1  stateless per-epoch prefix (EpochBandpass, LogPSD, Covariances): computed once for every
      epoch of an input array, before any split; memory + optional disk (results/cache).
  L2  unsupervised fitted steps (TangentSpace, StandardScaler): fitted per fold on that fold's
      training epochs only; train/test outputs reused across label permutations.
  Tail  supervised steps: refit for every fold and every permutation.

Every fit of an L2 or tail step is logged (rows used to fit vs rows predicted) when
record_fits=True, so the hygiene tests can prove that train and test never overlap.

Determinism across n_jobs: Accelerate (macOS BLAS) takes alignment-dependent code paths, so the same
lbfgs fit on the same values can differ in the last bits when the input buffer sits at a different
address (joblib memmaps arrays at 16-byte alignment). Every supervised fit therefore sees its inputs
at page alignment (`aligned`), in the parent process and in workers alike.

Memory: L1 is computed in chunks of L1_CHUNK epochs (stateless per-epoch steps, so the output is
bit-identical to one whole-array call) to bound transient copies. With cache_dir set, L1 is written
straight to disk and held as a read-only memmap instead of a second in-RAM copy.
"""

from __future__ import annotations

import hashlib
import warnings
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from joblib import Parallel, delayed
from numpy.typing import NDArray
from sklearn.base import clone
from sklearn.exceptions import ConvergenceWarning
from sklearn.pipeline import make_pipeline

from eeg_nullcheck import __version__
from eeg_nullcheck.core.splits import Fold
from eeg_nullcheck.core.stats import make_rng
from eeg_nullcheck.pipelines import cache_plan

IntArray = NDArray[np.int64]


@dataclass(frozen=True)
class FitEvent:
    probe: str
    fold: str
    fit_rows: IntArray
    predict_rows: IntArray


@dataclass
class FoldFeatures:
    """L2 outputs for one fold (or the L1 inputs when there is no L2 step)."""

    fold: Fold
    train: Any
    test: Any


@dataclass
class Predictions:
    pred: NDArray[Any]               # aligned to all epochs; meaningful where tested
    tested: NDArray[np.bool_]
    n_convergence_warnings: int = 0


PAGE_ALIGN = 16384   # arm64 macOS page; whole-array allocations are page-aligned
L1_CHUNK = 2048      # epochs; a multiple of 2048 keeps every epoch's offset mod PAGE_ALIGN unchanged


def aligned(a: Any) -> Any:
    """Return a C-contiguous numeric ndarray whose data starts on a PAGE_ALIGN boundary (copy only if
    needed, values unchanged). Non-arrays and object arrays are returned as-is."""
    if not isinstance(a, np.ndarray) or a.dtype.hasobject:
        return a
    if a.flags.c_contiguous and a.ctypes.data % PAGE_ALIGN == 0:
        return a
    buf = np.empty(a.nbytes + PAGE_ALIGN, dtype=np.uint8)
    off = (-buf.ctypes.data) % PAGE_ALIGN
    out = buf[off:off + a.nbytes].view(a.dtype).reshape(a.shape)
    out[...] = a
    return out


def _count_convergence(caught: list[warnings.WarningMessage]) -> int:
    return sum(1 for w in caught if issubclass(w.category, ConvergenceWarning))


def _fit_predict_tail(tail: list[Any], f_train: Any, y_train: NDArray[Any], f_test: Any
                      ) -> tuple[NDArray[Any], int]:
    """Clone + fit the supervised tail, predict; count ConvergenceWarnings (never silenced: they
    are recorded and reported per probe)."""
    est = make_pipeline(*[clone(s) for s in tail]) if len(tail) > 1 else clone(tail[0])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        est.fit(aligned(f_train), y_train)
        pred = est.predict(aligned(f_test))
    return np.asarray(pred), _count_convergence(caught)


@dataclass
class Engine:
    seed: int
    n_jobs: int = 1
    cache_dir: Path | None = None
    record_fits: bool = False
    fit_log: list[FitEvent] = field(default_factory=list)
    _l1: dict[str, Any] = field(default_factory=dict)

    # ------------------------------------------------------------------ L1
    @staticmethod
    def _digest(X: NDArray[Any], prefix: list[Any]) -> str:
        h = hashlib.sha256()
        h.update(f"{__version__}|{X.shape}|{X.dtype}|{[repr(s) for s in prefix]}".encode())
        h.update(np.ascontiguousarray(X).data)
        return h.hexdigest()[:32]

    def l1(self, X: NDArray[Any], prefix: list[Any]) -> Any:
        """Stateless prefix output for every epoch of X (identity if there is no prefix)."""
        if not prefix:
            return X
        key = self._digest(X, prefix)
        if key in self._l1:
            return self._l1[key]
        path = self.cache_dir / f"l1_{key}.npy" if self.cache_dir is not None else None
        if path is not None and not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".tmp.npy")
            self._l1_chunked(X, prefix, tmp)
            tmp.replace(path)
        Z = np.load(path, mmap_mode="r") if path is not None else self._l1_chunked(X, prefix, None)
        self._l1[key] = Z
        return Z

    @staticmethod
    def _l1_chunked(X: NDArray[Any], prefix: list[Any], out_path: Path | None) -> NDArray[Any]:
        """Apply the stateless prefix to X in chunks of L1_CHUNK epochs, into RAM or a .npy file."""
        out: NDArray[Any] | None = None
        for a in range(0, len(X), L1_CHUNK):
            Z = X[a:a + L1_CHUNK]
            for step in prefix:
                Z = clone(step).transform(Z)
            Z = np.asarray(Z)
            if out is None:
                shape = (len(X), *Z.shape[1:])
                out = (np.lib.format.open_memmap(out_path, mode="w+", dtype=Z.dtype, shape=shape)
                       if out_path is not None else np.empty(shape, dtype=Z.dtype))
            out[a:a + len(Z)] = Z
        assert out is not None
        if isinstance(out, np.memmap):
            out.flush()
        return out

    # ------------------------------------------------------------------ L2
    def fold_features(self, Z: Any, unsup: list[Any], folds: list[Fold], probe: str) -> list[FoldFeatures]:
        out = []
        for f in folds:
            if not unsup:
                out.append(FoldFeatures(f, Z[f.train], Z[f.test]))
                continue
            pipe = make_pipeline(*[clone(s) for s in unsup])
            pipe.fit(Z[f.train])
            self._log(probe, f.name, f.train, f.test)
            out.append(FoldFeatures(f, pipe.transform(Z[f.train]), pipe.transform(Z[f.test])))
        return out

    def _log(self, probe: str, fold: str, fit_rows: IntArray, predict_rows: IntArray) -> None:
        if self.record_fits:
            self.fit_log.append(FitEvent(probe, fold, np.array(fit_rows), np.array(predict_rows)))

    # ------------------------------------------------------------------ public
    def prepare(self, X: NDArray[Any], estimator: Any, folds: list[Fold], probe: str
                ) -> tuple[list[FoldFeatures], list[Any]]:
        prefix, unsup, tail = cache_plan(estimator)
        Z = self.l1(X, prefix)
        return self.fold_features(Z, unsup, folds, probe), tail

    def predict(self, feats: list[FoldFeatures], tail: list[Any], y: NDArray[Any], n_epochs: int,
                probe: str) -> Predictions:
        pred = np.empty(n_epochs, dtype=object)
        tested = np.zeros(n_epochs, dtype=bool)
        n_warn = 0
        for ff in feats:
            p, w = _fit_predict_tail(tail, ff.train, y[ff.fold.train], ff.test)
            self._log(probe, ff.fold.name, ff.fold.train, ff.fold.test)
            if tested[ff.fold.test].any():
                raise ValueError(f"{probe}: epoch tested in more than one fold ({ff.fold.name})")
            pred[ff.fold.test] = p
            tested[ff.fold.test] = True
            n_warn += w
        return Predictions(pred, tested, n_warn)

    def permutation_null(self, feats: list[FoldFeatures], tail: list[Any], n_epochs: int,
                         permute: Callable[[np.random.Generator], NDArray[Any]],
                         score: Callable[[NDArray[Any], Predictions], float],
                         n_perm: int, probe: str) -> tuple[NDArray[np.float64], int]:
        """Null distribution: for each k, y_perm = permute(make_rng(seed, probe, 'perm', k)); refit
        the tail on y_perm and score predictions against y_perm. Deterministic for any n_jobs.

        `permute` and `score` must be picklable (module-level callables, e.g. probes.nulls). Feature
        arrays are passed as arguments so joblib memory-maps them once instead of pickling per task.
        """
        trains = [ff.train for ff in feats]
        tests = [ff.test for ff in feats]
        tr_idx = [ff.fold.train for ff in feats]
        te_idx = [ff.fold.test for ff in feats]
        results = Parallel(n_jobs=self.n_jobs)(
            delayed(_perm_one)(k, self.seed, probe, permute, score, tail, trains, tests, tr_idx, te_idx, n_epochs)
            for k in range(n_perm))
        null = np.array([r[0] for r in results], dtype=np.float64)
        return null, int(sum(r[1] for r in results))


def _perm_one(k: int, seed: int, probe: str, permute: Callable[[np.random.Generator], NDArray[Any]],
              score: Callable[[NDArray[Any], Predictions], float], tail: list[Any], trains: list[Any],
              tests: list[Any], tr_idx: list[IntArray], te_idx: list[IntArray], n_epochs: int
              ) -> tuple[float, int]:
    y_perm = permute(make_rng(seed, probe, "perm", k))
    pred = np.empty(n_epochs, dtype=object)
    tested = np.zeros(n_epochs, dtype=bool)
    n_warn = 0
    for f_tr, f_te, i_tr, i_te in zip(trains, tests, tr_idx, te_idx, strict=True):
        p, w = _fit_predict_tail(tail, f_tr, y_perm[i_tr], f_te)
        pred[i_te] = p
        tested[i_te] = True
        n_warn += w
    return score(y_perm, Predictions(pred, tested, n_warn)), n_warn
