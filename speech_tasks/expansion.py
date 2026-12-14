"""Construct a matched expansion path for one outer split."""

from numbers import Integral
import numpy as np
from .fusion import Adoption, choose_pair, fit_block, raw_path


def _prob(x, name, shape=None):
    x = np.asarray(x, dtype=float)
    if x.ndim != 2 or not x.size or (shape is not None and x.shape != shape):
        raise ValueError(
            f"{name} has invalid shape {x.shape}, expected {shape or 'a nonempty matrix'}"
        )
    if not np.isfinite(x).all() or (x < 0).any() or (x > 1).any():
        raise ValueError(f"{name} must contain finite probabilities in [0, 1]")
    return x


def _index(x, n):
    x = np.asarray(x)
    if (
        x.ndim != 1
        or not len(x)
        or x.dtype.kind not in "iu"
        or x.min() < 0
        or x.max() >= n
        or len(np.unique(x)) != len(x)
    ):
        raise ValueError("Each index must contain distinct valid row positions")
    return x.astype(int)


def evaluate_split(train, test, labels, tokens, middle, *, seed, pair=None):
    """Estimate 11 trajectories for one disjoint outer train/test split.

    train is an n x k matrix of out-of-fold (OOF) training probabilities.
    test is an m x k matrix of predictions for the held-out participants.
    labels (n,) and token counts (n,k) apply to the training set only.
    Each middle fold supplies train_index, validation_index, train and validation.
    Refit the base learner inside each middle fold to construct both matrices.
    The caller must enforce participant isolation before creating the arrays.
    Pass a fold-local starting pair to replay a previously selected pair.
    The seed is the integer seed for the first adoption stage in this split.

    Returns probabilities by method (m x (k-1)), fitted state and replay checks.
    Column zero corresponds to the starting pair. Do not publish fitted states.
    """
    tr = _prob(train, "train")
    te = _prob(test, "test")
    n, k = tr.shape
    y = np.asarray(labels)
    tok = np.asarray(tokens, dtype=float)
    if k < 3 or te.shape[1] != k:
        raise ValueError("Use the same three or more tasks in both matrices")
    if y.shape != (n,) or not np.isin(y, [0, 1]).all() or np.unique(y).size != 2:
        raise ValueError("Training labels must contain exactly two classes, 0 and 1")
    y = y.astype(int)
    if (
        tok.shape != tr.shape
        or not np.isfinite(tok).all()
        or (tok < 0).any()
        or (tok != np.floor(tok)).any()
    ):
        raise ValueError(
            "Provide nonnegative integer token counts for every training task"
        )
    if not isinstance(seed, Integral) or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    if pair is None:
        pair = choose_pair(tr, y, tok)
    else:
        pair = _index(pair, k).tolist()
        if len(pair) != 2:
            raise ValueError("The starting pair must have two distinct task indices")
    blocks = []
    nested = np.full((n, k - 1), np.nan)
    seen = np.zeros(n, dtype=bool)
    for fold in middle:
        ti = _index(fold["train_index"], n)
        vi = _index(fold["validation_index"], n)
        if len(ti) + len(vi) != n or np.intersect1d(ti, vi).size or seen[vi].any():
            raise ValueError(
                "Middle folds must partition training rows with no overlap"
            )
        if np.unique(y[ti]).size != 2:
            raise ValueError("Middle training labels must contain both classes")
        seen[vi] = True
        mt = _prob(fold["train"], "middle train", (len(ti), k))
        mv = _prob(fold["validation"], "middle validation", (len(vi), k))
        blocks.append(
            dict(
                train=mt,
                validation=mv,
                labels=y[ti],
                validation_index=vi,
                train_index=ti,
            )
        )
    if not seen.all():
        raise ValueError(
            "Every training row must appear in exactly one validation fold"
        )
    for block in blocks:
        ti = block["train_index"]
        start = choose_pair(block["train"], y[ti], tok[ti])
        path, model = raw_path(block["train"], block["validation"], y[ti], start)
        nested[block["validation_index"]] = path
        block["original"] = model
    _, outer = raw_path(tr, te, y, pair)
    current = nested[:, 0].copy()
    adopters = []
    for stage, increment in enumerate(np.diff(nested, axis=1).T):
        head = Adoption().fit(current, increment, y, int(seed) + stage)
        current = head.predict(current, increment)
        adopters.append(head.dump())
    pred, state, checks = fit_block(
        dict(
            train=tr,
            test=te,
            labels=y,
            original=dict(outer=outer, adopters=adopters),
            middle=blocks,
        )
    )
    pred["score_only"] = pred.pop("score_replay")
    pred["equal"] = np.column_stack(
        [te[:, pair + outer["order"][:j]].mean(1) for j in range(k - 1)]
    )
    pred["hold"] = np.repeat(pred["equal"][:, [0]], k - 1, axis=1)
    if len(pred) != 11:
        raise RuntimeError("Unexpected method count")
    for method, p in pred.items():
        _prob(p, method, (len(te), k - 1))
        if not np.array_equal(p[:, 0], pred["hold"][:, 0]):
            raise RuntimeError("Inconsistent starting pair")
    return pred, state, checks
