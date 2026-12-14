"""Independent fixed-budget task selection from training-side OOF scores.

This module implements the task-set part of the manuscript's budget design.
It is deliberately separate from :mod:`speech_tasks.expansion`: each budget
is selected independently from all subsets of that size, rather than by
extending a shared starting pair or path.

Only training-side out-of-fold (OOF) probabilities and training labels are
used here.  For the manuscript's exact tie rule, ``token_counts`` contains
the training token count for every row and task.  The public results are
plain dictionaries so they can be serialized without exposing participant
identifiers or private paths.
"""

from itertools import combinations

import numpy as np
from sklearn.metrics import roc_auc_score


def _validate_probabilities(probabilities, labels):
    """Validate and normalize the public training-input contract."""
    p = np.asarray(probabilities, dtype=float)
    y = np.asarray(labels)
    if p.ndim != 2 or p.shape[0] == 0 or p.shape[1] == 0:
        raise ValueError("probabilities must be a non-empty 2-D matrix")
    if y.ndim != 1 or y.shape[0] != p.shape[0]:
        raise ValueError("labels must be a vector with one value per row")
    if not np.isfinite(p).all() or (p < 0).any() or (p > 1).any():
        raise ValueError("probabilities must be finite values in [0, 1]")
    if not np.isin(y, [0, 1]).all() or np.unique(y).size != 2:
        raise ValueError("labels must contain both binary classes, coded 0 and 1")
    return p, y.astype(int, copy=False)


def _validate_names(task_names, n_tasks):
    if task_names is None:
        return tuple(range(n_tasks))
    names = tuple(task_names)
    if len(names) != n_tasks or len(set(names)) != n_tasks:
        raise ValueError("task_names must be unique and match the task columns")
    return names


def _validate_token_counts(token_counts, shape):
    if token_counts is None:
        return None
    counts = np.asarray(token_counts, dtype=float)
    if counts.shape != shape:
        raise ValueError("token_counts must have the same shape as probabilities")
    if (
        not np.isfinite(counts).all()
        or (counts < 0).any()
        or (counts != np.floor(counts)).any()
    ):
        raise ValueError("token_counts must be finite nonnegative integers")
    return counts


def _auc(labels, scores):
    """AUROC with sklearn's standard half-credit handling for score ties."""
    return float(roc_auc_score(labels, scores))


def _result(indices, probabilities, labels, names, token_counts, *, basis, tie_break):
    idx = tuple(int(i) for i in indices)
    score = probabilities[:, idx].mean(axis=1)
    burden = None
    if token_counts is not None and len(idx) >= 2:
        burden = float(np.median(token_counts[:, idx].sum(axis=1)))
    task_values = tuple(names[i] for i in idx)
    return {
        "k": len(idx),
        "indices": idx,
        "task_indices": idx,
        "tasks": task_values,
        "auroc": _auc(labels, score),
        "median_summed_token_burden": burden,
        "selection_basis": basis,
        "tie_break": tie_break,
    }


def select_task_set(
    probabilities,
    labels,
    k,
    token_counts=None,
    *,
    training_token_counts=None,
    task_names=None,
):
    """Select one task set at a fixed budget using training OOF predictions.

    Parameters
    ----------
    probabilities : array-like, shape (n_training_rows, n_tasks)
        Training-side OOF task probabilities.  No held-out/test values are
        accepted or needed.
    labels : array-like, shape (n_training_rows,)
        Binary training labels (0/1).
    k : int
        Number of tasks in the independently selected set.
    token_counts : array-like, optional
        Training token counts with the same shape as ``probabilities``.  If
        supplied, ties for k >= 2 use the lower median row-wise sum, exactly
        as specified in the manuscript.  If omitted, fixed column order is
        used after AUROC; the returned ``tie_break`` records this limitation.
    training_token_counts : array-like, optional
        Explicit keyword alias for ``token_counts``.
    task_names : sequence, optional
        Public labels for task columns; column order remains the fixed tie
        order.

    Returns
    -------
    dict
        Selected indices/tasks, training OOF AUROC, burden (when supplied),
        and the tie rule used.  Every budget call is independent; no path is
        inferred from another budget.
    """
    if token_counts is not None and training_token_counts is not None:
        raise ValueError("provide only one of token_counts or training_token_counts")
    counts_input = (
        training_token_counts if training_token_counts is not None else token_counts
    )
    p, y = _validate_probabilities(probabilities, labels)
    n_tasks = p.shape[1]
    names = _validate_names(task_names, n_tasks)
    counts = _validate_token_counts(counts_input, p.shape)
    if isinstance(k, (bool, np.bool_)) or not isinstance(k, (int, np.integer)):
        raise ValueError("k must be an integer")
    k = int(k)
    if k < 1 or k > n_tasks:
        raise ValueError("k must be between 1 and the number of tasks")

    candidates = []
    for subset in combinations(range(n_tasks), k):
        score = _auc(y, p[:, subset].mean(axis=1))
        if k == 1:
            # The manuscript uses fixed task order for exact single-task ties.
            key = (-score, subset)
        elif counts is None:
            # Without counts this is a documented reduced contract, not the
            # exact burden-aware procedure.
            key = (-score, subset)
        else:
            burden = float(np.median(counts[:, subset].sum(axis=1)))
            key = (-score, burden, subset)
        candidates.append((key, subset))
    chosen = min(candidates, key=lambda item: item[0])[1]

    if k == 1:
        rule = "AUROC, then fixed task order"
    elif counts is None:
        rule = "AUROC, then fixed task order (token burden not supplied)"
    else:
        rule = "AUROC, then lower median summed training-token burden, then fixed task order"
    return _result(
        chosen,
        p,
        y,
        names,
        counts,
        basis="training OOF AUROC",
        tie_break=rule,
    )


def select_independent_budgets(
    probabilities,
    labels,
    budgets=None,
    token_counts=None,
    *,
    training_token_counts=None,
    task_names=None,
    full_budget=None,
):
    """Select task sets independently for several fixed budgets.

    ``full_budget`` (default: the number of task columns) is treated as the
    prespecified full battery, matching the manuscript.  Other requested
    budgets enumerate all subsets independently, so selected sets need not be
    nested.  The returned mapping is keyed by integer budget.
    """
    if token_counts is not None and training_token_counts is not None:
        raise ValueError("provide only one of token_counts or training_token_counts")
    counts_input = (
        training_token_counts if training_token_counts is not None else token_counts
    )
    p, y = _validate_probabilities(probabilities, labels)
    names = _validate_names(task_names, p.shape[1])
    counts = _validate_token_counts(counts_input, p.shape)
    n_tasks = p.shape[1]
    if full_budget is None:
        full_budget = n_tasks
    if (
        isinstance(full_budget, (bool, np.bool_))
        or not isinstance(full_budget, (int, np.integer))
        or not 1 <= int(full_budget) <= n_tasks
    ):
        raise ValueError("full_budget must be an integer between 1 and n_tasks")
    full_budget = int(full_budget)
    if budgets is None:
        requested = tuple(range(1, n_tasks + 1))
    else:
        requested = tuple(budgets)
        if not requested:
            raise ValueError("budgets must not be empty")
        if any(
            isinstance(k, (bool, np.bool_))
            or not isinstance(k, (int, np.integer))
            or not 1 <= int(k) <= n_tasks
            for k in requested
        ):
            raise ValueError("budgets must contain integers from 1 through n_tasks")
        requested = tuple(int(k) for k in requested)
        if len(set(requested)) != len(requested):
            raise ValueError("budgets must contain each requested k at most once")

    results = {}
    for k in requested:
        if k == full_budget:
            results[k] = _result(
                tuple(range(n_tasks)),
                p,
                y,
                names,
                counts,
                basis="prespecified full battery",
                tie_break="prespecified task order",
            )
        else:
            results[k] = select_task_set(
                p,
                y,
                k,
                counts,
                task_names=names,
            )
    return results


def reference_and_gain_at_k2(probabilities, labels, pair, *, task_names=None):
    """Return a k=2 pair's training reference AUROC and reference-relative gain.

    The reference is the constituent task with the higher training OOF
    AUROC.  Exact ties use fixed column order, as in the manuscript's pair
    analysis.  This is a descriptive training-side calculation; it is not an
    outer-test estimate and does not perform nested expansion.
    """
    p, y = _validate_probabilities(probabilities, labels)
    names = _validate_names(task_names, p.shape[1])
    pair_values = tuple(pair)
    if len(pair_values) != 2:
        raise ValueError("pair must contain exactly two task indices")
    if any(
        isinstance(i, (bool, np.bool_))
        or not isinstance(i, (int, np.integer))
        or not 0 <= int(i) < p.shape[1]
        for i in pair_values
    ) or int(pair_values[0]) == int(pair_values[1]):
        raise ValueError("pair must contain two distinct valid task indices")
    pair_indices = tuple(int(i) for i in pair_values)
    constituent = tuple(_auc(y, p[:, i]) for i in pair_indices)
    # max on (AUROC, -column index) makes ties favor the earlier task.
    ref_position = max(range(2), key=lambda pos: (constituent[pos], -pair_indices[pos]))
    reference_index = pair_indices[ref_position]
    pair_score = _auc(y, p[:, pair_indices].mean(axis=1))
    reference_score = constituent[ref_position]
    return {
        "k": 2,
        "pair_indices": pair_indices,
        "pair_tasks": tuple(names[i] for i in pair_indices),
        "constituent_aurocs": constituent,
        "reference_index": reference_index,
        "reference_task": names[reference_index],
        "reference_auroc": reference_score,
        "pair_auroc": pair_score,
        "gain": pair_score - reference_score,
        "reference_rule": "higher training OOF constituent AUROC, then fixed task order",
    }


# Descriptive aliases make the small public component convenient to reuse
# without changing the explicit semantics above.
select_budget = select_task_set
independent_budget_selection = select_independent_budgets
pair_reference_gain = reference_and_gain_at_k2
k2_reference_gain = reference_and_gain_at_k2


__all__ = [
    "select_task_set",
    "select_budget",
    "select_independent_budgets",
    "independent_budget_selection",
    "reference_and_gain_at_k2",
    "pair_reference_gain",
    "k2_reference_gain",
]
