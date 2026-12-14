"""Apply selections to held-out rows and report the planned direction of contrasts."""

from itertools import combinations
import numpy as np

from .budget import reference_and_gain_at_k2, select_independent_budgets
from .expansion import _prob
from .statistics import paired_stratified_bootstrap


def predict_budgets(train, test, labels, tokens):
    """Score fixed budgets and every pair against its training-selected reference.

    Returns held-out probabilities, never training AUROCs. Pool corresponding
    predictions over the outer test folds before computing discrimination.
    """
    train, test = _prob(train, "train"), _prob(test, "test")
    if train.shape[1] != test.shape[1] or train.shape[1] < 2 or tokens is None:
        raise ValueError(
            "Use matched columns for at least two tasks and supply training token counts"
        )
    choices = select_independent_budgets(train, labels, token_counts=tokens)
    by_budget = {
        k: test[:, choice["indices"]].mean(axis=1) for k, choice in choices.items()
    }
    by_pair = {}
    for pair in combinations(range(test.shape[1]), 2):
        reference = reference_and_gain_at_k2(train, labels, pair)["reference_index"]
        by_pair[pair] = dict(
            pair=test[:, pair].mean(axis=1),
            reference=test[:, reference],
            reference_index=reference,
        )
    return by_budget, by_pair


def expansion_contrasts(predictions, labels, *, n_boot=20000, seed=2026111810):
    """Adaptive residual updating minus each comparator, for one cohort.

    Input trajectories are participant x partition x budget. Use separately
    for two cohorts. The interval accounts for three comparators, two outcomes
    and two cohorts (12 two-sided comparisons). Shared weights pair participants
    across methods. Seed and count match the larger stability analysis.
    """
    results = {}
    for name in ("convex", "stacking", "fixed_025"):
        result = paired_stratified_bootstrap(
            predictions[name],
            {"score_only": predictions["score_only"]},
            labels,
            n_boot=n_boot,
            seed=seed,
            confidence=1.0 - 0.05 / 12,
        )
        results[name] = result["contrasts"]["score_only"]
    return results
