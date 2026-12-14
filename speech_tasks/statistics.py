"""Paired statistics for fixed-path speech-task expansion.

The functions in this module operate only on arrays supplied by the caller.
They do not read files, retain participant identifiers, or depend on any
project-specific cohort names.  Scores are expected to have shape
``(subjects, repeats, budgets)``.  A budget is the position on a fixed
expansion path; it is not a cross-validation fold.

The implementation follows the expansion analysis estimands used in the
manuscript: AUROC is calculated separately for every repeat and budget,
repeat AUROCs are then averaged, and peak-to-final decline is calculated
within each repeat before averaging.  Participant bootstrap resampling is
stratified by the binary label and is shared by every arm in a contrast.
Tied positive/negative scores receive half credit.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np


__all__ = [
    "trajectory_summary",
    "summarize_trajectory",
    "paired_stratified_bootstrap",
    "paired_bootstrap_contrasts",
]


def _validate_scores(
    scores: Any, labels: Any, *, name: str = "scores"
) -> tuple[np.ndarray, np.ndarray]:
    """Return validated score and label arrays without exposing identifiers."""
    values = np.asarray(scores, dtype=float)
    y = np.asarray(labels)
    if values.ndim != 3 or not values.size:
        raise ValueError(f"{name} must have shape (subjects, repeats, budgets)")
    if values.shape[1] < 1 or values.shape[2] < 1:
        raise ValueError(f"{name} must contain at least one repeat and one budget")
    if y.ndim != 1 or y.shape[0] != values.shape[0]:
        raise ValueError("labels must be one-dimensional with one entry per subject")
    if not np.isfinite(values).all():
        raise ValueError(f"{name} contains non-finite scores")
    if not np.isin(y, (0, 1)).all():
        raise ValueError("labels must contain only binary values 0 and 1")
    if not np.any(y == 1) or not np.any(y == 0):
        raise ValueError("labels must contain at least one subject in each class")
    return values, y.astype(np.int8, copy=False)


def _auroc_with_ties(labels: np.ndarray, scores: np.ndarray) -> float:
    """Compute AUROC as a ranking probability, awarding half credit to ties."""
    positive = scores[labels == 1]
    negative = scores[labels == 0]
    # The pairwise form is deliberately explicit: it documents the tie rule
    # and avoids depending on a project-specific metric implementation.
    comparisons = positive[:, None] - negative[None, :]
    return float(
        (np.sum(comparisons > 0) + 0.5 * np.sum(comparisons == 0)) / comparisons.size
    )


def _trajectory_auroc(scores: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Return AUROC with shape ``(repeats, budgets)``."""
    repeats, budgets = scores.shape[1:]
    result = np.empty((repeats, budgets), dtype=float)
    for repeat in range(repeats):
        for budget in range(budgets):
            result[repeat, budget] = _auroc_with_ties(labels, scores[:, repeat, budget])
    return result


def _metrics(auroc: np.ndarray) -> tuple[float, float, np.ndarray]:
    """Return final AUROC, mean within-repeat decline, and declines by repeat."""
    final_by_repeat = auroc[:, -1]
    decline_by_repeat = np.max(auroc, axis=1) - final_by_repeat
    return (
        float(np.mean(final_by_repeat)),
        float(np.mean(decline_by_repeat)),
        decline_by_repeat,
    )


def trajectory_summary(scores: Any, labels: Any) -> dict[str, Any]:
    """Summarize a participant-level fixed expansion trajectory.

    Parameters
    ----------
    scores:
        Numeric array of shape ``(n_subjects, n_repeats, n_budgets)``.
        Scores may be probabilities, logits, or any quantity whose ordering
        represents the positive class.
    labels:
        Binary array of shape ``(n_subjects,)`` with values 0 and 1.

    Returns
    -------
    dict
        A summary containing the per-repeat AUROC matrix,
        mean AUROC trajectory, final AUROC, per-repeat declines, and the
        mean peak-to-final decline.  Arrays are returned as NumPy arrays so
        callers can choose their own serialization format.
    """
    values, y = _validate_scores(scores, labels)
    auroc = _trajectory_auroc(values, y)
    final, decline, decline_by_repeat = _metrics(auroc)
    return {
        "n_subjects": int(values.shape[0]),
        "n_repeats": int(values.shape[1]),
        "n_budgets": int(values.shape[2]),
        "auroc_by_repeat": auroc,
        "mean_auroc": np.mean(auroc, axis=0),
        "final_auroc": final,
        "decline_by_repeat": decline_by_repeat,
        "peak_to_final_decline": decline,
    }


summarize_trajectory = trajectory_summary


def _pairwise_kernels(scores: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Return tie-aware kernels with shape ``(repeats, budgets, positives, negatives)``."""
    positive = scores[labels == 1]
    negative = scores[labels == 0]
    # (repeats, budgets, positive subjects, negative subjects)
    positive = positive.transpose(1, 2, 0)  # repeats, budgets, positive subjects
    negative = negative.transpose(1, 2, 0)  # repeats, budgets, negative subjects
    kernels = (
        (positive[..., :, None] > negative[..., None, :])
        + 0.5 * (positive[..., :, None] == negative[..., None, :])
    ).astype(float, copy=False)
    return kernels


def _bootstrap_weights(
    n_positive: int,
    n_negative: int,
    rng: np.random.Generator,
    n_draws: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Draw class-stratified multinomial participant weights."""
    positive = (
        rng.multinomial(n_positive, np.full(n_positive, 1.0 / n_positive), n_draws)
        / n_positive
    )
    negative = (
        rng.multinomial(n_negative, np.full(n_negative, 1.0 / n_negative), n_draws)
        / n_negative
    )
    return positive, negative


def _auc_from_weights(
    kernels: np.ndarray, positive_weights: np.ndarray, negative_weights: np.ndarray
) -> np.ndarray:
    """Evaluate a tie-aware kernel under bootstrap weights."""
    return np.einsum(
        "dp,rbpn,dn->drb", positive_weights, kernels, negative_weights, optimize=True
    )


def paired_stratified_bootstrap(
    control_scores: Any,
    candidate_scores: Mapping[str, Any],
    labels: Any,
    *,
    n_boot: int = 2000,
    seed: int | None = 2026111810,
    confidence: float = 0.95,
) -> dict[str, Any]:
    """Compare expansion arms with a stratified paired participant bootstrap.

    Parameters
    ----------
    control_scores:
        Control trajectory with shape ``(subjects, repeats, budgets)``.
    candidate_scores:
        Mapping from public arm names to trajectories with the same shape as
        ``control_scores``.  Names are copied only into the returned mapping;
        no participant-level identifiers are accepted or stored.
    labels:
        Binary participant labels.  Every arm is evaluated on the same
        subjects, so the resulting arm differences are paired.
    n_boot, seed:
        Number and seed of class-stratified participant draws.  ``seed=None``
        requests a fresh NumPy generator.
    confidence:
        Central percentile interval level, e.g. 0.95 for a 95% interval.

    Returns
    -------
    dict
        Observed summaries for the control and each candidate, plus for each
        candidate the paired estimate and percentile interval for final AUROC
        and for within-repeat peak-to-final decline.  Positive final contrasts
        favor the candidate; negative decline contrasts favor the candidate.
    """
    if not isinstance(candidate_scores, Mapping) or not candidate_scores:
        raise ValueError("candidate_scores must be a non-empty mapping")
    if isinstance(n_boot, bool) or int(n_boot) != n_boot or n_boot < 1:
        raise ValueError("n_boot must be a positive integer")
    n_boot = int(n_boot)
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be between 0 and 1")

    control, y = _validate_scores(control_scores, labels, name="control_scores")
    candidates: dict[str, np.ndarray] = {}
    for name, scores in candidate_scores.items():
        if not isinstance(name, str) or not name:
            raise ValueError("candidate names must be non-empty strings")
        if name == "control":
            raise ValueError("candidate name 'control' is reserved")
        values, candidate_labels = _validate_scores(
            scores, y, name=f"candidate {name!r}"
        )
        if values.shape != control.shape or not np.array_equal(candidate_labels, y):
            raise ValueError(
                "all candidate trajectories must match control shape and labels"
            )
        candidates[name] = values

    observed = {"control": trajectory_summary(control, y)}
    observed.update(
        {name: trajectory_summary(values, y) for name, values in candidates.items()}
    )

    rng = np.random.default_rng(seed)
    # Generate one stream of participant draws and apply it to every arm.
    # The positive multinomial is generated before the negative multinomial,
    # matching the original stability script.  The arrays are sliced below
    # so kernel evaluation remains chunked and bounded in working memory.
    n_positive, n_negative = int(np.sum(y == 1)), int(np.sum(y == 0))
    control_kernel = _pairwise_kernels(control, y)
    positive_weights, negative_weights = _bootstrap_weights(
        n_positive, n_negative, rng, n_boot
    )
    control_final = np.empty(n_boot, dtype=float)
    control_decline = np.empty(n_boot, dtype=float)
    candidate_final = {name: np.empty(n_boot, dtype=float) for name in candidates}
    candidate_decline = {name: np.empty(n_boot, dtype=float) for name in candidates}
    chunk_size = 256
    # Keep only one candidate kernel in memory at a time.  This matters when
    # a release consumer compares many arms or uses a 20,000-draw stability
    # run; all arms still use the same already-generated participant draws.
    for name, values in candidates.items():
        kernels = _pairwise_kernels(values, y)
        for start in range(0, n_boot, chunk_size):
            stop = min(start + chunk_size, n_boot)
            candidate_auc = _auc_from_weights(
                kernels, positive_weights[start:stop], negative_weights[start:stop]
            )
            candidate_final[name][start:stop] = candidate_auc[:, :, -1].mean(axis=1)
            candidate_decline[name][start:stop] = (
                np.max(candidate_auc, axis=2) - candidate_auc[:, :, -1]
            ).mean(axis=1)
    for start in range(0, n_boot, chunk_size):
        stop = min(start + chunk_size, n_boot)
        control_auc = _auc_from_weights(
            control_kernel, positive_weights[start:stop], negative_weights[start:stop]
        )
        control_final[start:stop] = control_auc[:, :, -1].mean(axis=1)
        control_decline[start:stop] = (
            np.max(control_auc, axis=2) - control_auc[:, :, -1]
        ).mean(axis=1)
    tail = (1.0 - confidence) / 2.0
    contrasts: dict[str, dict[str, Any]] = {}
    for name, values in candidates.items():
        final_draws = candidate_final[name] - control_final
        decline_draws = candidate_decline[name] - control_decline
        contrasts[name] = {
            "final_auroc": {
                "estimate": float(
                    observed[name]["final_auroc"] - observed["control"]["final_auroc"]
                ),
                "interval": [
                    float(x) for x in np.quantile(final_draws, [tail, 1.0 - tail])
                ],
            },
            "peak_to_final_decline": {
                "estimate": float(
                    observed[name]["peak_to_final_decline"]
                    - observed["control"]["peak_to_final_decline"]
                ),
                "interval": [
                    float(x) for x in np.quantile(decline_draws, [tail, 1.0 - tail])
                ],
            },
        }

    return {
        "n_boot": n_boot,
        "seed": None if seed is None else int(seed),
        "confidence": float(confidence),
        "observed": observed,
        "contrasts": contrasts,
    }


paired_bootstrap_contrasts = paired_stratified_bootstrap
