"""A deterministic test fixture. No fitted models, speech, or study data are read."""

import numpy as np
from scipy.special import expit
from sklearn.model_selection import StratifiedKFold
from speech_tasks import evaluate_split


def fixture(k=3):
    """Simulate nested prediction arrays directly for a single outer split."""
    rng = np.random.default_rng(41)
    labels = np.tile([0, 1], 45)
    signal = rng.normal(size=(len(labels), k)) + labels[:, None] * np.linspace(
        0.2, 0.8, k
    )

    def scores(index):
        return expit(signal[index] + rng.normal(0, 0.25, size=signal[index].shape))

    folds = StratifiedKFold(5, shuffle=True, random_state=71)
    middle = [
        dict(
            train_index=ti, validation_index=vi, train=scores(ti), validation=scores(vi)
        )
        for ti, vi in folds.split(signal, labels)
    ]
    return dict(
        train=scores(slice(None)),
        test=expit(rng.normal(size=(14, k))),
        labels=labels,
        tokens=rng.integers(1, 120, signal.shape),
        middle=middle,
        seed=123,
    )


if __name__ == "__main__":
    probs, state, checks = evaluate_split(**fixture(6))
    print("Synthetic inputs only")
    print("Task indices", state["original"]["pair"] + state["original"]["order"])
    print("Held-out rows by budget", probs["hold"].shape)
    print("Methods", ", ".join(sorted(probs)))
    print("Replay checks", checks)
