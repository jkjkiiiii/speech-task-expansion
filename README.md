# Speech task expansion

When a speech assessment gains another task, how much does discrimination improve over a specified reference, where does it finish, and how much does it decline from the best intermediate value?

This repository implements two complementary evaluations from task-level probabilities. One chooses a task set independently at each budget. The other fixes a starting pair and task order within each training fold, then compares eleven ways of combining the available scores. The [protocol](docs/protocol.md) gives the split logic, penalties and interpretation.

## Run a synthetic example

Use Python 3.12 in a clean virtual environment. From the repository root, run

```sh
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m examples.demo
```

The example simulates nested probability matrices. It prints the selected order, eleven method names, a 14 by 5 prediction shape and numerical replay checks for a six-task example. To install the package for use in another project, run `python -m pip install .` in the same environment.

## Score one outer split

```python
from examples.demo import fixture
from speech_tasks import evaluate_split
from speech_tasks.analysis import predict_budgets

data = fixture(k=6)
budgets, pairs = predict_budgets(
    data["train"], data["test"], data["labels"], data["tokens"]
)
paths, models, checks = evaluate_split(**data)
print(pairs[(0, 1)]["reference_index"])
print(paths["score_only"].shape)
```

The evaluation interface takes training labels only. `train` and `test` contain one probability per participant and task, in the same task order. `tokens` contains training token counts for tie breaking. For each middle fold, supply its training and validation indices and newly fitted score matrices as shown in [the example](examples/demo.py). The outer test set stays outside every selection and tuning step.

The numerical proposal, adoption, stacking and weighted fusion kernels were factored out of the analysis scripts. Portable array interfaces replace project-specific data readers and prediction caches. The budget and statistics modules implement the selection and estimation rules separately. The general [CogTask-CI toolkit](https://github.com/jkjkiiiii/cogtask-ci) is maintained separately.

## Compare held-out trajectories

After pooling outer-fold predictions within each partition, align participants and stack each method into an array of shape `(participants, partitions, budgets)`. Use `speech_tasks.statistics.trajectory_summary` for a single method. For paired comparisons call `speech_tasks.analysis.expansion_contrasts(predictions, labels)` with a dictionary containing `score_only`, `convex`, `stacking` and `fixed_025`. It reports adaptive residual updating minus each comparator. A positive difference in final AUROC and a negative difference in decline favor the adaptive rule. The default uses 20,000 participant draws and Bonferroni intervals for twelve comparisons across two cohorts. Use separate calls for the two cohorts.

## Data and reuse

Only implementation code and synthetic examples are included. Reproducing cohort-specific estimates requires separately authorized data, upstream preprocessing, fitted task predictions and the original split assignments. This package starts at the prediction stage. It does not download corpora, fit the upstream speech models, or provide a clinical decision tool.

Access to [PARLO](https://talkbank.org/dementia/access/German/PARLO.html) and [PROCESS-2](https://huggingface.co/datasets/CognoSpeak/PROCESS-2) is governed by their respective providers. Keep all participant-level inputs, predictions and fitted states in the authorized environment. Do not post them in issues or pull requests.

For reproducibility, cite the [versioned release](https://github.com/jkjkiiiii/speech-task-expansion/releases/tag/v1.0.0) and commit hash used. This repository grants no license to either dataset. No separate software license has been assigned to this release.
