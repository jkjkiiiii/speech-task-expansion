# From task probabilities to a matched comparison

## Scope and units

A row is a participant. Columns follow a single task order fixed at input. Larger probabilities indicate the positive class. Analyze cohorts separately. Keep all tasks and sessions of a participant in the same partition. Researchers are responsible for checking identity, cohort membership and access rights in their own environment.

A budget counts tasks. Recording time, word count and task count measure different aspects of burden. The input token counts resolve ties. They do not make the comparison time matched.

## Outer split

1. Split by participant. Fit preprocessing, vocabulary and the task-specific learners inside the training data. Obtain cross-fitted probabilities for the training rows and separately score the held-out rows.
2. In each middle fold of the outer training set, repeat the entire upstream procedure. Generate fresh out-of-fold probabilities for the middle training set and score the middle validation set. Slicing the outer training probabilities would allow the validation participants to influence the middle training scores.
3. Supply the middle arrays in the exact order of their zero-based row indices relative to the outer training set. Each validation row must appear once. The wrapper checks positions, shapes and values. Numeric arrays alone cannot establish subject independence or verify the upstream fits.
4. Select the pair with the highest training AUROC of its mean probabilities, breaking ties by lower median summed token count and then task indices. Alternatively, supply the pair already selected inside that outer training set. Order the remaining tasks by decreasing single-task training AUROC and then column index. Repeat selection separately in each middle fold.
5. For each rule, save the predictions on the outer test rows at all budgets. Pool the held-out rows of all folds in their original participant order before computing each partition's AUROC. Use the same row order across partitions and methods.

## Eleven rules on the same path

| Output | Update after the starting pair |
| --- | --- |
| hold | Retain the initial pair score at every stage |
| equal | Average probabilities for all acquired tasks |
| convex | Class-balanced log loss with nonnegative weights summing to one and shrinkage toward uniform weights |
| stacking | Penalized logistic regression on standardized task logits with an unpenalized intercept |
| score_only | Residual logit increment with an adaptive adoption fraction |
| fixed_010, fixed_025, fixed_050 | Apply a fixed fraction of each residual increment |
| residual_full | Apply each residual increment in full |
| nores_adaptive, nores_full | Remove the regression on previous tasks and use adaptive or full adoption |

All start with the same mean probability. The weighted and stacked models select penalties at each budget using middle validation predictions. The selection order is higher pooled AUROC, lower class-balanced log loss, then larger penalty. The penalty grids and numerical tolerances are in speech_tasks/fusion.py.

For residual proposals, regress a new task's clipped logit on the available task logits with an intercept and ridge penalty. Scale the residual by the larger of one and the new logit's training standard deviation. Fit a scalar coefficient by class-balanced logistic loss with a quadratic penalty. The nominal proposal path uses full updates. Adoption fractions scale increments from this path without refitting previous steps. Exact duplicate columns trigger a zero proposal.

At each adaptive step, compare the current state against the full proposed increment using 500 class-stratified bootstrap draws on the middle validation predictions. The fraction of strict wins gives a candidate weight. Retain it only if the fractional update improves the training AUROC by more than 1e-12. This is a selection rule. Held-out discrimination can decline.

## Interpreting the trajectories

Distinguish final AUROC, gain relative to the specified reference and decline from the highest AUROC along the same path. Compute peak minus final within each partition, then average. Taking the maximum of a mean curve answers a different question. With three tasks, there is only one addition after the starting pair.

Resample participants together across methods, partitions and budgets, separately within each class. Uncertainty calculated from fixed predictions is conditional on the existing fits and paths. Repeated partitions reuse participants. Neither repeated partitions nor more bootstrap draws constitute new cohorts.

The example arrays are simulated. They illustrate the software interface and carry no scientific estimates.
