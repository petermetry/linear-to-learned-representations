# Predictions for Experiment A (item 1)

I wrote these predictions on 26 November 2026, before training any model and before computing
any result on a test split. They rely only on the description of the generator
(`data/manifest.json`, `generate_data.py`) and the preview of the training data. The wording
was tidied on 3 December 2026; none of the predictions changed.

## What an affine rule can express

linear: the labels come from the affine rule 1{x1 + 0.6 x2 - 0.15 > 0}, and the generator
rejects samples with |x1 + 0.6 x2 - 0.15| < 0.2, so there is a margin. Standardization is an
invertible affine map, so an affine rule in standardized coordinates can still represent the
generating rule exactly, and zero error is possible on every split.

xor: with this generator the Bayes rule is 1{x1 x2 < 0}. Its boundary is the two coordinate
axes, which is not affine, and its error is about 10.1% (the 10% label flips plus a few points
that cross into the wrong quadrant). A single half-plane can cut off at most one of the four
clusters, so the best it can do is about 30% error on the population; a rule that is almost
constant gets about 50%. An affine rule cannot represent this task well.

circles: the Bayes rule is a circle of radius about 0.95, with about 5% error from the label
flips. A half-plane can at best separate a slice of the outer ring from everything else, which
gives roughly 35% or more error on the population. An affine rule cannot represent this task
well either.

## What I expect from the optimizer (separately from the model class)

Logistic regression has a convex, smooth objective on standardized inputs, and its step size of
0.1 is below 1/L, so I expect gradient descent to decrease the objective at every step. On linear
with lambda = 0 the data are strictly separable and there is no finite minimizer: the weights
should keep growing during the 1000 updates even though the error is already close to zero. On
xor and circles I expect the cross-entropy minimizer to be close to a constant predictor, with
error near 50%. The surrogate loss does not have to find the best half-plane for the 0-1 loss, so
this failure can be worse than the 30% and 35% limits above.

The ReLU network has a nonconvex objective. With h = 2 I expect the outcome to depend on the
seed. Two ReLU units can form a diagonal band, which suits xor, but they cannot form a bounded
region, which is what circles needs. With h = 16 I expect errors close to the noise level on both
nonlinear tasks, as long as 1000 full-gradient steps at rate 0.05 are enough. That step budget is
the main risk on the optimizer side.

The linear SVM should behave like logistic regression: close to zero error on linear, and poor
on xor and circles.
