# From Linear Classifiers to Learned Representations

Machine Learning homework, 2026/2027. Peter John Badie METRY, matricola 2231721.

This repository has the code, the data, the saved results, the figures and the report. The
report is `report/report.pdf`, and its LaTeX source is `report/report.tex`.

## Datasets and results

![The three training sets](assets/dataset-preview.png)

The three training sets. In `linear` the classes are separated by a line with a margin, in `xor`
10% of the labels are flipped, and in `circles` 5% are flipped.

![Decision regions of the selected models](figures/decision_regions.png)

Figure 1. Decision regions of the selected models in the input plane, drawn over the training
points. The shaded areas are the predicted classes, the black curve is the learned boundary and
the dashed curve is the rule that generated the labels. Logistic regression and the linear SVM
get 48-50% test error on `xor` and `circles`. The network with 16 hidden units and logistic
regression on the hand-made features both reach the error of the generating rule: about 10.8%
on `xor` and 4.5% on `circles`.

![Training curves on xor](figures/training_curves_xor.png)

Figure 2. Training curves on `xor` for the selected logistic model and the three seeds of the
selected network (16 hidden units), over the 1000 updates. From left to right: the regularized
training objective, the validation cross-entropy, the training error and the validation error.
The dotted line is the error of the Bayes rule (9.96%).

![Networks with two hidden units trained for 10,000 updates](figures/supplementary_long_runs.png)

Figure 3. Networks with two hidden units trained ten times longer than the budget, as a check
(not used to select any model). On `xor`, seeds 0 and 2 stay at about 30% training error while
seed 1 gets to 12%. On `circles` all three seeds level off between 22% and 24%.

## Running it

From this folder (the one that contains `data/`), run

```
python run_all.py
```

The script takes no arguments and needs no manual steps. In order, it

1. checks the three data files against the SHA-256 hashes in `data/manifest.json` and validates
   every split (shapes, dtypes, finite inputs, labels in {0, 1});
2. runs the implementation checks of Section 4;
3. trains every configuration of Experiments A and B on the training split and evaluates it on
   the validation split only;
4. applies the selection rules and writes the result to `results/selection.json`, before the
   test arrays are read for the first time;
5. evaluates the selected models on the test splits (Experiment C) and writes the figures, the
   tables and the result files.

To rebuild the report afterwards you need LaTeX: `cd report` and then `latexmk -pdf report.tex`.
The figures come from `figures/`. The two tables are typed into `report.tex`; the script writes
the same tables to `results/table_main.tex` and `results/table_candidates.tex`, so after a rerun
the two can be compared.

## Software, machine and run time

| item | value |
|---|---|
| Python | 3.13.18 |
| NumPy | 2.5.3 |
| scikit-learn | 1.9.1 (only for `SVC(kernel="linear")`) |
| matplotlib | 3.11.2 |
| SciPy | 1.18.1 (needed by scikit-learn; my code does not import it) |
| OS | Linux-6.18.44-fc-v880-x86_64-with-glibc2.39 |
| CPU | Intel(R) Xeon(R) Processor @ 2.10GHz, 2 logical CPUs, 7 GB RAM |
| BLAS threads | 1 (`run_all.py` sets `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS` and `MKL_NUM_THREADS` to 1) |
| Total run time of `python run_all.py` | 253 s (about 4.2 min) |

Install the packages with `pip install -r requirements.txt`. Logistic regression, the network,
the preprocessing, the gradients and the training loops are written in NumPy, and the plots use
matplotlib, so nothing else is required.

The timings in the report were measured on the machine in the table. On another computer the
times will be different, but every other number should come out the same, because the arithmetic
is deterministic with one BLAS thread (every timing-only rerun reproduced the trained parameters
bit for bit).

## Data

`data/linear.npz`, `data/xor.npz` and `data/circles.npz` are the supplied files, unchanged. Each
has 6000 training, 2000 validation and 1000 test points. The script checks these hashes when it
starts:

```
linear.npz   ae349a9f17e415c8690826280f2d28ff801806be87ff70e145cdf701e64f1970
xor.npz      66140aa8f6081e7968d42249b75a9350d16929ed7e548db08739b0de399ac17f
circles.npz  8f2a6a0ccd11eae50015dac7122225267aa7a6d6e72830f277f03ac3ffb22f64
```

`load_data.py`, `generate_data.py`, `data/DATASET.md`, `data/manifest.json` and
`assets/dataset-preview.pdf` are also the supplied files and have not been modified. `assets/dataset-preview.png`
is a PNG copy of that preview for this README.
`run_all.py` imports the samplers in `generate_data.py` only to draw new Monte Carlo samples for
the reference error rates; those samples are never mixed with the supplied splits.

## Random seeds

All seeds are fixed in the code.

| use | seed |
|---|---|
| Network initialization (`np.random.default_rng(seed)`, a new generator for every (h, lambda, seed)) | 0, 1, 2 |
| Logistic regression | none (zero initialization) |
| Linear SVM (libsvm) | none (the solver is deterministic) |
| Random parameters for the gradient and evaluation checks (`mlhw/checks.py`) | 12345 |
| Monte Carlo reference samples (`mlhw/analysis.py`) | linear 9101, xor 9102, circles 9103 |
| Generation of the supplied data (for information) | linear 1101, xor 1102, circles 1103 |

## Protocol

The standardization is fitted on the training split only (`ddof=0`, with scale 1 for a constant
coordinate) and stored with each model. In Experiment B it is fitted again on the mapped training
features.

The objective is the mean binary cross-entropy (natural log) plus lambda times the sum of the
squared weights. Biases are not penalized, and ReLU'(0) = 0.

Every run does exactly 1000 full-gradient updates and keeps the last iterate, with no early
stopping. At every update, t = 0, ..., 1000, the script records the regularized training
objective, the unregularized training and validation cross-entropy, the training and validation
error, the gradient norm and the weight norm.

The grids are lambda in {0, 1e-3, 1e-2} with learning rate 0.1 and zero initialization for
logistic regression; h in {2, 16}, lambda in {0, 1e-3}, learning rate 0.05 and seeds 0, 1, 2 for
the network; and C in {0.1, 1, 10} for the SVM.

Selection uses the final validation error and the tie-breaking rules of Section 5.1, with the
mean over the three seeds for the network. Ties are compared on integer mistake counts, so they
are exact. A run whose loss or gradient becomes nonfinite is stopped and reported, and its
configuration cannot be selected; this never happened.

The dataset for the Experiment C training curves (`xor`) is set in the code (`CURVE_DATASET`)
and was chosen before any test result existed. `PREDICTIONS.md` has the Experiment A prediction,
written before training.

## Output files

All errors in the result files are fractions between 0 and 1 (the report shows percentages). In
the CSV and JSON files an empty cross-entropy field for the SVM means it does not apply, since
SVC gives scores and not probabilities.

| file | content |
|---|---|
| `results/selection.json` | the selected configurations, tie information, a timestamp, and the list of failed runs (empty) |
| `results/validation_candidates.csv` | one row per candidate run: final training and validation error, cross-entropy, objective, gradient norm, weight norm, times, and whether it was selected |
| `results/network_config_summary.csv` | for each (h, lambda): eligibility and the mean, standard deviation and per-seed validation error |
| `results/histories.csv` | per-update curves of all 51 runs of the hand-written models (the data for Figure 2) |
| `results/final_results.csv` | the selected models on train, validation and test: errors, cross-entropies, times, and per-seed values for the networks (the data for Table 1) |
| `results/results.json` | all of the above, plus the environment, the protocol, the reference rules, the sampling uncertainty, the objective-versus-error counts and the supplementary runs |
| `results/checks.json` | the Section 4 implementation checks |
| `results/models.json` | parameters and fitted standardizers of every selected model (all three network seeds) |
| `results/decision_grids.npz` | the 400x400 grids with the predicted probabilities, SVM scores and labels (the data for Figure 1) |
| `results/supplementary_long_runs.csv` | curves for Figure 3 (h = 2, 10,000 updates; not used for selection) |
| `results/table_main.tex`, `results/table_candidates.tex` | the two report tables as generated by the script |
| `figures/decision_regions.{pdf,png}` | Figure 1 |
| `figures/training_curves_xor.{pdf,png}` | Figure 2 |
| `figures/supplementary_long_runs.{pdf,png}` | Figure 3 |

## Code

| file | content |
|---|---|
| `run_all.py` | the entry point; runs the steps listed above |
| `mlhw/models.py` | standardizer, feature maps, stable sigmoid and cross-entropy, logistic regression and the ReLU network with hand-derived gradients |
| `mlhw/training.py` | full-gradient descent with diagnostics and handling of nonfinite runs, plus a loop without diagnostics for timing |
| `mlhw/experiments.py` | the grids, the selection rules and the test evaluation |
| `mlhw/checks.py` | the Section 4 checks (data format, standardization, vectorized against per-example evaluation, gradient shapes, finite differences, initialization) |
| `mlhw/analysis.py` | the generating-rule references and the sweep over half-planes |
| `mlhw/plotting.py` | the figures |
