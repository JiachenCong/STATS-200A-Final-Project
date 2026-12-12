# Prediction-Powered Conditional Two-Sample Testing with a Shared Predictor

**STATS 200A final project**

Does a shared predictor help detect differences between two conditional distributions when labels are scarce? This repository reproduces Table 1 and the numerical results behind Figure 1 of our report. We compare four tests by varying two choices: whether to use a shared predictor and whether to use unlabeled covariates for localization.

## Reproduce the experiment

The reference run used Python 3.13.12 and NumPy 2.4.3. NumPy is the only external dependency. The script generates all observations, so no input data are needed.

Download and extract the repository or clone it with Git. Open a terminal in the folder containing [slides_experiment.py](slides_experiment.py). On macOS or Linux, run the following commands.

```bash
python3 -m venv .venv
. .venv/bin/activate
python3 -m pip install -r requirements.txt
mkdir -p results
python3 slides_experiment.py --sweep results --reps 2000 --seed 20261210 > results/summary.csv
```

Use `--sweep` to run both parameter grids with the same random draws across methods. The script writes two CSV files to `results/`. The shell saves the summary there as a third CSV. The original outputs in [reference_results/](reference_results/) remain unchanged.

## Simulation design

Each group has 50 labeled observations, split equally between training and evaluation. Both groups have uniform covariates on [0, 1] and share the predictor f(x) = x. Outcomes add independent uniform noise on [−0.25, 0.25] to the conditional mean. Under the null, both conditional means equal x. Under the alternative, the means are x − 0.06 and x + 0.06. Each test uses a nominal 5% level.

## Check Table 1

In [summary.csv](reference_results/summary.csv), select the two labeled-only rows and the two localized rows with M = 800 unlabeled observations per group and λ = 0.01. Multiply `null_reject` and `power` by 100 to obtain percentages. Each count below is out of 2,000 repetitions.

| Method in CSV | False positives | Null rejection rate | Detections | Power |
|---|---:|---:|---:|---:|
| `labeled` | 101 | 5.05% | 696 | 34.80% |
| `predictor_only` | 107 | 5.35% | 785 | 39.25% |
| `localized` | 110 | 5.50% | 219 | 10.95% |
| `ppi` | 112 | 5.60% | 1,435 | 71.75% |

At this setting, the predictor increased estimated power for the localized test by **60.80 percentage points**. The paired 95% Monte Carlo interval was 58.43 to 63.17 percentage points. The `paired_gain` field in the summary compares mean Z statistics. For the power comparison, use `ppi_minus_localized_power` in `lambda.csv` at x = 0.01.

## Check Figure 1

| Panel | Reference output | Horizontal axis | Fixed setting |
|---|---|---|---|
| Left | [lambda.csv](reference_results/lambda.csv) | λ | M = 800 |
| Right | [unlabeled.csv](reference_results/unlabeled.csv) | M | λ = 1 |

For each panel, plot the four columns `baseline_power`, `predictor_only_power`, `localized_power`, and `power` against `x` on a logarithmic horizontal axis. Append `_lower` and `_upper` to each column name for the pointwise 95% Wilson limits. Multiply all rates and limits by 100. The script produces the numerical values used in the report. The figure itself is typeset in LaTeX.
