"""Reproduce the paired power experiment in the symmetric shift model (Python + NumPy).

X is uniform on [x_min, x_max]. Given X=x, the conditional means in groups 1
and 2 are x-d/2 and x+d/2. Each outcome adds independent uniform noise on
[-noise_half_width, noise_half_width].
Both groups use f(x)=x, and d is their mean difference. Each
localized method fits a witness on the first half of the labels. Evaluate this
scalar witness on each observed (Y,X) in the second half. Divide the signed
group mean difference by its two-sample standard error and compare the resulting
Z with the one-sided normal critical value at level alpha.
The common prediction mean cancels in the PPI contrast. Both localized
methods share the same ridge weights from the pooled unlabeled observations.
On the training fold, the no-predictor method uses the observed outcome
feature directly, while PPI subtracts the feature of the predicted outcome.
Both labeled-only tests use the exact joint kernel. On the training fold,
the test with the predictor subtracts the joint feature of (X,f(X)) from
that of (X,Y). Both witnesses are evaluated at observed held-out pairs.

On [0,1], the localized tests use the first 13 centered Taylor features for
the unit Gaussian kernel. Both kernels in the labeled-only tests and the
outcome kernel for the localized tests are evaluated directly. Reproduce the
experiment slide with --sweep DIR (2,000 repetitions, seed 20261210).
"""

import argparse
import csv
import math
import os
import sys
from pathlib import Path
from statistics import NormalDist

for variable in ("VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np


X_MIN, X_MAX = 0.0, 1.0
NOISE_HALF_WIDTH = 0.25
N = 50
UNLABELED_SIZES = (200, 800)
ALTERNATIVE_SHIFT = 0.12  # Total group difference, with shifts of -0.06 and +0.06.
SHIFTS = (0.0, ALTERNATIVE_SHIFT)
ALPHA = 0.05
Z_CRITICAL = NormalDist().inv_cdf(1 - ALPHA)
METHODS = ["Labeled only, without predictor"]
for m in UNLABELED_SIZES:
    METHODS.extend([f"Labeled + unlabeled, without predictor, M={m}",
                    f"Labeled + unlabeled, with predictor, M={m}"])
ORIGINAL_SETTINGS = [(method, m, 1.0) for m in UNLABELED_SIZES
                     for method in ("localized", "ppi")]
PREDICTOR_ONLY = ("predictor_only", None, None)
LAMBDA_GRID = (0.001, 0.01, 0.1, 1.0, 10.0, 100.0)
M_GRID = (50, 100, 200, 400, 800)
REFERENCE_M = 800
REFERENCE_LAMBDA = 1.0


def shift_groups(outcomes, shift):
    """Subtract shift/2 in group 1 and add shift/2 in group 2."""
    offsets = np.asarray(shift)[..., None, None] * np.array([[-0.5], [0.5]])
    return outcomes + offsets


def kernel_features(x, x_min=X_MIN, x_max=X_MAX):
    """Features for the unit-bandwidth Gaussian kernel on [x_min, x_max]."""
    x = np.asarray(x)
    if x_max - x_min <= 1.0:
        # On an interval of width one the Taylor remainder is at most
        # exp(.25)*.25**13/13! for any pair of observations.
        z = x - (x_max + x_min) / 2
        features = np.empty((*z.shape, 13))
        features[..., 0] = np.exp(-0.5 * z**2)
        for j in range(1, 13):
            features[..., j] = features[..., j - 1] * z / math.sqrt(j)
        return features
    # On wider intervals use the Fourier expansion with periodic copies at
    # least 9 units away and a frequency cutoff of 9.
    period = x_max - x_min + 9.0
    frequency_step = 2 * np.pi / period
    frequencies = frequency_step * np.arange(1, math.ceil(9 / frequency_step) + 1)
    scale = np.sqrt(2 * np.pi) / period
    amplitudes = np.sqrt(2 * scale) * np.exp(-frequencies**2 / 4)
    phases = (x - x_min)[..., None] * frequencies
    constant = np.full((*x.shape, 1), np.sqrt(scale))
    return np.concatenate((constant, amplitudes * np.cos(phases),
                           amplitudes * np.sin(phases)), axis=-1)


def fit_weights(x_labeled, x_unlabeled, ridge=1.0):
    """Evaluate the pooled ridge weights at every labeled X."""
    feature_count = x_unlabeled.shape[-1]
    pooled = x_unlabeled.reshape(-1, feature_count)
    operator = pooled.T @ pooled / len(pooled)
    queries = x_labeled.reshape(-1, feature_count)
    weights = np.linalg.solve(operator + ridge * np.eye(feature_count), queries.T)
    return weights.T.reshape(x_labeled.shape)


def held_out_z(gram):
    """Rows are training pairs, columns are held-out pairs, both in group order."""
    b = gram.shape[1] // 2
    scores = gram[:, :b].mean(axis=1) - gram[:, b:].mean(axis=1)
    first, second = scores[:, :b], scores[:, b:]
    difference = first.mean(axis=1) - second.mean(axis=1)
    se = np.sqrt((first.var(axis=1, ddof=1) + second.var(axis=1, ddof=1)) / b)
    # If the standard error vanishes, the test does not reject.
    return np.divide(difference, se, out=np.zeros_like(difference), where=se > 0)


def gaussian_kernel(difference):
    return np.exp(-0.5 * difference**2)


def test_statistics(x, unlabeled, outcomes, settings, x_min=X_MIN, x_max=X_MAX):
    """Fit on fold 1 and return fold 2's Z for each requested method."""
    fold_size = x.shape[1] // 2
    if x.shape[1] != 2 * fold_size or fold_size < 2:
        raise ValueError("Each group needs two equal folds of at least two observations.")
    x_first = x[:, :fold_size].ravel()
    x_second = x[:, fold_size:].ravel()
    first_y = outcomes[:, :, :fold_size].reshape(len(outcomes), -1)
    second_y = outcomes[:, :, fold_size:].reshape(len(outcomes), -1)
    raw_y = gaussian_kernel(first_y[:, :, None] - second_y[:, None, :])
    # The witness receives the PPI correction only on its training half.
    # Every evaluated pair on the opposite half retains the true response.
    residual_y = raw_y - gaussian_kernel(x_first[None, :, None] - second_y[:, None, :])

    x_features = kernel_features(x, x_min, x_max)
    feature_count = x_features.shape[-1]
    second_features = x_features[:, fold_size:].reshape(-1, feature_count)
    raw_covariate_gram = gaussian_kernel(x_first[:, None] - x_second[None, :])
    statistics = [held_out_z(raw_covariate_gram * raw_y)]
    xu = kernel_features(unlabeled, x_min, x_max)
    weight_grams = {}
    for method, m, ridge in settings:
        if method == "predictor_only":
            statistics.append(held_out_z(raw_covariate_gram * residual_y))
            continue
        if (m, ridge) not in weight_grams:
            weights = fit_weights(x_features[:, :fold_size], xu[:, :m], ridge)
            first_weights = weights.reshape(-1, feature_count)
            weight_grams[m, ridge] = first_weights @ second_features.T
        localized_gram = weight_grams[m, ridge]
        if method == "ppi":
            statistic = held_out_z(localized_gram * residual_y)
        elif method == "localized":
            statistic = held_out_z(localized_gram * raw_y)
        else:
            raise ValueError(f"Unknown witness method: {method}")
        statistics.append(statistic)
    return np.column_stack(statistics)


def test_methods(x, unlabeled, outcomes):
    """Return acceptance decisions for the original fixed-ridge comparison."""
    return test_statistics(x, unlabeled, outcomes, ORIGINAL_SETTINGS, 0.0, 1.0) <= Z_CRITICAL


def simulate_statistics(reps, seed, settings, x_min=X_MIN, x_max=X_MAX,
                        noise_half_width=NOISE_HALF_WIDTH):
    # Preserve the data stream used in the earlier shift experiment.
    data = np.random.default_rng(np.random.SeedSequence(seed).spawn(1)[0])
    statistics = np.empty((reps, len(SHIFTS), 1 + len(settings)))
    max_m = max((m for _, m, _ in settings if m is not None), default=0)
    for i in range(reps):
        x = data.uniform(x_min, x_max, size=(2, N))
        y = x + data.uniform(-noise_half_width, noise_half_width, size=x.shape)
        unlabeled = data.uniform(x_min, x_max, size=(2, max_m))
        shifted = shift_groups(y, SHIFTS)
        statistics[i] = test_statistics(x, unlabeled, shifted, settings, x_min, x_max)
    return statistics


def run(reps, seed, x_min=X_MIN, x_max=X_MAX, noise_half_width=NOISE_HALF_WIDTH):
    settings = [*ORIGINAL_SETTINGS, PREDICTOR_ONLY]
    statistics = simulate_statistics(reps, seed, settings, x_min, x_max, noise_half_width)
    return (statistics > Z_CRITICAL).astype(int)


def summarize(decisions):
    print("Gains are relative to the labeled-only joint-kernel test without a predictor.")
    print(f"{'shift':7s}{'method':46s} reject/total   rate     MC_SE    gain     paired_SE")
    for j, shift in enumerate(SHIFTS):
        base = decisions[:, j, 0]
        for k, label in enumerate([*METHODS, "Labeled only, with predictor"]):
            values = decisions[:, j, k]
            paired = values - base
            reps = len(values)
            print(f"{shift:4.2f}   {label:46s} {values.sum():4d}/{reps:<6d} "
                  f"{values.mean():.4f}   {values.std(ddof=1)/math.sqrt(reps):.4f}   "
                  f"{paired.mean():+.4f}   {paired.std(ddof=1)/math.sqrt(reps):.4f}")
        for k, m in enumerate(UNLABELED_SIZES):
            paired = decisions[:, j, 2*k+2] - decisions[:, j, 2*k+1]
            se = paired.std(ddof=1) / math.sqrt(len(paired))
            print(f"  Gain from the predictor at M={m}: {paired.mean():+.4f} "
                  f"(paired MC SE {se:.4f}, 95% MC interval "
                  f"[{paired.mean()-1.96*se:+.4f}, {paired.mean()+1.96*se:+.4f}])")


def mean_mc_interval(values):
    """Pointwise 95% Monte Carlo CI for a mean across independent simulations."""
    mean = values.mean()
    half_width = NormalDist().inv_cdf(0.975) * values.std(ddof=1) / math.sqrt(len(values))
    return mean, mean - half_width, mean + half_width


def detection_summary(detected):
    """Count rejections and form a pointwise 95% Wilson interval for their probability."""
    n = len(detected)
    count = int(detected.sum())
    rate = count / n
    z = NormalDist().inv_cdf(0.975)
    denominator = 1 + z**2 / n
    center = (rate + z**2 / (2 * n)) / denominator
    half_width = z * math.sqrt(rate * (1 - rate) / n + z**2 / (4 * n**2)) / denominator
    lower = 0.0 if count == 0 else center - half_width
    upper = 1.0 if count == n else center + half_width
    return count, rate, lower, upper


def write_sweep(reps, seed, directory, x_min=X_MIN, x_max=X_MAX, noise_half_width=NOISE_HALF_WIDTH):
    if reps < 2:
        raise ValueError("At least two repetitions are needed for a Monte Carlo interval.")
    panels = {
        "lambda": [(ridge, REFERENCE_M, ridge) for ridge in LAMBDA_GRID],
        "unlabeled": [(m, m, REFERENCE_LAMBDA) for m in M_GRID],
    }
    settings = list(dict.fromkeys((method, m, ridge) for panel in panels.values()
                                  for _, m, ridge in panel for method in ("ppi", "localized")))
    settings.append(PREDICTOR_ONLY)
    column = {setting: i for i, setting in enumerate(settings, start=1)}
    statistics = simulate_statistics(reps, seed, settings, x_min, x_max, noise_half_width)
    null = statistics[:, SHIFTS.index(0.0)]
    alternative = statistics[:, SHIFTS.index(ALTERNATIVE_SHIFT)]
    detected = (alternative > Z_CRITICAL).astype(int)
    baseline_ci = mean_mc_interval(alternative[:, 0])
    baseline_detection = detection_summary(detected[:, 0])
    predictor_only = column[PREDICTOR_ONLY]
    predictor_ci = mean_mc_interval(alternative[:, predictor_only])
    predictor_detection = detection_summary(detected[:, predictor_only])
    directory.mkdir(parents=True, exist_ok=True)
    for name, panel in panels.items():
        with (directory / f"{name}.csv").open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(("x", "mean", "lower", "upper", "baseline", "baseline_lower", "baseline_upper",
                             "detections", "power", "power_lower", "power_upper", "baseline_detections",
                             "baseline_power", "baseline_power_lower", "baseline_power_upper",
                             "localized_mean", "localized_lower", "localized_upper", "localized_detections",
                             "localized_power", "localized_power_lower", "localized_power_upper",
                             "ppi_minus_localized_power", "ppi_minus_localized_lower", "ppi_minus_localized_upper",
                             "predictor_only_mean", "predictor_only_lower", "predictor_only_upper",
                             "predictor_only_detections", "predictor_only_power", "predictor_only_power_lower",
                             "predictor_only_power_upper", "ppi_minus_predictor_only_power",
                             "ppi_minus_predictor_only_lower", "ppi_minus_predictor_only_upper"))
            for x, m, ridge in panel:
                ppi = column["ppi", m, ridge]
                localized = column["localized", m, ridge]
                paired_difference = detected[:, ppi] - detected[:, localized]
                writer.writerow((x, *mean_mc_interval(alternative[:, ppi]), *baseline_ci,
                                 *detection_summary(detected[:, ppi]), *baseline_detection,
                                 *mean_mc_interval(alternative[:, localized]), *detection_summary(detected[:, localized]),
                                 *mean_mc_interval(paired_difference), *predictor_ci, *predictor_detection,
                                 *mean_mc_interval(detected[:, ppi] - detected[:, predictor_only])))

    writer = csv.writer(sys.stdout)
    writer.writerow(("method", "M", "lambda", "mean", "lower", "upper", "q025", "q975",
                     "null_reject", "power", "paired_gain", "gain_lower", "gain_upper",
                     "reps", "false_positives", "detections", "power_difference",
                     "power_difference_lower", "power_difference_upper"))
    for j, setting in enumerate([("labeled", "", ""), *settings]):
        values = alternative[:, j]
        writer.writerow((*setting, *mean_mc_interval(values), *np.quantile(values, [0.025, 0.975]),
                         (null[:, j] > Z_CRITICAL).mean(), detected[:, j].mean(),
                         *mean_mc_interval(values - alternative[:, 0]),
                         reps, (null[:, j] > Z_CRITICAL).sum(), detected[:, j].sum(),
                         *mean_mc_interval(detected[:, j] - detected[:, 0])))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reps", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20261210)
    parser.add_argument("--x-min", type=float, default=X_MIN,
                        help="Left endpoint of the common uniform X distribution.")
    parser.add_argument("--x-max", type=float, default=X_MAX,
                        help="Right endpoint of the common uniform X distribution.")
    parser.add_argument("--noise-half-width", type=float, default=NOISE_HALF_WIDTH,
                        help="Half-width of the symmetric uniform response noise.")
    parser.add_argument("--sweep", type=Path, metavar="DIR",
                        help="Write lambda.csv and unlabeled.csv for slide 6 and print diagnostics.")
    args = parser.parse_args()
    if not (math.isfinite(args.x_min) and math.isfinite(args.x_max) and args.x_min < args.x_max):
        parser.error("--x-min and --x-max must be finite with --x-min < --x-max")
    if not math.isfinite(args.noise_half_width) or args.noise_half_width < 0:
        parser.error("--noise-half-width must be finite and nonnegative")
    if args.sweep is None:
        summarize(run(args.reps, args.seed, args.x_min, args.x_max, args.noise_half_width))
    else:
        write_sweep(args.reps, args.seed, args.sweep, args.x_min, args.x_max, args.noise_half_width)
