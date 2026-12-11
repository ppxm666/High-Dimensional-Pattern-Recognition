import csv
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CSV_PATH = PROJECT_ROOT / "results" / "dimension_sweep.csv"
FIGURE_PATH = PROJECT_ROOT / "figures" / "knn_walkthrough.png"


def summarize_results(csv_path):
    """Group seed-level measurements by dimension and summarize both metrics."""
    by_dimension = {}
    with csv_path.open(newline="", encoding="utf-8-sig") as file:
        for row in csv.DictReader(file):
            dimension = int(row["维度"])
            accuracy = float(row["测试准确率"])
            distance_cv = float(row["变异系数"])
            by_dimension.setdefault(dimension, []).append((accuracy, distance_cv))

    dimensions = sorted(by_dimension)
    means = []
    standard_deviations = []
    for dimension in dimensions:
        values = np.array(by_dimension[dimension])
        means.append(values.mean(axis=0))
        standard_deviations.append(values.std(axis=0, ddof=1))
    return dimensions, np.array(means), np.array(standard_deviations)


def plot_results(dimensions, means, standard_deviations, output):
    """Plot the mean and one sample standard deviation across seeds."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    fig, (ax_accuracy, ax_cv) = plt.subplots(
        2, 1, figsize=(7, 6), sharex=True, layout="constrained"
    )
    ax_accuracy.errorbar(
        dimensions, means[:, 0], yerr=standard_deviations[:, 0],
        fmt="o-", markersize=3.2, capsize=3, color="#176B87",
    )
    ax_accuracy.set_ylabel("KNN test accuracy")
    ax_accuracy.yaxis.set_major_formatter(PercentFormatter(1))
    ax_accuracy.set_ylim(0, 1)

    ax_cv.errorbar(
        dimensions, means[:, 1], yerr=standard_deviations[:, 1],
        fmt="o-", markersize=3.2, capsize=3, color="#B64728",
    )
    ax_cv.set_ylabel("Distance CV")
    ax_cv.set_xlabel("Total feature dimension")
    ax_cv.set_xscale("log")
    ax_cv.set_xticks(dimensions, [str(dimension) for dimension in dimensions])
    ax_cv.set_ylim(bottom=0)

    for ax in (ax_accuracy, ax_cv):
        ax.grid(axis="y", alpha=0.25)

    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=240)
    plt.close(fig)


def main():
    dimensions, means, standard_deviations = summarize_results(CSV_PATH)
    for dimension, (accuracy, cv), (accuracy_sd, cv_sd) in zip(
        dimensions, means, standard_deviations
    ):
        print(
            f"{dimension:4d}d | accuracy {accuracy:.2%} ± {100 * accuracy_sd:.2f} pp"
            f" | distance CV {cv:.4f} ± {cv_sd:.4f}"
        )
    plot_results(dimensions, means, standard_deviations, FIGURE_PATH)
    print(f"Saved {FIGURE_PATH.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
