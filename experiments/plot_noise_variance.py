import csv
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CSV_PATH = PROJECT_ROOT / "results" / "noise_variance.csv"
FIGURE_PATH = PROJECT_ROOT / "figures" / "noise_variance.png"


def summarize_results(csv_path):
    by_variance = {}
    with csv_path.open(newline="", encoding="utf-8-sig") as file:
        for row in csv.DictReader(file):
            variance = float(row["噪声方差"])
            seed = int(row["种子"])
            raw = float(row["原始特征准确率"])
            pca = float(row["pca降维"])
            lda = float(row["lda降维"])
            signal_weight = float(row["pca信号权重"])

            group = by_variance.setdefault(variance, {})
            if seed in group:
                raise ValueError(f"噪声方差 {variance:g} 的种子 {seed} 重复")
            group[seed] = (raw, pca, lda, signal_weight)

    variances = sorted(by_variance)
    means = []
    standard_deviations = []
    for variance in variances:
        values = np.array(list(by_variance[variance].values()))
        if len(values) < 2:
            raise ValueError(f"噪声方差 {variance:g} 至少需要两个种子才能计算样本标准差")
        means.append(values.mean(axis=0))
        standard_deviations.append(values.std(axis=0, ddof=1))

    return variances, np.array(means), np.array(standard_deviations)


def plot_results(variances, means, standard_deviations, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    from matplotlib import font_manager

    plt.rcParams["font.sans-serif"] = ["Arial", "Liberation Sans", "DejaVu Sans"]
    font = font_manager.FontProperties().get_name()
    title_size = 9 if font == "DejaVu Sans" else 10.2

    fig = plt.figure(figsize=(359 / 72, 169 / 72))
    ax_accuracy = fig.add_axes([34 / 359, 34 / 169, 135 / 359, 107 / 169])
    ax_weight = fig.add_axes([215 / 359, 34 / 169, 132 / 359, 107 / 169])
    labels = ("Raw", "PCA", "LDA")
    colors = ("#176594", "#B4502A", "#2C7750")
    lines = []
    for i, label in enumerate(labels):
        ax_accuracy.errorbar(
            variances, means[:, i], yerr=standard_deviations[:, i],
            fmt="s-" if label == "PCA" else "o-", color=colors[i],
            markersize=4.2 if label == "PCA" else 4.5, markeredgecolor="none",
            linewidth=1.05, capsize=2.4, zorder=3 + i,
        )
        line, = ax_accuracy.plot([], [], color=colors[i], linewidth=1.05)
        lines.append(line)
    ax_accuracy.legend(
        handles=lines, labels=labels, loc="upper left", bbox_to_anchor=(10 / 135, 47 / 107),
        frameon=False, borderaxespad=0, borderpad=0, labelspacing=0.58,
        handlelength=1.45, handletextpad=0.53, fontsize=7.6, labelcolor="#172634",
    )

    ax_weight.errorbar(
        variances, means[:, 3], yerr=standard_deviations[:, 3],
        fmt="o-", color="#B4502A", markersize=4.5, markeredgecolor="none",
        linewidth=1.05, capsize=2.4, clip_on=False,
    )

    for ax, title, width in [
        (ax_accuracy, "Accuracy by noise variance", 135),
        (ax_weight, "PCA signal weight", 132),
    ]:
        ax.set_xscale("log")
        ax.set_xticks(variances, [f"{v:g}" for v in variances])
        ax.margins(x=7 / (width - 14))
        ax.set_ylim(0, 1)
        ax.set_yticks(np.linspace(0, 1, 6))
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.set_title(title, loc="left", fontsize=title_size, weight="bold", pad=11, color="#172634")
        ax.set_xlabel("Noise variance", fontsize=8, labelpad=6, color="#526473")
        ax.tick_params(axis="both", which="both", length=0, pad=5, labelsize=8, colors="#526473")
        ax.tick_params(axis="x", pad=6.5)
        ax.grid(axis="y", color="#DCE4E9", linewidth=0.55)
        ax.set_axisbelow(True)
        for spine in ax.spines.values():
            spine.set_visible(False)

    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=360, facecolor="white")
    plt.close(fig)


def combine_if_ready():
    import matplotlib.image as mpimg

    left = FIGURE_PATH.with_name("reduction_comparison.png")
    right = FIGURE_PATH.with_name("noise_variance.png")
    if left.exists() and right.exists():
        output = FIGURE_PATH.with_name("reduction_and_noise.png")
        panels = np.hstack((mpimg.imread(left), mpimg.imread(right)))
        mpimg.imsave(output, panels, dpi=360)
        print(f"已合成 {output.relative_to(PROJECT_ROOT)}")


def main():
    variances, means, standard_deviations = summarize_results(CSV_PATH)
    for variance, mean, sd in zip(variances, means, standard_deviations):
        print(f"noise variance = {variance:g}")
        for i, label in enumerate(("Raw", "PCA", "LDA", "PCA signal weight")):
            print(f"  {label}: {mean[i]:.2%} ± {100 * sd[i]:.2f} pp")

    plot_results(variances, means, standard_deviations, FIGURE_PATH)
    print(f"已保存 {FIGURE_PATH.relative_to(PROJECT_ROOT)}")
    combine_if_ready()


if __name__ == "__main__":
    main()
