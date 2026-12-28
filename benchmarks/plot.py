"""Figures and tables of the README, drawn from the CSV files written by bench.py.

    python benchmarks/plot.py comparison benchmarks/results/h100_float32.csv docs/img/benchmark.png
    python benchmarks/plot.py kernels    benchmarks/results/h100_kernels.csv docs/img/kernels.png

Times are the fastest repeat of each cell. Each command also prints the plotted
numbers as Markdown tables.
"""

import argparse
import csv
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

TEXT = "#191919"
TEXT_SECONDARY = "#666666"
# Fixed color per contender (a color follows the contender, not its rank).
SERIES = {
    "torch_nblist": ("torch_nblist", "#257de0"),
    "nvalchemi_list": ("NVIDIA toolkit, pair list", "#f47230"),
    "nvalchemi_matrix": ("NVIDIA toolkit, neighbor matrix", "#00b894"),
    "vesin_cuda": ("vesin", "#f2a600"),
    "torch_nblist_cpu": ("torch_nblist", "#257de0"),
    "vesin_cpu": ("vesin", "#f2a600"),
    "matscipy": ("matscipy", "#6a4ce2"),
    "ase": ("ASE", "#ec4647"),
    "torch_nblist_atom": ("One thread per atom", "#257de0"),
    "torch_nblist_cell": ("One thread per atom and stencil cell", "#f47230"),
}
GPU = ["torch_nblist", "nvalchemi_list", "nvalchemi_matrix", "vesin_cuda"]
CPU = ["torch_nblist_cpu", "vesin_cpu", "matscipy", "ase"]

plt.rcParams.update(
    {
        "font.size": 9,
        "axes.labelsize": 9,
        "axes.titlesize": 9,
        "legend.fontsize": 8.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "text.color": TEXT,
        "axes.labelcolor": TEXT,
        "axes.edgecolor": TEXT_SECONDARY,
        "xtick.color": TEXT_SECONDARY,
        "ytick.color": TEXT_SECONDARY,
        "xtick.labelcolor": TEXT,
        "ytick.labelcolor": TEXT,
        "axes.linewidth": 0.8,
        "lines.linewidth": 1.8,
        "lines.markersize": 5.5,
        "lines.markeredgecolor": "white",
        "lines.markeredgewidth": 1.0,
        "lines.solid_capstyle": "round",
        "legend.frameon": False,
        "savefig.dpi": 200,
        "savefig.facecolor": "white",
    }
)


def load(path):
    """{impl: [(n_atoms, row), ...]} for the cells that produced a time."""
    cells = defaultdict(list)
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            if row["status"] in ("ok", "slow"):
                cells[row["impl"]].append((int(row["n_atoms"]), row))
    for series in cells.values():
        series.sort(key=lambda item: item[0])
    return cells


def draw(ax, cells, impls, column):
    for impl in impls:
        points = [(n, float(row[column])) for n, row in cells.get(impl, []) if row[column]]
        if points:
            label, color = SERIES[impl]
            ax.plot(*zip(*points, strict=True), marker="o", color=color, label=label)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Number of atoms")


def fmt(value):
    value = float(value)
    if value >= 100:
        return f"{value:,.0f}"
    return f"{value:.1f}" if value >= 10 else f"{value:.2f}"


def table(cells, impls, column, suffix=""):
    sizes = sorted({n for impl in impls for n, _ in cells.get(impl, [])})
    print("| Atoms | " + " | ".join(SERIES[impl][0] + suffix for impl in impls) + " |")
    print("|---:|" + "---:|" * len(impls))
    for n in sizes:
        entries = []
        for impl in impls:
            row = dict(cells.get(impl, [])).get(n)
            if row is None or not row[column]:
                entries.append("n/a")
            else:
                entries.append(fmt(row[column]) + ("\\*" if row["status"] == "slow" else ""))
        print(f"| {n:,} | " + " | ".join(entries) + " |")
    print()


def comparison(cells, out):
    fig = plt.figure(figsize=(10.0, 3.4))
    left = fig.add_subplot(1, 3, 1)
    middle = fig.add_subplot(1, 3, 2, sharey=left)
    right = fig.add_subplot(1, 3, 3)
    draw(left, cells, GPU, "min_ms")
    draw(middle, cells, CPU, "min_ms")
    draw(right, cells, GPU, "peak_mem_mib")
    left.set_title("GPU")
    middle.set_title("CPU")
    right.set_title("GPU")
    left.set_ylabel("Time (ms)")
    right.set_ylabel("Peak GPU memory (MiB)")
    left.legend(loc="upper left", handlelength=1.6, borderaxespad=0.6)
    middle.legend(loc="lower right", handlelength=1.6, borderaxespad=0.6)
    fig.tight_layout()
    fig.savefig(out)
    print("Time (ms) on the GPU, fastest repeat:\n")
    table(cells, GPU, "min_ms")
    print("Time (ms) on the CPU, fastest repeat:\n")
    table(cells, CPU, "min_ms")
    print("Peak GPU memory (MiB):\n")
    table(cells, GPU, "peak_mem_mib")


def kernels(cells, out):
    impls = ["torch_nblist_atom", "torch_nblist_cell"]
    fig, ax = plt.subplots(figsize=(4.2, 3.2))
    draw(ax, cells, impls, "min_ms")
    ax.set_ylabel("Time (ms)")
    ax.legend(loc="upper left", handlelength=1.6, borderaxespad=0.6)
    fig.tight_layout()
    fig.savefig(out)
    print("Time (ms), fastest repeat:\n")
    table(cells, impls, "min_ms")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("figure", choices=["comparison", "kernels"])
    parser.add_argument("csv")
    parser.add_argument("out")
    args = parser.parse_args()
    {"comparison": comparison, "kernels": kernels}[args.figure](load(args.csv), args.out)
