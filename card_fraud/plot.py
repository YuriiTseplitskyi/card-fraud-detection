"""Draws docs/progress.png from results/experiments.csv."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e1e0d9"
COLORS = {"yes": "#257de0", "no": "#8a8880"}


def draw(target: Path) -> None:
    steps = pd.read_csv(ROOT / "results" / "experiments.csv")
    steps = steps[steps["kept"] == "yes"].reset_index(drop=True)
    figure, axes = plt.subplots(figsize=(9, 4.6), dpi=160)
    axes.plot(steps["nested_f1"], steps.index, color=GRID, linewidth=2, zorder=1)
    for mine, label in [("no", "added by teammates"), ("yes", "added by me")]:
        part = steps[steps["added_by_me"] == mine]
        axes.scatter(part["nested_f1"], part.index, s=70, color=COLORS[mine], label=label, zorder=2)
    for row, f1 in steps["nested_f1"].items():
        axes.annotate(
            f"{f1:.3f}", (f1, row), (9, 0), textcoords="offset points", va="center", color=INK
        )
    axes.set_yticks(steps.index, steps["change"], color=INK)
    axes.invert_yaxis()
    axes.set_xlim(0.59, 0.75)
    axes.set_xlabel("nested F1 (the axis starts at 0.59)", color=MUTED)
    axes.tick_params(axis="x", colors=MUTED, length=0)
    axes.tick_params(axis="y", length=0)
    axes.grid(axis="x", color=GRID, linewidth=0.8)
    axes.set_axisbelow(True)
    axes.spines[:].set_visible(False)
    axes.legend(frameon=False, loc="lower left", labelcolor=INK)
    figure.tight_layout()
    figure.savefig(target)
    plt.close(figure)


if __name__ == "__main__":
    draw(ROOT / "docs" / "progress.png")
