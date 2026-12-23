"""Построение графиков по сохранённым CSV, без запуска симулятора."""

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator

INK = "#162c40"
GRAY = "#50667a"
NAMES = {
    "baseline": "Baseline",
    "max_iters_500": "500 итераций",
    "box_target_strong": "Цель ×5",
    "qpos_strong": "Поза ×100",
    "no_gripper_reward": "Без награды за подход",
}
COLORS = ["#2060bb", "#007d76", "#bb5109", "#9146a0", "#43566b"]


def read_rows(path):
    with path.open(encoding="utf-8") as file:
        return list(csv.DictReader(file))


def plot_results(folder):
    curves = read_rows(folder / "curves.csv")
    summary = read_rows(folder / "summary.csv")
    plt.rcParams.update({"text.color": INK, "axes.labelcolor": GRAY, "font.size": 11,
                         "xtick.color": GRAY, "ytick.color": GRAY})
    rows = (len(summary) + 2) // 2
    fig, axes = plt.subplots(rows, 2, figsize=(12, 3.1 * rows), squeeze=False)
    fig.subplots_adjust(left=.075, right=.97, top=.86 if rows == 3 else .81, bottom=.08, hspace=.68, wspace=.25)
    fig.text(.075, .947, "Как менялась награда при обучении", fontsize=20, weight="bold")
    fig.text(.075, .907 if rows == 3 else .89, "По горизонтали — итерация PPO. У каждого графика своя шкала mean_reward.",
             fontsize=12, color=GRAY)
    for ax, row, color in zip(axes.flat, summary, COLORS):
        key = row["experiment"]
        points = [p for p in curves if p["experiment"] == key]
        x = [int(p["iteration"]) for p in points]
        y = [float(p["mean_reward"]) for p in points]
        ax.plot(x, y, lw=1.25, c=color)
        ax.scatter(x[-1], y[-1], s=40, color=color, zorder=3)
        ax.set_title(NAMES[key], loc="left", weight="bold", fontsize=13, pad=10)
        ax.set_title(f"Финиш  {y[-1]:.2f}", loc="right", fontsize=11, color=color, pad=10)
        ax.set_xticks([0, 250, 500, 750, 1000])
        ax.set_xlim(0, 1020)
        ax.set_ylim(0, max(y)*1.12)
        ax.yaxis.set_major_locator(MaxNLocator(4))
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6, labelsize=10)
        ax.grid(axis="y", c="#d9e3ed", lw=.8)
        ax.set_axisbelow(True)
    for unused in list(axes.flat)[len(summary):-1]:
        unused.axis("off")
    ax = axes.flat[-1]
    ax.axis("off")
    for x, label in [(0, "Инференс"), (.62, "Подход"), (.81, "Подъём"), (.97, "Успех")]:
        ax.text(x, 1.05, label, ha="right" if x else "left", weight="bold")
    for idx, (row, color) in enumerate(zip(summary, COLORS)):
        y = .83 - idx * .195
        ax.text(0, y, NAMES[row["experiment"]], color=color, weight="bold", fontsize=10)
        for x, key in zip([.62, .81, .97], ["reached", "grasped", "successes"]):
            ax.text(x, y, row[key] + "/10", ha="right")
    fig.savefig(folder / "learning.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=Path, default=Path("results"))
    plot_results(parser.parse_args().folder)
