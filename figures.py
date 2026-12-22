"""Draw the three single-column article figures from aggregate counts. No ECG files required."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import MultipleLocator

DATA = Path(__file__).resolve().parent / "results"
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 7.1,
        "svg.fonttype": "none",
        "axes.linewidth": 0.5,
        "xtick.major.width": 0.5,
        "ytick.major.width": 0.5,
        "text.color": "#121820",
        "axes.labelcolor": "#121820",
        "axes.unicode_minus": True,
    }
)
blue = "#164F73"
copper = "#A3411C"
grey = "#E2E7EB"
sites = ("js", "ga")
titles = ("ECG-Arrhythmia", "Georgia")


def read(stem):
    with (DATA / (stem + ".csv")).open() as f:
        return list(csv.DictReader(f))


def decisions():
    fig = plt.figure(figsize=(3.36, 1.47))
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 2), ylim=(0, 1))
    ax.axis("off")
    for i, site in enumerate(sites):
        records = [r for r in read("pairs") if r["site"] == site]
        entries = [
            sum(
                int(r["n"])
                for r in records
                if int(r["source"]) == a and int(r["replacement"]) == b
            )
            for a in (0, 1)
            for b in (0, 1)
        ]
        flips = entries[1] + entries[2]
        ax.text(
            i + 0.018,
            0.93,
            ("A" if not i else "B") + "   " + titles[i],
            fontsize=7.7,
            weight="bold",
            va="center",
        )
        ax.plot([i + 0.018, i + 0.965], [0.857, 0.857], c="#26313A", lw=0.55)
        ax.text(
            i + 0.627, 0.77, "wavedet", ha="center", va="center", weight="bold", size=7
        )
        ax.text(i + 0.017, 0.635, "ECGdeli", size=6.7, weight="bold", va="center")
        for b in range(2):
            ax.text(
                i + 0.462 + 0.335 * b,
                0.635,
                ("−", "+")[b],
                va="center",
                ha="center",
                size=9,
            )
        for a in range(2):
            y = 0.44 - a * 0.213
            ax.text(i + 0.17, y, ("−", "+")[a], ha="center", va="center", size=9)
            for b in range(2):
                x = i + 0.462 + 0.335 * b
                ax.add_patch(
                    Rectangle(
                        (x - 0.163, y - 0.100), 0.325, 0.2, fc=grey if a == b else blue
                    )
                )
                ax.text(
                    x,
                    y,
                    f"{entries[a*2+b]:,}",
                    ha="center",
                    va="center",
                    size=8.5,
                    color="#121820" if a == b else "white",
                    weight="normal" if a == b else "bold",
                )
        ax.text(
            i + 0.5,
            0.040,
            f"{flips} of {sum(entries):,} changed ({100*flips/sum(entries):.2f}%)",
            ha="center",
            va="center",
            size=6.65,
        )
    return fig


def forest():
    fig = plt.figure(figsize=(3.36, 2.46))
    ax = fig.add_axes([0.398, 0.194, 0.463, 0.689])
    ax.set(xlim=(-5, 2), ylim=(-0.52, 6.58))
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    methods = ["tab", "ridge", "linear_student", "tree_student", "wave", "tiny", "cnn"]
    ax.set_yticks(
        range(6, -1, -1),
        [
            "Feature ensemble",
            "Ridge map",
            "Linear student",
            "Boosted student",
            "Waveform alone",
            "Small hybrid",
            "Hybrid ensemble",
        ],
    )
    ax.tick_params(axis="y", length=0, pad=3, labelsize=6.8)
    ax.tick_params(axis="x", length=2.5, pad=2, labelsize=6.4)
    ax.xaxis.set_major_locator(MultipleLocator(1))
    ax.grid(axis="x", color="#E0E1E2", lw=0.4)
    ax.axvline(0, c="#3B3D41", lw=0.72)
    ax.axhline(2.5, c="#A9B4BA", lw=0.45, ls="--")
    legend = []
    for i, (key, col, mark) in enumerate(zip(sites, (blue, copper), ("o", "s"))):
        summary = {r["method"]: r for r in read(key) if r["comparator"] == "compact"}
        for r in read(key + "_contrasts"):
            if (
                r["teacher"] == "LR"
                and r["vs"] == "compact"
                and r["measure"] == "disagreement"
            ):
                summary[r["method"]] = r
        for j, m in enumerate(methods):
            point, lo, hi = [
                100 * float(summary[m][k]) for k in ("delta", "low", "high")
            ]
            y = 6 - j + 0.17 - 0.34 * i
            ax.errorbar(
                point,
                y,
                xerr=[[point - lo], [hi - point]],
                color=col,
                fmt=mark,
                ms=3.15,
                elinewidth=0.84,
                capsize=1.65,
                capthick=0.72,
            )
            ax.text(
                3.98,
                y,
                f"{point:+.2f}".replace("-", "−"),
                color=col,
                ha="right",
                va="center",
                size=6.25,
                clip_on=False,
            )
        legend.append(
            Line2D(
                [0],
                [0],
                color=col,
                marker=mark,
                lw=0.85,
                markersize=3.5,
                label=titles[i],
            )
        )
    fig.legend(
        handles=legend,
        loc="upper center",
        ncol=2,
        bbox_to_anchor=(0.52, 1.014),
        frameon=False,
        fontsize=7.2,
        handlelength=1.62,
        columnspacing=1.35,
    )
    fig.text(
        0.5,
        0.021,
        "Difference in disagreement (percentage points)",
        ha="center",
        fontsize=7,
    )
    return fig


def queue():
    fig = plt.figure(figsize=(3.36, 2.83))
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    methods = ["raw", "negative_first", "compact", "tab", "tiny", "cnn"]
    for i, site in enumerate(sites):
        y0 = 0.953 - 0.454 * i
        rows = {r["method"]: r for r in read(site) if r["comparator"] == "raw"}
        extra = json.loads((DATA / (site + "_directional.json")).read_text())
        rule = extra["counts"]["negative_first"]["10"]
        rows["negative_first"] = dict(
            captured=rule["captured"], captured_loss=rule["captured_losses"]
        )
        slots = int(rows["raw"]["slots"])
        ax.text(
            0.006,
            y0,
            "AB"[i] + "   " + titles[i],
            weight="bold",
            fontsize=7.6,
            va="center",
        )
        ax.text(0.991, y0, f"{slots} reviewed", ha="right", va="center", size=6.8)
        for j, method in enumerate(methods):
            row = rows[method]
            y = y0 - 0.069 - 0.062 * j
            lost = int(row["captured_loss"])
            found = int(row["captured"])
            ax.text(
                0.006,
                y,
                [
                    "Threshold proximity",
                    "Negatives first",
                    "Compact QRS",
                    "Feature ensemble",
                    "Small hybrid",
                    "Hybrid ensemble",
                ][j],
                size=6.55,
                va="center",
            )
            x = 0.397
            for val, col in zip(
                [lost, found - lost, slots - found], [copper, blue, grey]
            ):
                width = 0.593 * val / slots
                ax.add_patch(Rectangle((x, y - 0.026), width, 0.052, fc=col))
                ax.text(
                    x + width / 2,
                    y,
                    str(val),
                    color="white" if col != grey else "#101820",
                    size=6.2,
                    ha="center",
                    va="center",
                )
                x += width
    for x, name, col in zip(
        [0.007, 0.321, 0.681],
        ["Lost match", "Gained match", "Unchanged"],
        [copper, blue, grey],
    ):
        ax.add_patch(Rectangle((x, 0.008), 0.031, 0.041, fc=col))
        ax.text(x + 0.045, 0.029, name, va="center", size=6.45)
    return fig


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    dest = p.parse_args().output
    dest.mkdir(exist_ok=True, parents=True)
    for label, fn in [
        ("decisions", decisions),
        ("contrasts", forest),
        ("review", queue),
    ]:
        fig = fn()
        for ext in ("png", "svg"):
            fig.savefig(dest / (label + "." + ext), dpi=600, facecolor="white")
        plt.close(fig)
