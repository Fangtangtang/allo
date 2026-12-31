# Copyright Allo authors. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Plot fused and unfused attention kernel and end-to-end latency."""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

FUSED = [("avg_us", "Fused", "#ef476f")]
UNFUSED = [
    ("score_avg_us", "QKᵀ", "#03045e"),
    ("scaling_avg_us", "Scaling", "#005397"),
    ("softmax_avg_us", "Softmax", "#008cd8"),
    ("pv_avg_us", "Weights × V", "#85ceef"),
]
E2E = [
    ("kernel_us", "Kernel launch + wait", "#008cd8"),
    ("copy_us", "Host copies", "#d99102"),
    ("sync_us", "Synchronization", "#1b9e77"),
    ("other_us", "Other host work", "#ef476f"),
]


def read_times(path, implementation=None):
    with open(path, encoding="utf-8") as f:
        return {
            int(row["seq_len"]): row
            for row in csv.DictReader(f)
            if row.get("path") == implementation
        }


def draw_bars(ax, x, rows, components):
    valid = np.array([row["status"] == "ok" for row in rows])
    measured = [row for row, ok in zip(rows, valid) if ok]
    totals = np.zeros(len(rows))
    for key, label, color in components:
        values = np.array([float(row[key]) for row in measured]) / 1000
        ax.bar(x[valid], values, 0.32, bottom=totals[valid], label=label, color=color)
        totals[valid] += values

    for pos in x[~valid]:
        ax.plot(
            pos,
            0.055,
            "X",
            color="#dc2626",
            markersize=14,
            transform=ax.get_xaxis_transform(),
        )


def plot(device):
    fused = read_times(f"attention_{device}.csv")
    unfused = read_times(f"unfused_{device}.csv")
    e2e = [read_times(f"e2e_{device}.csv", path) for path in ("fused", "unfused")]
    if not fused or any(data.keys() != fused.keys() for data in [unfused, *e2e]):
        raise ValueError("Sequence lengths differ between sweeps")

    lengths = sorted(fused)
    x = np.arange(len(lengths))
    pairs = (x[:, None] + [-0.19, 0.19]).ravel()
    calls = [data[n] for n in lengths for data in e2e]
    fig, (kernel, end) = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")

    draw_bars(kernel, pairs[::2], [fused[n] for n in lengths], FUSED)
    draw_bars(kernel, pairs[1::2], [unfused[n] for n in lengths], UNFUSED)
    draw_bars(end, pairs, calls, E2E)

    kernel.set_ylim(0, np.ceil(max(1, 1.12 * kernel.dataLim.ymax)))
    end.set_ylim(0, max(12, 1.12 * end.dataLim.ymax))
    kernel.set_ylabel("Latency (ms)")
    for ax, title in [(kernel, "Kernel Execution Time"), (end, "End-to-End Latency")]:
        ax.set_title(title, loc="center")
        ax.text(
            0.02,
            0.97,
            "Fused left · Unfused right",
            transform=ax.transAxes,
            va="top",
            fontsize=8,
        )
        ax.set_xticks(x, lengths)
        ax.set_xlim(-0.5, len(lengths) - 0.5)
        ax.set_xlabel("Sequence length")
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="lightgray", linestyle="--", alpha=0.7)
        ax.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, -0.16),
            ncol=len(ax.containers),
            fontsize=8,
            handlelength=1.2,
            columnspacing=1.2,
        )

    output = Path(__file__).parent / "figures" / f"attention_{device}.png"
    output.parent.mkdir(exist_ok=True)
    fig.savefig(output, dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("device", choices=["xdna1", "xdna2"])
    args = parser.parse_args()
    plot(args.device)
