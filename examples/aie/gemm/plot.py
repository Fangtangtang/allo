# Copyright Allo authors. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

# AIE H clocks reported by the XDNA driver.
CLOCK_MHZ = {"xdna1": 1028, "xdna2": 1800}

# (dtype, m, n, k) -> (r, s, t, shortest traced matrix multiply in cycles)
KERNELS = {
    "xdna1": {
        ("i16", 64, 64, 64): (4, 4, 4, 5337),
        ("i8", 64, 128, 64): (4, 8, 8, 2861),
        ("bf16", 64, 64, 64): (4, 8, 4, 2777),
    },
    "xdna2": {
        ("i16", 64, 64, 64): (4, 4, 8, 6809),
        ("i8", 64, 128, 64): (8, 8, 8, 3649),
        ("bf16", 64, 64, 64): (8, 8, 8, 4357),  # BFP16 emulation
    },
}


def peak_rates(device, tiles):
    peaks = {}
    for p in tiles.itertuples():
        r, s, t, cycles = KERNELS[device][p.dtype, p.m, p.n, p.k]
        macs = r * s * t
        required = p.m * p.n * p.k // macs
        array = 2 * macs * p.rows * p.cols * CLOCK_MHZ[device] / 1e6
        peaks[p.dtype] = array, array * required / cycles
    return peaks


def load_curves(sweep, baseline):
    allo = pd.read_csv(sweep).query("status == 'ok'")
    device = allo["device"].unique().item()
    manual = pd.read_csv(baseline).query(
        "flow == 'mlir-aie' and status == 'success' and validation == 'passed'"
    )
    manual["dtype"] = manual["dtype"].replace({"int16": "i16", "int8": "i8"})
    keys = ["device", "dtype", "M", "N", "K", "m", "n", "k"]
    if device == "xdna2":
        # Keep Allo cases even when the eight-column template cannot run them.
        manual = manual.query("npu_columns == 8")
        data = allo.merge(manual[keys + ["raw_gflops"]], on=keys, how="left")
    else:
        data = allo.query("baseline_supported").merge(
            manual[keys + ["raw_gflops"]], on=keys
        )

    # Each implementation can peak at a different shape for the same intensity.
    groups = data.groupby(["dtype", "arithmetic_intensity_ops_per_byte"])
    tops = groups[["raw_gflops", "gops"]].max() / 1000
    tops.columns = ["MLIR-AIE Template", "Allo"]
    tiles = data[["dtype", "m", "n", "k", "rows", "cols"]].drop_duplicates()
    return device, tops, peak_rates(device, tiles)


def draw_peaks(ax, array, kernel, bfp16=False):
    array_label = "BFP16 array peak" if bfp16 else "Array peak"
    for value, label, color, style in (
        (array, array_label, "#404755", "--"),
        (kernel, "Kernel peak", "#199B69", ":"),
    ):
        ax.axhline(value, color=color, linestyle=style, linewidth=1.4, zorder=1.8)
        ax.annotate(
            f"{label}  {value:.2f}",
            (0.02, value),
            xycoords=("axes fraction", "data"),
            xytext=(0, 3),
            textcoords="offset points",
            color=color,
            fontsize=8,
        )
    ax.set_ylim(0, 1.13 * ax.dataLim.ymax)


def plot(sweep, baseline):
    device, tops, peaks = load_curves(sweep, baseline)
    fig, axes = plt.subplots(1, 3, figsize=(12, 2.5), layout="constrained")
    titles = {"i16": "INT16", "i8": "INT8", "bf16": "BF16"}
    for ax, (dtype, title) in zip(axes, titles.items()):
        for (label, curve), color in zip(
            tops.loc[dtype].items(), ["#008cd8", "#ef476f"]
        ):
            curve = curve.dropna()
            ax.plot(
                curve.index,
                curve,
                label=label,
                color=color,
                linewidth=2,
                marker=".",
                markersize=9,
            )
        ax.set(
            title=title,
            xlabel="Arithmetic Intensity (OPs/byte)",
            ylabel="Performance (TOP/s)",
            xlim=(0, None),
        )
        ax.set_axisbelow(True)
        ax.grid(color="lightgray", linestyle="--", alpha=0.7)
        draw_peaks(ax, *peaks[dtype], bfp16=device == "xdna2" and dtype == "bf16")
        ax.legend(loc="best" if device == "xdna2" else "lower right", fontsize=8)

    output = Path(__file__).parent / "figures" / f"whole_array_{device}.png"
    output.parent.mkdir(exist_ok=True)
    fig.savefig(output, dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Plot whole-array GEMM performance")
    parser.add_argument("sweep")
    parser.add_argument("baseline")
    args = parser.parse_args()
    plot(args.sweep, args.baseline)
