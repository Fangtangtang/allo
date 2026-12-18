# Copyright Allo authors. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

CURVES = {
    "template": ("MLIR-AIE Template", "#008cd8", ".-"),
    "compute_only": ("Allo (Full I/O)", "#1b9e77", ".--"),
    "partitioned": ("Allo", "#ef476f", ".:"),
}


def load_curves(sweep, baseline):
    allo = pd.read_csv(sweep)
    template = pd.read_csv(baseline).assign(mode="template")
    data = pd.concat([allo, template], ignore_index=True)
    data["tiles"] = data["rows"] * data["cols"]
    # Keep every swept intensity, even when all measurements there failed.
    data["gops"] = data["gops"].where(data["status"] == "ok")
    keys = ["dtype", "tiles", "arithmetic_intensity_ops_per_byte", "mode"]
    tops = data.groupby(keys)["gops"].max().unstack("mode") / 1000
    # The original XDNA2 template sweep omitted the BFP16 flag and this column.
    bf16 = template[template["dtype"] == "bf16"]
    template_bfp16 = "mmul_dtype" in bf16 and bf16["mmul_dtype"].eq("bfp16").all()
    return data["device"].unique().item(), tops, template_bfp16


def plot(sweep, baseline):
    device, tops, template_bfp16 = load_curves(sweep, baseline)
    output = Path(__file__).parent / "figures"
    output.mkdir(exist_ok=True)
    titles = {"i16": "INT16", "i8": "INT8", "bf16": "BF16"}
    for dtype, title in titles.items():
        panels = tops.loc[dtype].groupby(level="tiles")
        fig, axes = plt.subplots(
            1,
            len(panels),
            figsize=(4 * len(panels), 2.5),
            sharex=True,
            squeeze=False,
            layout="constrained",
        )
        if device == "xdna2" and dtype == "bf16" and not template_bfp16:
            fig.suptitle(
                "Mixed precision (inferred)  ·  MLIR-AIE Template uses BF16, "
                "Allo uses BFP16 emulation",
                fontsize=11,
                color="#993c16",
            )
        for ax, (tiles, panel) in zip(axes.flat, panels):
            panel = panel.droplevel("tiles")
            for mode, (label, color, style) in CURVES.items():
                if mode not in panel or panel[mode].isna().all():
                    continue
                if mode == "compute_only" and panel[mode].isna().any():
                    continue
                ax.plot(
                    panel.index,
                    panel[mode],
                    style,
                    label=label,
                    color=color,
                    linewidth=2,
                    markersize=9,
                )
            ax.set(
                title=f"{title} ({tiles} compute tiles)",
                xlabel="Arithmetic Intensity (OPs/byte)",
                ylabel="Performance (TOP/s)",
                ylim=(0, None),
            )
            ax.set_axisbelow(True)
            ax.grid(color="lightgray", linestyle="--", alpha=0.7)
            ax.legend(
                loc="lower right" if device == "xdna2" else "best",
                fontsize=8,
                handlelength=3,
                labelspacing=0.15,
            )
        axes[0, 0].set_xlim(left=0)
        fig.savefig(output / f"partial_array_{device}_{dtype}.png", dpi=300)
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Plot partial-array GEMM performance")
    parser.add_argument("sweep")
    parser.add_argument("baseline")
    args = parser.parse_args()
    plot(args.sweep, args.baseline)
