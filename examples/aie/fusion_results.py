# Copyright Allo authors. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Read native and staged AIE profiling results and compare mean latencies."""

import csv
import math
from pathlib import Path
import re

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure


SIZES = {
    "gemm": (128, 256, 512, 1024, 2048),
    "attention": (64, 128, 256, 512, 1024, 2048),
}
PHASES = ("context", "prepare", "transfer", "execution", "other")
VARIANTS = {
    "fresh": ("Unfused · fresh contexts", "#376489"),
    "resident": ("Unfused · resident contexts", "#D18F38"),
    "fused": ("Fused Allo", "#27846C"),
}


def native_means(log: Path, workload: str, sizes: tuple) -> dict[int, float]:
    """Read one native host mean in microseconds for every marked size."""
    expected = set(sizes)
    if not expected or len(expected) != len(sizes):
        raise ValueError("Expected a nonempty sequence of distinct sizes")
    means = {}
    size = None
    with log.open() as stream:
        for number, line in enumerate(stream, 1):
            line = line.strip()
            if line.startswith("Fusion benchmark:"):
                marker = re.fullmatch(r"Fusion benchmark: (\w+) (\d+)", line)
                if not marker or marker[1] != workload:
                    raise ValueError(f"{log}:{number}: invalid {workload} marker")
                if size is not None and size not in means:
                    raise ValueError(f"{log}:{number}: missing native mean for {size}")
                size = int(marker[2])
                if size not in expected or size in means:
                    raise ValueError(
                        f"{log}:{number}: unexpected or repeated size {size}"
                    )
            elif line.startswith("Avg NPU execution time:"):
                match = re.fullmatch(r"Avg NPU execution time: (\S+)us", line)
                if not match or size is None or size in means:
                    raise ValueError(f"{log}:{number}: unexpected native mean")
                value = float(match[1])
                if not math.isfinite(value) or value <= 0:
                    raise ValueError(f"{log}:{number}: invalid native mean {value}")
                means[size] = value
    if expected != means.keys():
        raise ValueError(
            f"{log}: missing native means for {sorted(expected - means.keys())}"
        )
    return means


def sample_means(path: Path, iters: int) -> dict:
    """Average strictly ordered host timings, preserving nanoseconds until conversion."""
    if iters < 1:
        raise ValueError("Expected at least one timed iteration")
    columns = [f"{name}_ns" for name in ("total", *PHASES)]
    sums = dict.fromkeys(columns, 0)
    count = 0
    with path.open(newline="") as stream:
        reader = csv.DictReader(stream)
        if set(reader.fieldnames or ()) != {"iteration", *columns}:
            raise ValueError(f"{path}: invalid timing columns")
        for count, row in enumerate(reader, 1):
            try:
                index = int(row["iteration"])
                values = {key: int(row[key]) for key in columns}
            except (TypeError, ValueError) as error:
                raise ValueError(
                    f"{path}:{reader.line_num}: invalid timing row"
                ) from error
            if (
                index != count
                or None in row
                or any(value < 0 for value in values.values())
                or values["total_ns"] <= 0
                or values["total_ns"] != sum(values[f"{phase}_ns"] for phase in PHASES)
            ):
                raise ValueError(
                    f"{path}:{reader.line_num}: invalid iteration or durations"
                )
            for key, value in values.items():
                sums[key] += value
    if count != iters:
        raise ValueError(f"{path}: expected {iters} samples, found {count}")
    return {
        "mean_us": sums["total_ns"] / (1000 * iters),
        **{f"{phase}_us": sums[f"{phase}_ns"] / (1000 * iters) for phase in PHASES},
    }


def variants(workload, size):
    """Return the measured implementations at this workload and size."""
    if size not in SIZES.get(workload, ()):
        raise ValueError(f"Unsupported {workload} size {size}")
    if workload == "attention" and size == 2048:
        return ("fused",)
    return ("fresh", "resident", "fused")


def _plot(path, workload, data):
    sizes = SIZES[workload]
    fig = Figure(figsize=(9, 4.8), layout="constrained")
    FigureCanvasAgg(fig)
    ax = fig.subplots()
    width = 0.23
    for group, size in enumerate(sizes):
        group_variants = variants(workload, size)
        for index, variant in enumerate(group_variants):
            row = data[workload, size, variant]
            label, color = VARIANTS[variant]
            x = group + (index - (len(group_variants) - 1) / 2) * width
            height = row["mean_us"] / 1000
            ax.bar(
                x,
                height,
                width * 0.93,
                color=color,
                label=label if group == 0 else None,
            )
            if variant == "fused":
                ratio = row["speedup_vs_fresh"]
                label = f"{ratio:.2f}×" if ratio is not None else "fused only"
                ax.annotate(
                    label,
                    (x, height),
                    xytext=(0, 4),
                    textcoords="offset points",
                    ha="center",
                    fontsize=9,
                )
    ax.set_title(
        "Two independent BF16 GEMMs" if workload == "gemm" else "BF16 attention"
    )
    ax.set_ylabel("Mean latency (ms)")
    ax.set_xlabel("Rows per GEMM (M)" if workload == "gemm" else "Sequence length")
    ax.set_xticks(range(len(sizes)), sizes)
    ax.set_ylim(bottom=0, top=ax.get_ylim()[1] * 1.10)
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="upper left", frameon=False)
    fig.text(
        0.5,
        -0.04,
        "Ratios show speedup over the fresh unfused baseline.",
        ha="center",
        fontsize=9,
    )
    fig.savefig(path, dpi=180, bbox_inches="tight")


def write_results(root: Path, rows: list[dict]):
    """Write a complete summary and a grouped mean-latency chart for each workload."""
    data = {}
    for row in rows:
        key = (row["workload"], row["size"], row["variant"])
        if key in data:
            raise ValueError(f"Duplicate result for {key}")
        if not math.isfinite(row["mean_us"]) or row["mean_us"] <= 0:
            raise ValueError(f"Invalid mean latency for {key}")
        data[key] = dict(row)

    workloads = {row["workload"] for row in rows}
    if not workloads or not workloads <= SIZES.keys():
        raise ValueError(f"Invalid workloads {workloads}")
    expected = [
        (workload, size, variant)
        for workload, sizes in SIZES.items()
        if workload in workloads
        for size in sizes
        for variant in variants(workload, size)
    ]
    if set(expected) != data.keys():
        raise ValueError(
            f"Missing results {set(expected) - data.keys()}, unexpected results {data.keys() - set(expected)}"
        )
    for key in expected:
        workload, size, _ = key
        fresh = data.get((workload, size, "fresh"))
        data[key]["speedup_vs_fresh"] = (
            fresh["mean_us"] / data[key]["mean_us"] if fresh else None
        )

    columns = (
        "workload",
        "size",
        "variant",
        "warmup",
        "iters",
        "mean_us",
        "speedup_vs_fresh",
        *(f"{phase}_us" for phase in PHASES),
        "logical_handoffs",
        "handoff_bytes",
        "output_readback_bytes",
    )
    root.mkdir(parents=True, exist_ok=True)
    for workload in workloads:
        _plot(root / f"{workload}.png", workload, data)
    # The driver treats the published summary as a completed run.
    pending = root / "summary.csv.tmp"
    with pending.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(data[key] for key in expected)
    pending.replace(root / "summary.csv")
