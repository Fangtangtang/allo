# Copyright Allo authors. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Sweep the manual MLIR-AIE whole-array GEMM template on 1, 2 and 4 XDNA2 columns."""

import argparse
import csv
import math
import re
import subprocess
import sys
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

from sweep import K_TILE, M_TILE, SIZES, TYPES

MAKEFILE = (
    Path(__file__).resolve().parents[4]
    / "mlir-aie/programming_examples/basic/matrix_multiplication/whole_array/Makefile"
)


def measure(workdir, dtype, M, N, K, n, cols):
    cmd = [
        "make",
        "-f",
        MAKEFILE,
        "run",
        "devicename=npu2",
        "use_iron=0",
        "use_placed=0",
        "b_col_maj=0",
        f"n_aie_cols={cols}",
        f"dtype_in={dtype}",
        f"dtype_out={dtype}",
        f"M={M}",
        f"N={N}",
        f"K={K}",
        f"m={M_TILE}",
        f"n={n}",
        f"k={K_TILE}",
        "runargs=--warmup 200 --iters 1000 --verify 0",
    ]
    if dtype == "bf16":
        # Match Allo's XDNA2 MMUL without replacing the template's Peano flags.
        cmd.append(
            "--eval=run: PEANOWRAP2P_FLAGS += "
            "-DAIE_API_EMULATE_BFLOAT16_MMUL_WITH_BFP16"
        )
    result = subprocess.run(cmd, cwd=workdir, stdout=subprocess.PIPE, text=True)
    match = re.search(
        r"Avg NPU matmul time: (\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)us", result.stdout
    )
    if result.returncode == 0 and match:
        avg = float(match[1])
        if avg > 0 and math.isfinite(avg):
            return avg
    print(result.stdout, file=sys.stderr)
    return None


def sweep(output, dtypes=TYPES):
    failed = False
    with open(output, "x", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            "device dtype M N K m n k rows cols arithmetic_intensity_ops_per_byte "
            "avg_us gops baseline_supported status mode device_type row_num col_num "
            "mmul_dtype".split()
        )
        for dtype in dtypes:
            _, n, size = TYPES[dtype]
            mmul_dtype = "bfp16" if dtype == "bf16" else dtype
            # Host and kernel filenames omit the dtype, so reuse builds only within it.
            with TemporaryDirectory() as workdir:
                for cols, M, N, K in product((1, 2, 4), SIZES, SIZES, SIZES):
                    ops = 2 * M * N * K
                    intensity = ops / (size * (M * K + K * N + M * N))
                    supported = N % (n * cols) == 0
                    if supported:
                        avg = measure(workdir, dtype, M, N, K, n, cols)
                        status = "ok" if avg else "failed"
                        failed |= avg is None
                    else:
                        avg, status = None, "unsupported"
                    gops = ops / (1000 * avg) if avg else None
                    row = ("xdna2", dtype, M, N, K, M_TILE, n, K_TILE, 4, cols)
                    extra = ("partitioned", "npu2", 4, cols, mmul_dtype)
                    writer.writerow(
                        (*row, intensity, avg, gops, supported, status, *extra)
                    )
                    f.flush()
                    print(cols, dtype, M, N, K, status, flush=True)
    return int(failed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="gemm_xdna2_partial_baseline.csv")
    parser.add_argument("--dtype", choices=TYPES, help="Sweep only this data type")
    args = parser.parse_args()
    if not MAKEFILE.is_file():
        parser.error(f"Missing MLIR-AIE template: {MAKEFILE}")
    sys.exit(sweep(args.output, [args.dtype] if args.dtype else TYPES))
