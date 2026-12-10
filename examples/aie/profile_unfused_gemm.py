# Copyright Allo authors. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build and profile two sequential, independent BF16 GEMMs on XRT device 0.

Each pair uses the same A and B values and separate device buffers for each
dispatch. Each sample is one wall-clock delta from the first launch through
the second completion. After GEMM 1 finishes, the host syncs its output and
copies it to host memory on every pass. The default fresh handoff then creates
a new XRT context for GEMM 2, binds the kernel, allocates buffers, and writes
and syncs the instructions and operands before launching GEMM 2. The xclbin
is registered once and the first context stays resident. GEMM 2 readback and
output file writes occur after timing. The resident handoff reuses the first
context and uploads both sets of inputs before warmup.
"""

import argparse
import csv
import math
import os
from pathlib import Path
import shlex
import statistics
import subprocess
import tempfile

import numpy as np
from ml_dtypes import bfloat16


ROOT = Path(__file__).resolve().parent
DEFAULT_PROJECT_ROOT = ROOT / "exp"
SIZES = (128, 256, 512, 1024, 2048)
N, K, TILE = 3072, 768, 64


def project_path(m, project_root=DEFAULT_PROJECT_ROOT):
    return project_root / f"unfused_ffn_{m}.prj"


def compile_project(m, project_root=DEFAULT_PROJECT_ROOT):
    from allo.ir.types import bfloat16 as allo_bfloat16
    from gemm import build_gemm_project

    project_root.mkdir(parents=True, exist_ok=True)
    project = project_path(m, project_root)
    print(f"Compiling single GEMM for M={m} in {project}", flush=True)
    build_gemm_project(
        m, N, K, m // TILE, N // TILE, K // TILE, allo_bfloat16, allo_bfloat16, project
    )


def compile_host(executable):
    flags = subprocess.check_output(
        ["pkg-config", "--cflags", "--libs", "xrt"], text=True
    )
    compiler = shlex.split(os.environ.get("CXX", "g++-13"))
    subprocess.run(
        [
            *compiler,
            "-std=c++23",
            "-O2",
            ROOT / "unfused_gemm.cpp",
            "-o",
            executable,
            *shlex.split(flags),
        ],
        check=True,
    )


def profile_shape(
    executable, m, warmup, iters, data, handoff, project_root=DEFAULT_PROJECT_ROOT
):
    project = project_path(m, project_root)
    for artifact in ("build/final.xclbin", "insts.txt"):
        if not (project / artifact).is_file():
            raise FileNotFoundError(f"Missing {project / artifact}. Build M={m} first.")
    data.mkdir()
    rng = np.random.default_rng(seed=m)
    a = (rng.random((m, K), dtype=np.float32) * 0.1).astype(bfloat16)
    b = (rng.random((K, N), dtype=np.float32) * 0.1).astype(bfloat16)
    a.tofile(data / "input0.bf16")
    b.tofile(data / "input1.bf16")
    print(
        f"Profiling M={m} with {handoff} handoff, {warmup} warmup pairs "
        f"and {iters} measured pairs",
        flush=True,
    )
    subprocess.run(
        [executable, project.parent, str(m), str(warmup), str(iters), data, handoff],
        check=True,
    )

    reference = a.astype(np.float32) @ b.astype(np.float32)
    for output in ("output0.bf16", "output1.bf16"):
        actual = np.fromfile(data / output, dtype=bfloat16).reshape(m, N)
        np.testing.assert_allclose(
            actual.astype(np.float32),
            reference,
            rtol=0,
            atol=0.1,
            err_msg=str(data / output),
        )

    with (data / "timings.csv").open(newline="") as stream:
        pairs = sorted(float(row["pair_us"]) for row in csv.DictReader(stream))
    if len(pairs) != iters or not all(math.isfinite(t) and t > 0 for t in pairs):
        raise ValueError(f"Invalid timing samples for M={m} in {data}")
    mean = statistics.mean(pairs)
    print(f"M={m}: both outputs verified, mean pair delta {mean:.3f} us", flush=True)
    return (
        m,
        N,
        K,
        warmup,
        iters,
        round(mean, 3),
        pairs[0],
        round(statistics.median(pairs), 3),
        pairs[math.ceil(0.95 * iters) - 1],
        handoff,
    )


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Run in the activated allo environment. Each profile writes "
        "per-iteration timings and summary.csv under build/.",
    )
    parser.add_argument(
        "--project-root",
        type=Path,
        default=DEFAULT_PROJECT_ROOT,
        help="Directory for compiled single-GEMM projects (default: examples/aie/exp).",
    )
    parser.add_argument(
        "--sizes",
        type=int,
        nargs="+",
        choices=SIZES,
        default=SIZES,
        help="Sequence lengths to sweep (default: all five).",
    )
    parser.add_argument(
        "--warmup", type=int, default=200, help="Warmup pairs per size (default: 200)."
    )
    parser.add_argument(
        "--iters",
        type=int,
        default=1000,
        help="Measured pairs per size (default: 1000).",
    )
    parser.add_argument(
        "--handoff",
        choices=("fresh", "resident"),
        default="fresh",
        help="Prepare GEMM 2 after GEMM 1 finishes (fresh, default), or reuse "
        "the current context with preloaded buffers (resident).",
    )
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--build-only",
        action="store_true",
        help="Compile the selected single-GEMM projects and exit.",
    )
    modes.add_argument(
        "--profile-only",
        action="store_true",
        help="Profile previously compiled single-GEMM projects.",
    )
    args = parser.parse_args()
    if args.warmup < 0 or args.iters < 1:
        parser.error("--warmup must be nonnegative and --iters must be positive")
    if len(set(args.sizes)) != len(args.sizes):
        parser.error("--sizes contains a duplicate sequence length")

    if not args.profile_only:
        for m in args.sizes:
            compile_project(m, args.project_root.resolve())
    if args.build_only:
        return

    build = ROOT / "build"
    build.mkdir(exist_ok=True)
    results = Path(tempfile.mkdtemp(prefix=f"unfused-gemm-{args.handoff}-", dir=build))
    print(f"Results directory: {results}", flush=True)
    executable = results / "unfused_gemm"
    compile_host(executable)
    with (results / "summary.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            (
                "M",
                "N",
                "K",
                "warmup",
                "iters",
                "mean_pair_us",
                "min_pair_us",
                "median_pair_us",
                "p95_pair_us",
                "handoff",
            )
        )
        for m in args.sizes:
            writer.writerow(
                profile_shape(
                    executable,
                    m,
                    args.warmup,
                    args.iters,
                    results / str(m),
                    args.handoff,
                    args.project_root.resolve(),
                )
            )
            stream.flush()


if __name__ == "__main__":
    main()
