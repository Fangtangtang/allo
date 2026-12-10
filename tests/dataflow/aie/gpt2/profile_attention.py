# Copyright Allo authors. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build sweep projects, run the compiled XRT host and verify its results."""

import argparse
import csv
import hashlib
import json
import math
import os
import shlex
import statistics
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch


ROOT = Path(__file__).resolve().parent
GENERATOR = ROOT / "test_attn_bf16.py"
SIZES = (64, 128, 256, 512, 1024)
HEAD_DIM = 64
ARTIFACTS = [
    f"{stage}.prj/{file}"
    for stage in ("attn_score", "scaling", "softmax", "gemm")
    for file in ("build/final.xclbin", "insts.txt")
] + [
    "attn_score.prj/input0.data",
    "attn_score.prj/input1.data",
    "gemm.prj/input1.data",
    "gemm.prj/output2.data",
]


def hashes(files, base):
    result = {}
    for file in files:
        with (base / file).open("rb") as stream:
            if not os.fstat(stream.fileno()).st_size:
                raise ValueError(f"Empty benchmark file: {stream.name}")
            result[str(file)] = hashlib.file_digest(stream, "sha256").hexdigest()
    return result


def build_inputs():
    allo = ROOT.parents[3] / "allo"
    target = "aie2p" if os.getenv("NPU2") == "1" else "aie2"
    device_kernels = Path(os.environ["MLIR_AIE_EXTERNAL_KERNEL_DIR"]) / target
    mm_dir = device_kernels
    if target == "aie2" and "ALLO_EXTERNAL_KERNEL_DIR" in os.environ:
        mm_dir = Path(os.environ["ALLO_EXTERNAL_KERNEL_DIR"])
    sources = [
        GENERATOR,
        allo / "library/aie/kernels/softmax_bf16.cc",
        mm_dir / "mm.cc",
        *(device_kernels / f for f in ("zero.cc", "add.cc", "mul.cc")),
        *(allo / "backend/aie").glob("*.py"),
        *(allo / "ir").glob("*.py"),
        allo / "customize.py",
        allo / "dataflow.py",
    ]
    return {
        "sources": hashes(sources, ROOT),
        "packages": {
            name: version(name)
            for name in ("mlir-aie", "llvm-aie", "numpy", "ml_dtypes", "torch")
        },
        "target": target,
        "mapping_env": {
            name: os.environ.get(name)
            for name in ("FACTOR", "COALESCE_MORE", "FORCE_UNROLL_INDEX")
        },
    }


def verify(project, output, n, log):
    def bits(path, shape):
        if path.stat().st_size != math.prod(shape) * 2:
            raise ValueError(f"Unexpected BF16 tensor size: {path}")
        return np.fromfile(path, dtype="<u2").reshape(shape)

    def bf16(raw):
        return torch.from_numpy(raw.view(np.int16)).view(torch.bfloat16)

    q = bf16(bits(project / "attn_score.prj/input0.data", (n, HEAD_DIM)))
    kt = bf16(bits(project / "attn_score.prj/input1.data", (HEAD_DIM, n)))
    v = bf16(bits(project / "gemm.prj/input1.data", (n, HEAD_DIM)))
    actual_bits = bits(output, (n, HEAD_DIM))
    saved = bits(project / "gemm.prj/output2.data", (n, HEAD_DIM))
    actual = bf16(actual_bits).float()
    with torch.inference_mode():
        reference = (torch.softmax((q @ kt) / math.sqrt(HEAD_DIM), dim=-1) @ v).float()
    differences = np.count_nonzero(actual_bits != saved)
    message = (
        f"Saved GEMM output mismatches: {differences}/{n * HEAD_DIM}\n"
        f"PyTorch BF16 max absolute error: {(actual-reference).abs().max().item():.8g}\n"
    )
    print(message, end="", flush=True)
    log.write_text(message)
    if not (torch.isfinite(actual).all() and torch.isfinite(reference).all()):
        raise ValueError("Nonfinite attention output or reference")
    np.testing.assert_allclose(actual.numpy(), reference.numpy(), atol=0.1, rtol=1e-7)
    if differences:
        raise ValueError("Final BF16 bits differ from the saved GEMM output")
    with log.open("a") as stream:
        print("Verification passed", file=stream)
    print("Verification passed", flush=True)


def cached_project(marker, inputs, n):
    try:
        saved = json.loads(marker.read_text())
        return (
            saved["N"] == n
            and saved["build_inputs"] == inputs
            and saved["artifacts"] == hashes(ARTIFACTS, marker.parent)
        )
    except (OSError, ValueError, KeyError, TypeError):
        return False


def run_point(args, n, inputs):
    project = ROOT / "build/attention-projects" / str(n) if args.sweep else ROOT
    results = args.results / str(n) if args.sweep else args.results
    results.mkdir(exist_ok=True)
    marker = project / "verified.json"
    generator_cmd = [
        sys.executable,
        str(GENERATOR),
        "--size",
        str(n),
        "--project-dir",
        str(project),
    ]
    if args.sweep and not cached_project(marker, inputs, n):
        project.mkdir(parents=True, exist_ok=True)
        marker.unlink(missing_ok=True)
        build_log = results / "build.log"
        print(f"Building N={n}. Logs: {build_log}", flush=True)
        with build_log.open("w") as log:
            print(shlex.join(generator_cmd), file=log, flush=True)
            subprocess.run(
                generator_cmd,
                cwd=project,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
            )
    elif args.sweep:
        print(f"Reusing verified N={n} projects in {project}", flush=True)

    manifest = {"N": n, "artifacts": hashes(ARTIFACTS, project)}
    if args.sweep:
        manifest.update(build_inputs=inputs, generator=generator_cmd)
    output = results / "output.bf16"
    timings = results / "timings.csv"
    cmd = [
        str(args.results / "attention"),
        str(project),
        str(args.warmup),
        str(args.iters),
        str(output),
        str(timings),
        str(n),
    ]
    (results / "project.json").write_text(
        json.dumps(dict(manifest, run=cmd), indent=2) + "\n"
    )
    run = subprocess.run(
        cmd, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT
    )
    (results / "host.log").write_text(run.stdout)
    print(run.stdout, end="", flush=True)
    run.check_returncode()
    verify(project, output, n, results / "verification.txt")

    with timings.open() as stream:
        samples = sorted(
            int(row["dispatch_to_completion_us"]) for row in csv.DictReader(stream)
        )
    if len(samples) != args.iters or min(samples) < 0:
        raise ValueError(
            f"Expected {args.iters} nonnegative latency samples in {timings}"
        )
    if args.sweep and not marker.exists():
        marker.write_text(json.dumps(manifest, indent=2) + "\n")
    return (
        n,
        len(samples),
        round(statistics.mean(samples), 2),
        samples[0],
        statistics.median(samples),
        samples[math.ceil(0.95 * len(samples)) - 1],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("warmup", type=int)
    parser.add_argument("iters", type=int)
    parser.add_argument("--sweep", action="store_true")
    args = parser.parse_args()
    if args.sweep:
        inputs = build_inputs()
        rows = [run_point(args, n, inputs) for n in SIZES]
        header = ("N", "samples", "mean_us", "min_us", "median_us", "p95_us")
        with (args.results / "summary.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(header)
            writer.writerows(rows)
        for row in (header, *rows):
            print("  ".join(f"{value:>9}" for value in row))
    else:
        run_point(args, 1024, None)


if __name__ == "__main__":
    main()
