# Copyright Allo authors. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Verify native Allo timings and measure the unfused baselines on XRT device 0.

profile_fusion.sh runs the two direct examples in fresh directories first.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import shlex
import subprocess
import sys
from importlib.metadata import version

import torch

from fusion_results import SIZES, native_means, sample_means, variants, write_results
from fusion_verify import verify_baseline, verify_native

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
STAGED = REPO / "tests/dataflow/aie/gpt2"
EXAMPLES = {"gemm": HERE / "multi_gemm.py", "attention": HERE / "attention.py"}
STAGES = ("attn_score.prj", "scaling.prj", "softmax.prj", "gemm.prj")
COUNTS = {"gemm": (200, 1000), "attention": (20, 100)}
FLAGS = (
    "NPU2",
    "ENABLE_AGGRESSIVE_PORT_UTILIZATION_PATCH",
    "FACTOR",
    "COALESCE_MORE",
    "FORCE_UNROLL_INDEX",
    "ALLO_EXTERNAL_KERNEL_DIR",
)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def binary_hashes(project):
    return {
        name: digest(project / name) for name in ("build/final.xclbin", "insts.txt")
    }


def output(*args):
    return subprocess.check_output(args, cwd=REPO, text=True).strip()


def record_manifest(root, manifest):
    pending = root / "manifest.json.tmp"
    pending.write_text(json.dumps(manifest, indent=2) + "\n")
    pending.replace(root / "manifest.json")


def metadata():
    device = Path("/sys/class/accel/accel0/device").resolve(strict=True)
    sources = [
        *EXAMPLES.values(),
        HERE / "gemm.py",
        HERE / "profile_unfused_gemm.py",
        HERE / "unfused_gemm.cpp",
        HERE / "profile_fusion.sh",
        Path(__file__).resolve(),
        HERE / "fusion_results.py",
        HERE / "fusion_verify.py",
        STAGED / "test.cpp",
        STAGED / "test_attn_bf16.py",
        REPO / "allo/library/aie/modules/gemm.py",
        REPO / "allo/library/aie/modules/flash_attn.py",
        REPO / "allo/backend/aie/utils.py",
        REPO / "allo/backend/aie/mlir_codegen.py",
        REPO / "allo/backend/aie/__init__.py",
    ]
    kernel_dir = REPO / "allo/library/aie/kernels"
    sources.extend(
        kernel_dir / name for name in ("mm.cc", "softmax_bf16.cc", "attn_out.cc")
    )
    arch = "aie2p" if os.getenv("NPU2") == "1" else "aie2"
    external = Path(os.environ["MLIR_AIE_EXTERNAL_KERNEL_DIR"]) / arch
    compiler = shlex.split(os.environ.get("CXX", "g++-13"))
    return {
        "timing_scope": "First launch through final completion, before final readback",
        "seeds": {"gemm": "numpy.default_rng(M)", "attention": "numpy.RandomState(42)"},
        "counts": {w: {"warmup": n, "iters": i} for w, (n, i) in COUNTS.items()},
        "git_commit": output("git", "rev-parse", "HEAD"),
        "source_sha256": {str(p.relative_to(REPO)): digest(p) for p in sources},
        "external_kernel_sha256": {
            str(external / name): digest(external / name)
            for name in ("mm.cc", "add.cc", "mul.cc", "zero.cc")
        },
        "device": {
            "pci_path": str(device),
            **{
                key: (device / key).read_text().strip()
                for key in ("vbnv", "fw_version")
                if (device / key).is_file()
            },
        },
        "toolchain": {
            "platform": platform.platform(),
            "python": sys.version,
            "compiler": output(*compiler, "--version").splitlines()[0],
            "xrt": output("pkg-config", "--modversion", "xrt"),
            **{
                p: version(p)
                for p in (
                    "numpy",
                    "ml_dtypes",
                    "torch",
                    "matplotlib",
                    "mlir-aie",
                    "llvm-aie",
                )
            },
        },
        "environment": {
            k: os.getenv(k)
            for k in (
                *FLAGS,
                "CONDA_PREFIX",
                "MLIR_AIE_INSTALL_DIR",
                "MLIR_AIE_EXTERNAL_KERNEL_DIR",
                "PEANO_INSTALL_DIR",
                "LLVM_BUILD_DIR",
            )
        },
        "build_overrides": {
            "gemm/fused": {
                "FACTOR": "2",
                "ENABLE_AGGRESSIVE_PORT_UTILIZATION_PATCH": "1",
            },
            "attention/fused": {
                "ALLO_EXTERNAL_KERNEL_DIR": str(REPO / "allo/library/aie/kernels")
                + "/",
                "ENABLE_AGGRESSIVE_PORT_UTILIZATION_PATCH": "1",
                "COALESCE_MORE": "1",
                "FORCE_UNROLL_INDEX": "0",
            },
            "baseline": {"ENABLE_AGGRESSIVE_PORT_UTILIZATION_PATCH": "1"},
        },
        "commands": [],
        "points": [],
    }


def command_record(args, cwd, log):
    return {"argv": [str(v) for v in args], "cwd": str(cwd), "log": str(log)}


def run_logged(args, cwd, log, manifest):
    record = command_record(args, cwd, log)
    manifest["commands"].append(record)
    print(f"Running {shlex.join(record['argv'])}\n  log: {log}", flush=True)
    with log.open("w") as stream:
        result = subprocess.run(
            record["argv"], cwd=cwd, stdout=stream, stderr=subprocess.STDOUT
        )
    record["exit_code"] = result.returncode
    if result.returncode:
        print(
            "\n".join(log.read_text(errors="replace").splitlines()[-24:]),
            file=sys.stderr,
        )
        result.check_returncode()


def native_project(root, workload, size):
    prefix = "ffn" if workload == "gemm" else "fa"
    return root / workload / "fused" / f"{prefix}_{size}.prj"


def result_row(workload, size, variant, measurements):
    warmup, iters = COUNTS[workload]
    # One N×N BF16 read plus one upload on each of three attention boundaries.
    handoffs = 3 if (workload, variant) == ("attention", "fresh") else 0
    gemm_read = size * 3072 * 2 if workload == "gemm" and variant != "fused" else 0
    return dict(
        workload=workload,
        size=size,
        variant=variant,
        warmup=warmup,
        iters=iters,
        **measurements,
        logical_handoffs=handoffs,
        handoff_bytes=handoffs * 2 * size * size * 2,
        output_readback_bytes=gemm_read,
    )


def collect_native(root, workload, manifest):
    cwd = root / workload / "fused"
    log = cwd / "host.log"
    means = native_means(log, workload, SIZES[workload])
    manifest["commands"].append(
        command_record([sys.executable, "-u", EXAMPLES[workload]], cwd, log)
    )
    rows = []
    for size, mean in means.items():
        project = native_project(root, workload, size)
        check = verify_native(workload, size, project)
        manifest["points"].append(
            {
                "workload": workload,
                "variant": "fused",
                "size": size,
                "verification": check,
                "project": str(project),
                "program_sha256": binary_hashes(project),
                "tensor_sha256": {
                    p.name: digest(p) for p in sorted(project.glob("*.data"))
                },
                "host_sha256": digest(project / "build/top"),
            }
        )
        rows.append(result_row(workload, size, "fused", {"mean_us": mean}))
    return rows


def build_baselines(root, manifest):
    compiler = shlex.split(os.environ.get("CXX", "g++-13"))
    flags = shlex.split(output("pkg-config", "--cflags", "--libs", "xrt"))
    for workload, source in (
        ("gemm", HERE / "unfused_gemm.cpp"),
        ("attention", STAGED / "test.cpp"),
    ):
        work = root / workload
        run_logged(
            [*compiler, "-std=c++23", "-O2", source, "-o", work / "baseline", *flags],
            work,
            work / "compile-host.log",
            manifest,
        )
    work = root / "gemm"
    run_logged(
        [
            sys.executable,
            HERE / "profile_unfused_gemm.py",
            "--build-only",
            "--project-root",
            work / "projects",
        ],
        work,
        work / "compile-projects.log",
        manifest,
    )
    for size in SIZES["attention"]:
        if size == 2048:
            continue
        project = root / "attention/projects" / str(size)
        project.mkdir(parents=True, exist_ok=True)
        run_logged(
            [
                sys.executable,
                STAGED / "test_attn_bf16.py",
                "--size",
                size,
                "--project-dir",
                project,
            ],
            project,
            project / "compile.log",
            manifest,
        )


def collect_baseline(root, workload, size, variant, manifest):
    work = root / workload
    data = work / variant / str(size)
    data.mkdir(parents=True, exist_ok=True)
    inputs = native_project(root, workload, size)
    warmup, iters = COUNTS[workload]
    timings = data / "timings.csv"
    if workload == "gemm":
        project = work / "projects" / f"unfused_ffn_{size}.prj"
        programs = binary_hashes(project)
        args = [project.parent, size, warmup, iters, data, variant, inputs]
    else:
        project = work / "projects" / str(size)
        programs = {stage: binary_hashes(project / stage) for stage in STAGES}
        args = [
            project,
            warmup,
            iters,
            data / "output0.bf16",
            timings,
            size,
            variant,
            inputs,
        ]
    run_logged([work / "baseline", *args], work, data / "host.log", manifest)
    check = verify_baseline(workload, size, inputs, data)
    names = (
        ("output0.bf16", "output1.bf16") if workload == "gemm" else ("output0.bf16",)
    )
    outputs = {name: digest(data / name) for name in names}
    if variant == "resident":
        fresh = work / "fresh" / str(size)
        for name, checksum in outputs.items():
            if digest(fresh / name) != checksum:
                raise ValueError(
                    f"Fresh and resident {workload} differ at size {size}: {name}"
                )
        check["bitwise_matches_fresh"] = True
    manifest["points"].append(
        {
            "workload": workload,
            "variant": variant,
            "size": size,
            "inputs_from": str(inputs),
            "project": str(project),
            "program_sha256": programs,
            "host_sha256": digest(work / "baseline"),
            "verification": check,
            "outputs_sha256": outputs,
        }
    )
    return result_row(workload, size, variant, sample_means(timings, iters))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "run_directory", type=Path, help="Directory with both completed native runs"
    )
    root = parser.parse_args().run_directory.resolve()
    for workload in EXAMPLES:
        if not (root / workload / "fused/host.log").is_file():
            parser.error(
                f"Missing {workload} native log. Start with profile_fusion.sh."
            )
    if (root / "summary.csv").exists():
        parser.error(
            "This comparison already has results. Use profile_fusion.sh for a new run."
        )
    torch.set_num_threads(1)
    manifest = metadata()
    manifest["rerun"] = ["bash", str(HERE / "profile_fusion.sh")]
    rows = []
    try:
        for workload in EXAMPLES:
            rows.extend(collect_native(root, workload, manifest))
        record_manifest(root, manifest)
        build_baselines(root, manifest)
        for workload, sizes in SIZES.items():
            for size in sizes:
                for variant in variants(workload, size):
                    if variant == "fused":
                        continue  # The native host supplied this timing above.
                    rows.append(
                        collect_baseline(root, workload, size, variant, manifest)
                    )
                    record_manifest(root, manifest)
        write_results(root, rows)
    finally:
        record_manifest(root, manifest)
    print(f"Verified results: {root / 'summary.csv'}", flush=True)


if __name__ == "__main__":
    main()
