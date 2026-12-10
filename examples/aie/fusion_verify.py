# Copyright Allo authors. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Verify profiled outputs against references computed from the native inputs."""

import math
from pathlib import Path

import numpy as np
from ml_dtypes import bfloat16


def _read(path, shape):
    if path.stat().st_size != 2 * math.prod(shape):
        raise ValueError(f"Unexpected BF16 tensor size for {shape}: {path}")
    tensor = np.fromfile(path, dtype=bfloat16).reshape(shape)
    if not np.isfinite(tensor).all():
        raise ValueError(f"Nonfinite tensor in {path}")
    return tensor


def _same_bits(a, b, description):
    if not np.array_equal(a.view(np.uint16), b.view(np.uint16)):
        raise ValueError(f"BF16 tensors differ: {description}")


def _verify(workload, size, project, directory, native):
    if size <= 0:
        raise ValueError(f"Invalid sequence length: {size}")
    project, directory = Path(project), Path(directory)
    if workload == "gemm":
        a = _read(project / "input0.data", (size, 768))
        b = _read(project / "input1.data", (768, 3072))
        if native:
            _same_bits(a, _read(project / "input3.data", a.shape), "left operands")
            _same_bits(b, _read(project / "input4.data", b.shape), "right operands")
        reference = a.astype(np.float32) @ b.astype(np.float32)
        names = (
            ("output2.data", "output5.data")
            if native
            else ("output0.bf16", "output1.bf16")
        )
        rtol, atol = 0.05, 0.0
    elif workload == "attention":
        import torch

        q, kt, v = (
            torch.from_numpy(
                _read(project / f"input{i}.data", shape).view(np.int16)
            ).view(torch.bfloat16)
            for i, shape in enumerate(((size, 64), (64, size), (size, 64)))
        )
        with torch.inference_mode():
            weights = torch.softmax((q @ kt) / math.sqrt(64), dim=-1)
            reference = (weights @ v).float().numpy()
        names = ("output3.data",) if native else ("output0.bf16",)
        rtol, atol = 0.0, 0.05 if native else 0.1
    else:
        raise ValueError(f"Unknown workload: {workload}")

    if not np.isfinite(reference).all():
        raise ValueError(f"Nonfinite {workload} reference for {project}")
    outputs = [_read(directory / name, reference.shape) for name in names]
    if workload == "gemm":
        _same_bits(*outputs, "outputs for identical GEMM inputs")
    report = {"rtol": rtol, "atol": atol, "max_absolute_errors": {}}
    for name, tensor in zip(names, outputs):
        actual = tensor.astype(np.float32)
        np.testing.assert_allclose(
            actual,
            reference,
            rtol=rtol,
            atol=atol,
            equal_nan=False,
            err_msg=str(directory / name),
        )
        error = np.abs(actual - reference)
        report["max_absolute_errors"][name] = float(error.max())
        if workload == "gemm":
            relative = np.divide(
                error, np.abs(reference), out=np.zeros_like(error), where=reference != 0
            )
            report.setdefault("max_relative_errors", {})[name] = float(relative.max())
    return report


def verify_native(workload, size, project):
    """Check the outputs saved by the original example's generated host."""
    return _verify(workload, size, project, project, native=True)


def verify_baseline(workload, size, project, directory):
    """Check the sequential host's outputs against the same native inputs."""
    return _verify(workload, size, project, directory, native=False)
