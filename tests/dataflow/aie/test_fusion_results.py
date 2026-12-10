# Copyright Allo authors. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

import csv
from pathlib import Path

import pytest

from examples.aie.fusion_results import SIZES, native_means, sample_means, write_results


def test_native_means(tmp_path):
    log = tmp_path / "native.log"
    log.write_text(
        "Fusion benchmark: gemm 128\n[100%] Built target top\n"
        "Avg NPU execution time: 1.2e3us\nMin NPU execution time: 1110us\n"
        "Fusion benchmark: gemm 256\nAvg NPU execution time: 2300.5us\n"
    )
    assert native_means(log, "gemm", (128, 256)) == {128: 1200, 256: 2300.5}


@pytest.mark.parametrize(
    "content",
    [
        "Avg NPU execution time: 10us\n",
        "Fusion benchmark: gemm 128\nAvg NPU execution time: infus\n",
        "Fusion benchmark: gemm 128\nAvg NPU execution time: 0us\n",
        "Fusion benchmark: gemm 128\nAvg NPU execution time: 2us\nAvg NPU execution time: 2us\n",
        "Fusion benchmark: attention 128\nAvg NPU execution time: 1us\n",
        "Fusion benchmark: gemm 256\nAvg NPU execution time: 1us\n",
        "Fusion benchmark: gemm 128\n",
    ],
)
def test_native_means_rejects_invalid_log(tmp_path, content):
    log = tmp_path / "native.log"
    log.write_text(content)
    with pytest.raises(ValueError):
        native_means(log, "gemm", (128,))


HEADER = "iteration,total_ns,context_ns,prepare_ns,transfer_ns,execution_ns,other_ns\n"


def test_sample_means(tmp_path):
    path = tmp_path / "timings.csv"
    path.write_text(HEADER + "1,1500,100,200,300,900,0\n2,2500,300,400,500,1000,300\n")
    assert sample_means(path, 2) == {
        "mean_us": 2.0,
        "context_us": 0.2,
        "prepare_us": 0.3,
        "transfer_us": 0.4,
        "execution_us": 0.95,
        "other_us": 0.15,
    }


@pytest.mark.parametrize(
    "contents,iters",
    [
        (HEADER, 1),
        (HEADER + "2,10,0,0,0,10,0\n", 1),
        (HEADER + "1,10,0,0,0,9,0\n", 1),
        (HEADER + "1,10,0,0,-1,11,0\n", 1),
        (HEADER + "1,0,0,0,0,0,0\n", 1),
        (HEADER + "1,nan,0,0,0,0,0\n", 1),
        ("iteration,pair_us\n1,1.5\n", 1),
    ],
)
def test_sample_means_rejects_invalid_csv(tmp_path, contents, iters):
    path = tmp_path / "timings.csv"
    path.write_text(contents)
    with pytest.raises(ValueError):
        sample_means(path, iters)


@pytest.fixture
def measurements(monkeypatch):
    # The launcher invokes profile_fusion.py directly, adding its sibling modules to sys.path.
    monkeypatch.syspath_prepend(Path(__file__).resolve().parents[3] / "examples/aie")
    from examples.aie.profile_fusion import result_row

    rows = []
    for workload, sizes in SIZES.items():
        for size in sizes:
            variants = {"fused": 4}
            if workload == "gemm" or size < 2048:
                variants["fresh"] = 10
                variants["resident"] = 6
            for variant, mean in variants.items():
                rows.append(result_row(workload, size, variant, {"mean_us": mean}))
    return rows


def test_write_results(tmp_path, measurements):
    write_results(tmp_path, measurements)
    with (tmp_path / "summary.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == len(measurements) == 31
    assert all(row["context_us"] == "" for row in rows if row["variant"] == "fused")
    matched = next(
        row for row in rows if row["size"] == "128" and row["variant"] == "fused"
    )
    assert float(matched["speedup_vs_fresh"]) == 2.5
    resident = [
        row
        for row in rows
        if row["workload"] == "gemm" and row["variant"] == "resident"
    ]
    assert tuple(int(row["size"]) for row in resident) == SIZES["gemm"]
    assert all(
        float(row["speedup_vs_fresh"]) == pytest.approx(10 / 6) for row in resident
    )
    for row in rows:
        if row["workload"] == "gemm":
            expected = 0 if row["variant"] == "fused" else 2 * int(row["size"]) * 3072
            assert int(row["output_readback_bytes"]) == expected
            assert int(row["handoff_bytes"]) == 0
    assert rows[-1]["variant"] == "fused" and rows[-1]["speedup_vs_fresh"] == ""
    for workload in SIZES:
        assert (
            (tmp_path / f"{workload}.png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
        )


def test_write_results_rejects_incomplete_or_duplicate_sweep(tmp_path, measurements):
    with pytest.raises(ValueError, match="Missing"):
        write_results(tmp_path, measurements[:-1])
    with pytest.raises(ValueError, match="Duplicate"):
        write_results(tmp_path, measurements + measurements[:1])


def test_write_results_requires_resident_gemm(tmp_path, measurements):
    rows = [
        row
        for row in measurements
        if (row["workload"], row["size"], row["variant"]) != ("gemm", 2048, "resident")
    ]
    with pytest.raises(ValueError, match=r"Missing results.*'gemm', 2048, 'resident'"):
        write_results(tmp_path, rows)
