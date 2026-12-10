#!/usr/bin/env bash
# Copyright Allo authors. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

if [[ ${1:-} == --help || ${1:-} == -h ]]; then
    echo "Usage: bash examples/aie/profile_fusion.sh [NEW_OUTPUT_DIRECTORY]"
    echo "Compare native fused GEMM and attention with fresh and resident unfused baselines."
    exit 0
fi
if (( $# > 1 )); then
    echo "Expected at most one argument, a new output directory." >&2
    exit 2
fi

conda_base=$("${CONDA_EXE:-conda}" info --base) || exit 1
source "$conda_base/etc/profile.d/conda.sh" && conda activate allo || exit 1
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
if (( $# )); then
    mkdir -p -- "$(dirname -- "$1")"
    mkdir -- "$1"
    results=$(cd -- "$1" && pwd)
else
    mkdir -p "$here/build"
    results=$(mktemp -d "$here/build/fusion-XXXXXXXX")
fi
echo "Results directory: $results"

# Each example supplies its own mapping settings.
unset FACTOR COALESCE_MORE FORCE_UNROLL_INDEX ALLO_EXTERNAL_KERNEL_DIR
unset ENABLE_AGGRESSIVE_PORT_UTILIZATION_PATCH
export NPU2=${NPU2:-0}
run_native() (
    cd -- "$results/$1/fused"
    echo "Running $2; full build and profiling log in $PWD/host.log"
    python -u "$here/$2" 2>&1 | tee host.log | awk '
        /^Fusion benchmark:|^Avg NPU execution time:|^PASSED!/ { print; fflush() }
    ' || { tail -30 host.log >&2; exit 1; }
)
mkdir -p "$results/gemm/fused" "$results/attention/fused"
run_native gemm multi_gemm.py
run_native attention attention.py
exec python -u "$here/profile_fusion.py" "$results"
