#!/usr/bin/env bash
# Copyright Allo authors. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

usage() {
    cat <<'EOF'
Usage: ./profile_attention.sh [--sweep] [--warmup N] [--iters N]

Build the C++ host and profile BF16 attention on XRT device 0. Each sample
starts at the first kernel dispatch and ends when the fourth kernel completes.
Inputs are synchronized once before warmup and output is read back once after
all samples. Defaults are 20 warmup passes and 100 measured passes. Each run
saves timings, output, verification and runtime details in a new build/ directory.

The default run uses the local 1024-token projects. --sweep builds or reuses
verified projects for 64, 128, 256, 512 and 1024 tokens and writes summary.csv.
EOF
}

warmup=20
iters=100
sweep=()
while (($#)); do
    case "$1" in
        -h|--help) usage; exit 0 ;;
        --sweep) sweep=(--sweep); shift ;;
        --warmup|--iters)
            if ! [[ ${2:-} =~ ^[0-9]+$ ]] || [[ $1 == --iters && $2 =~ ^0+$ ]]; then
                echo "Invalid or missing count for $1" >&2
                exit 2
            fi
            if [[ $1 == --warmup ]]; then warmup=$2; else iters=$2; fi
            shift 2 ;;
        *) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
    esac
done

# Some site-specific conda activation hooks require ordinary shell options.
conda_base=$("${CONDA_EXE:-conda}" info --base) || exit 1
source "$conda_base/etc/profile.d/conda.sh" && conda activate allo || exit 1
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd -- "$root"
mkdir -p build
run_dir=$(mktemp -d "$root/build/attention-$(date -u +%Y%m%dT%H%M%SZ)-XXXXXX")
echo "Results directory: $run_dir"
pkg_flags=$(pkg-config --cflags --libs xrt)
read -r -a xrt_flags <<< "$pkg_flags"
compiler=${CXX:-g++-13}
compile=("$compiler" -std=c++23 -O2 test.cpp -o "$run_dir/attention" "${xrt_flags[@]}")
{
    printf 'rerun='; printf '%q ' "$root/profile_attention.sh" "${sweep[@]}" --warmup "$warmup" --iters "$iters"; printf '\n'
    printf 'compile='; printf '%q ' "${compile[@]}"; printf '\n'
    printf '%s\n' 'timing_scope=Host elapsed time from first dispatch through final wait across four sequential kernel calls.' \
        'transfer_scope=Inputs synchronized once before warmup. Output read back once after all measured passes.'
    printf 'host=%s\nconda_prefix=%s\nxrt_version=%s\n' "$(uname -a)" "$CONDA_PREFIX" "$(pkg-config --modversion xrt)"
    "$compiler" --version
    python -c 'import numpy, sys, torch; print(f"python={sys.version.split()[0]} numpy={numpy.__version__} torch={torch.__version__}")'
    sys_device=/sys/class/accel/accel0/device
    for attr in vbnv fw_version; do
        if [[ -r $sys_device/$attr ]]; then printf '%s=%s\n' "$attr" "$(<"$sys_device/$attr")"; fi
    done
    if [[ -d $sys_device ]]; then printf 'pci_device=%s\n' "$(readlink -f "$sys_device")"; fi
    sha256sum test.cpp profile_attention.sh profile_attention.py
} > "$run_dir/metadata.txt"

"${compile[@]}"
if (( ${#sweep[@]} )); then
    mkdir -p build/attention-projects
    # Keep generated project files stable through verification and profiling.
    exec 9>build/attention-projects/.lock
    flock 9
fi
python profile_attention.py "$run_dir" "$warmup" "$iters" "${sweep[@]}"
