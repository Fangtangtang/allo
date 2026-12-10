..  Copyright Allo authors. All Rights Reserved.
    SPDX-License-Identifier: Apache-2.0

..  Licensed to the Apache Software Foundation (ASF) under one
    or more contributor license agreements.  See the NOTICE file
    distributed with this work for additional information
    regarding copyright ownership.  The ASF licenses this file
    to you under the Apache License, Version 2.0 (the
    "License"); you may not use this file except in compliance
    with the License.  You may obtain a copy of the License at

..    http://www.apache.org/licenses/LICENSE-2.0

..  Unless required by applicable law or agreed to in writing,
    software distributed under the License is distributed on an
    "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
    KIND, either express or implied.  See the License for the
    specific language governing permissions and limitations
    under the License.

Timing-based Profiling
----------------------

A new timing-based profiling feature has been added to help measure the
performance of the module during execution.

To enable profiling, use the ``profile`` flag in the ``build`` method in
``allo/dataflow.py``:

.. code-block:: python

   def build(
       func,
       target="vitis_hls",
       mode="csim",
       project="top.prj",
       configs=None,
       wrap_io=True,
       opt_default=True,
       enable_tensor=False,
       mapping_primitives: list[tuple[str, list]] = [],
       profile=False,
       warmup=20,
       num_iters=100,
       trace: list[tuple[str, tuple[int, ...]]] = None,
       trace_size: int = 4096,
       device_type: str = None,
   )

**Related Parameters:**

- ``profile`` (``bool``): Set to ``True`` to enable profiling. When enabled, the
  module performs extra warm-up and test iterations.
- ``warmup`` (``int``): Number of initial iterations to warm up the system.
  These iterations are **excluded** from the timing measurements. Default is
  ``20``.
- ``num_iters`` (``int``): Number of timed iterations used to compute execution
  time. Default is ``100``.

Example
~~~~~~~

.. code-block:: python

    import allo
    from allo.ir.types import int16, int32, float32
    import allo.dataflow as df
    import numpy as np
    from allo.memory import Layout

    S = Layout.Shard
    R = Layout.Replicate

    TyI, TyO = int16, int32
    M, N, K = 64, 64, 32
    P0, P1 = 4, 4
    LyA = [S(1), R]
    LyB = [R, S(0)]
    LyC = [S(1), S(0)]

    @df.region()
    def top(A: TyI[M, K], B: TyI[K, N], C: TyO[M, N]):
        @df.kernel(mapping=[P0, P1], args=[A, B, C])
        def gemm(
            local_A: TyI[M, K] @ LyA, local_B: TyI[K, N] @ LyB, local_C: TyO[M, N] @ LyC
        ):
            local_C[:, :] = allo.matmul(local_A, local_B)

    if is_available():
        mod = df.build(
            top,
            target="aie",
            profile=True,
            warmup=200,
            num_iters=1000,
        )
        A = np.random.randint(0, 64, (M, K)).astype(np.int16)
        B = np.random.randint(0, 64, (K, N)).astype(np.int16)
        C = np.zeros((M, N)).astype(np.int32)
        mod(A, B, C)
        np_C = A.astype(np.int32) @ B.astype(np.int32)
        np.testing.assert_allclose(C, np_C, atol=1e-5)
        print("PASSED!")
    else:
        print("MLIR_AIE_INSTALL_DIR unset. Skipping AIE backend test.")


BF16 fusion experiments
~~~~~~~~~~~~~~~~~~~~~~~

Run the full sweep from the repository root on an XRT-equipped AIE machine.
The launcher activates the ``allo`` conda environment, runs the two native
fused examples in separate directories, then builds and profiles the unfused
implementations using the operands from those examples.

.. code-block:: bash

    bash examples/aie/profile_fusion.sh

To choose the run directory, supply a new path as the sole argument. The default
is a unique directory under ``examples/aie/build/``.

.. code-block:: bash

    bash examples/aie/profile_fusion.sh examples/aie/build/my-fusion-run

Workloads and timing
^^^^^^^^^^^^^^^^^^^^

Each measured sample starts at the first kernel dispatch and ends when the
last kernel completes. The first kernel's context, instructions and operands
are ready before the timer starts. Compilation, xclbin registration, final
result readback and file I/O are outside this interval.

* **GEMM** computes two independent BF16 products with identical operands,
  ``A[M, 768] @ B[768, 3072]``, at M = 128, 256, 512, 1024 and 2048. Each
  size uses 200 warmup passes and 1,000 measured passes. The fused example
  produces both outputs in one warmed dispatch. The fresh baseline runs the
  first GEMM, synchronizes its output and copies it to host RAM. It then
  creates a fresh context for GEMM 2, binds the kernel, allocates its buffers
  and uploads the instructions and operands before launching it. The resident
  baseline reuses one context and kernel for both launches. Before warmup it
  allocates separate buffers for each GEMM and uploads both sets of operands.
  Both unfused baselines time the same first output readback of
  ``2 × M × 3072`` bytes per pair. GEMM 2 uses A and B again. Both products
  are written to disk after timing.
* **Attention** uses one head of width 64. Each size uses 20 warmup passes and
  100 measured passes. Fused FlashAttention uses 32-token query and key/value
  chunks and takes one warmed dispatch. All variants run at sequence lengths
  N = 64, 128, 256, 512 and 1024. The sweep also measures fused attention at
  N = 2048. The fresh baseline runs score GEMM, scaling, softmax and output
  GEMM. At each of the three boundaries the host downloads one BF16
  ``N × N`` matrix to RAM, creates the next context and uploads the matrix to
  the consumer. This moves ``6 × N²`` bytes in each direction, or
  ``12 × N²`` bytes per pass. The final GEMM also receives V as an original
  operand. The resident control preloads all four contexts and V, runs the
  same stages in order and keeps their intermediate buffers on the device.

These byte counts describe the logical BF16 payload. The fresh baselines
include the first launch on each newly created downstream context. The phase
CSVs separate downstream context creation and kernel binding, preparation of
instructions and buffers (including original input uploads), handoff transfers,
execution, and residual host time. For resident GEMM the setup and preparation
phases are zero inside the measured pair. Comparing its execution time with
the fresh baseline also captures the effect of warming the second dispatch.
For fresh attention the transfer phase covers the three intermediate round
trips.

Running the native examples directly
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The native scripts create projects in their working directory and print a
per-size mean. To reproduce the fused measurement by itself, start in the
repository root and use clean working directories. Each script sets its own
compiler flags. The following commands match the launcher's environment.

.. code-block:: bash

    conda activate allo
    repo=$PWD
    run_dir=$(mktemp -d)
    mkdir "$run_dir/gemm" "$run_dir/attention"
    unset FACTOR COALESCE_MORE FORCE_UNROLL_INDEX ALLO_EXTERNAL_KERNEL_DIR
    unset ENABLE_AGGRESSIVE_PORT_UTILIZATION_PATCH
    export NPU2=${NPU2:-0}
    (cd "$run_dir/gemm" && python -u "$repo/examples/aie/multi_gemm.py")
    (cd "$run_dir/attention" && python -u "$repo/examples/aie/attention.py")

Both examples enable ``ENABLE_AGGRESSIVE_PORT_UTILIZATION_PATCH=1``. GEMM sets
``FACTOR=2``. Attention sets ``COALESCE_MORE=1`` and ``FORCE_UNROLL_INDEX=0``
and points ``ALLO_EXTERNAL_KERNEL_DIR`` at ``allo/library/aie/kernels/``.
The native hosts report the arithmetic mean launch-to-completion time in
microseconds for a resident context with preloaded operands.

Results and recovery
^^^^^^^^^^^^^^^^^^^^

The run directory contains ``summary.csv``, ``gemm.png``, ``attention.png`` and
``manifest.json``. Calculate a speedup at a shared size by dividing the
unfused arithmetic mean by the fused arithmetic mean. A ratio above one
means the fused implementation completed sooner. The fused-only attention
point at 2048 has no measured speedup.

The native fused measurements and build output are in
``<workload>/fused/host.log``. Baseline samples are in
``<workload>/<variant>/<size>/timings.csv``, with one row per measured pass
and integer durations in nanoseconds. After both native runs succeed, the
remaining steps can be run again from the repository root using their saved
logs and projects.

.. code-block:: bash

    conda activate allo
    python examples/aie/profile_fusion.py examples/aie/build/my-fusion-run
