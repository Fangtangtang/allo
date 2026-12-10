# Copyright Allo authors. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

import argparse
import math
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from ml_dtypes import bfloat16 as np_bfloat16

import allo
import allo.dataflow as df
from allo.backend.aie.external_kernel import ExternalModule
from allo.ir.types import Stream, bfloat16
from allo.memory import Layout

S = Layout.Shard
R = Layout.Replicate
Ty = bfloat16
D = 64
Mt, Nt = 64, 64
LyA = [S(1), S(0)]
LyB = [S(0), S(2)]
LyC = [S(1), S(2)]
Ly = [S(0), S(1)]
SOFTMAX_Ly = [S(0), R]


def scaled_dot_product_attention(q, k, v):
    _, D = k.shape
    scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(D)
    attn = F.softmax(scores, dim=-1)
    output = torch.matmul(attn, v)
    return output


def gen_attn_score_primitives(Pk, Pm, Pn):
    col_num = 4
    row_num = 4
    # chain on k dimension
    mapping_primitives = []
    bases: list[list[str]] = []
    for i in range(Pm):
        bases.append([])
        for j in range(Pn):
            base = f"gemm_0_{i}_{j}"
            for k in range(1, Pk):
                mapping_primitives.append(("chain", [base, f"gemm_{k}_{i}_{j}"]))
                base += f"-gemm_{k}_{i}_{j}"
            bases[i].append(base)

    if Pn // col_num < 1 or Pm // row_num < 1:
        col_num, row_num = row_num, col_num

    if Pn // col_num > 1 or Pm // row_num > 1:
        for i in range(row_num):
            for j in range(col_num):
                bundle_list = []
                for p in range(Pm // row_num):
                    for q in range(Pn // col_num):
                        bundle_list.append(bases[i + row_num * p][j + col_num * q])
                mapping_primitives.append(("bundle", bundle_list))

    return mapping_primitives


def gen_scaling_primitives(SCALING_P0, SCALING_P1):
    COL, ROW = 4, 4
    primitives = []
    if SCALING_P0 >= COL and SCALING_P1 >= ROW:
        for row in range(ROW):
            for col in range(COL):
                nodes = []
                for i in range(SCALING_P0 // ROW):
                    for j in range(SCALING_P1 // COL):
                        nodes.append(f"core_{row + i * ROW}_{col + j * COL}")
                if len(nodes) > 1:
                    primitives.append(("bundle", nodes))
    return primitives


def gen_softmax_primitives(SOFTMAX_P0):
    SOFTMAX_ROW = 16
    primitives = []
    if SOFTMAX_P0 >= SOFTMAX_ROW:
        for row in range(SOFTMAX_ROW):
            if SOFTMAX_P0 // SOFTMAX_ROW > 1:
                primitives.append(
                    (
                        "bundle",
                        [
                            f"core_{SOFTMAX_ROW*i_+row}"
                            for i_ in range(SOFTMAX_P0 // SOFTMAX_ROW)
                        ],
                    )
                )
    return primitives


def gen_gemm_primitive(Pk, Pm, Pn):
    ROW = 16
    # chain on k dimension
    mapping_primitives = []
    bases: list[list[str]] = []
    for i in range(Pm):
        bases.append([])
        for j in range(Pn):
            base = f"gemm_0_{i}_{j}"
            for k in range(1, Pk):
                mapping_primitives.append(("chain", [base, f"gemm_{k}_{i}_{j}"]))
                base += f"-gemm_{k}_{i}_{j}"
            bases[i].append(base)

    if Pm // ROW > 1:
        for i in range(ROW):
            bundle_list = []
            for p in range(Pm // ROW):
                bundle_list.append(bases[i + ROW * p][0])
            mapping_primitives.append(("bundle", bundle_list))

    return mapping_primitives


def prepare(N, project_dir):
    """Build and run each attention stage once to produce its BF16 fixtures."""
    kernel_source = (
        Path(__file__).resolve().parents[4] / "allo/library/aie/kernels/softmax_bf16.cc"
    )
    softmax = ExternalModule(
        top="softmax_bf16" if N == 1024 else f"softmax_bf16_{N}",
        impl_path=str(kernel_source),
        input_idx=[0],
        output_idx=[1],
    )

    Pk, Pm, Pn = D // 64, N // 64, N // 64

    @df.region()
    def attn_score_kernel(A: Ty[N, D], B: Ty[D, N], C: Ty[N, N]):
        pipe: Stream[Ty[Mt, Nt], 2][Pk - 1, Pm, Pn]

        @df.kernel(mapping=[Pk, Pm, Pn], args=[A, B, C])
        def gemm(
            local_A: Ty[N, D] @ LyA, local_B: Ty[D, N] @ LyB, local_C: Ty[N, N] @ LyC
        ):
            pk, pm, pn = df.get_pid()
            C_in: Ty[Mt, Nt]
            with allo.meta_if(pk > 0):
                C_in[:, :] = pipe[pk - 1, pm, pn].get()
            with allo.meta_else():
                C_in[:, :] = 0
            C_out: Ty[Mt, Nt] = allo.add(allo.matmul(local_A, local_B), C_in)
            with allo.meta_if(pk < Pk - 1):
                pipe[pk, pm, pn].put(C_out)
            with allo.meta_elif(pk == Pk - 1):
                local_C[:, :] = C_out

    attn_score_mod = df.build(
        attn_score_kernel,
        target="aie",
        project=project_dir / "attn_score.prj",
        mapping_primitives=gen_attn_score_primitives(Pk, Pm, Pn),
        profile=False,
    )

    SCALING_P0 = N // 64
    SCALING_P1 = N // 64

    @df.region()
    def scaling_kernel(C_in: Ty[N, N], C_out: Ty[N, N]):

        @df.kernel(mapping=[SCALING_P0, SCALING_P1], args=[C_in, C_out])
        def core(local_C_in: Ty[N, N] @ Ly, local_C_out: Ty[N, N] @ Ly):
            local_C_out[:, :] = allo.mul(local_C_in, 0.125)

    scaling_mod = df.build(
        scaling_kernel,
        target="aie",
        project=project_dir / "scaling.prj",
        mapping_primitives=gen_scaling_primitives(SCALING_P0, SCALING_P1),
        profile=False,
    )

    SOFTMAX_P0 = N // 4

    @df.region()
    def softmax_kernel(input_x: Ty[N, N], output_x: Ty[N, N]):
        @df.kernel(mapping=[SOFTMAX_P0], args=[input_x, output_x])
        def core(
            local_input_x: Ty[N, N] @ SOFTMAX_Ly,
            local_output_x: Ty[N, N] @ SOFTMAX_Ly,
        ):
            softmax(local_input_x, local_output_x)

    softmax_mod = df.build(
        softmax_kernel,
        target="aie",
        project=project_dir / "softmax.prj",
        mapping_primitives=gen_softmax_primitives(SOFTMAX_P0),
        profile=False,
    )

    Pk, Pm, Pn = N // 64, N // 64, D // 64

    @df.region()
    def top(A: Ty[N, N], B: Ty[N, D], C: Ty[N, D]):
        pipe: Stream[Ty[Mt, Nt], 2][Pk - 1, Pm, Pn]

        @df.kernel(mapping=[Pk, Pm, Pn], args=[A, B, C])
        def gemm(
            local_A: Ty[N, N] @ LyA, local_B: Ty[N, D] @ LyB, local_C: Ty[N, D] @ LyC
        ):
            pk, pm, pn = df.get_pid()
            C_in: Ty[Mt, Nt]
            with allo.meta_if(pk > 0):
                C_in[:, :] = pipe[pk - 1, pm, pn].get()
            with allo.meta_else():
                C_in[:, :] = 0
            C_out: Ty[Mt, Nt] = allo.add(allo.matmul(local_A, local_B), C_in)
            with allo.meta_if(pk < Pk - 1):
                pipe[pk, pm, pn].put(C_out)
            with allo.meta_elif(pk == Pk - 1):
                local_C[:, :] = C_out

    gemm2_mod = df.build(
        top,
        project=project_dir / "gemm.prj",
        target="aie",
        mapping_primitives=gen_gemm_primitive(Pk, Pm, Pn),
        profile=False,
    )

    rng = np.random.RandomState(42)
    Q = rng.randn(N, D)
    K = rng.randn(N, D)
    V = rng.randn(N, D)

    # allo output
    Q_ = Q.astype(np_bfloat16)
    K_ = K.astype(np_bfloat16)
    V_ = V.astype(np_bfloat16)

    attention_score = np.empty((N, N), dtype=np_bfloat16)
    attn_score_mod(Q_, np.ascontiguousarray(K_.T), attention_score)
    scaling_mod(attention_score, attention_score)
    attn_weight = np.zeros((N, N)).astype(np_bfloat16)
    softmax_mod(attention_score, attn_weight)
    x = np.zeros((N, D)).astype(np_bfloat16)
    gemm2_mod(attn_weight, V_, x)

    # sample output
    q = torch.from_numpy(Q).to(dtype=torch.bfloat16)
    k = torch.from_numpy(K).to(dtype=torch.bfloat16)
    v = torch.from_numpy(V).to(dtype=torch.bfloat16)
    output = scaled_dot_product_attention(q, k, v)

    # compare
    np.testing.assert_allclose(
        x.astype(np.float32), output.to(torch.float32).numpy(), atol=1e-1
    )
    print("Allo bfloat16 attn matches PyTorch bfloat16 reference within tolerance ✔️")


def main():
    parser = argparse.ArgumentParser(
        description="Build and verify the four BF16 attention projects."
    )
    parser.add_argument(
        "--size", type=int, choices=(64, 128, 256, 512, 1024), default=1024
    )
    parser.add_argument(
        "--project-dir",
        type=Path,
        help="Parent for the four projects (default: current directory at N=1024, "
        "build/attention-projects/<N> beside this file for smaller sizes)",
    )
    args = parser.parse_args()
    project_dir = args.project_dir
    if project_dir is None:
        if args.size == 1024:
            project_dir = Path.cwd()
        else:
            project_dir = (
                Path(__file__).resolve().parent
                / "build/attention-projects"
                / str(args.size)
            )
    os.environ["ENABLE_AGGRESSIVE_PORT_UTILIZATION_PATCH"] = "1"
    prepare(args.size, project_dir)


if __name__ == "__main__":
    main()
