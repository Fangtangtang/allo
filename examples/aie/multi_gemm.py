# Copyright Allo authors. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

import os
import allo
from allo.ir.types import int8, int16, bfloat16, Stream
import allo.dataflow as df
import numpy as np
from allo.memory import Layout
from ml_dtypes import bfloat16 as np_bfloat16

S = Layout.Shard
R = Layout.Replicate


def gen_pingpong_gemm_mapping_primitive(prefix, Pm, Pn, Pk, col_num=4, row_num=4):
    # chain on k dimension
    mapping_primitives = []
    bases: list[list[str]] = []
    for i in range(Pm):
        bases.append([])
        for j in range(Pn):
            base = f"{prefix}_0_{i}_{j}"
            for k in range(1, Pk):
                mapping_primitives.append(("chain", [base, f"{prefix}_{k}_{i}_{j}"]))
                base += f"-{prefix}_{k}_{i}_{j}"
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


def build_batched_gemm(M, N, K, Pm, Pn, Pk, TyI, TyO, prj, *, profile=False):
    assert TyI == TyO
    Mt, Nt = M // Pm, N // Pn

    LyA = [S(1), S(0)]
    LyB = [S(0), S(2)]
    LyC = [S(1), S(2)]

    @df.region()
    def top(
        A: TyI[M, K],
        B: TyI[K, N],
        C: TyO[M, N],
        D: TyI[M, K],
        E: TyI[K, N],
        F: TyO[M, N],
    ):
        pipe_a: Stream[TyO[Mt, Nt], 2][Pk - 1, Pm, Pn]

        @df.kernel(mapping=[Pk, Pm, Pn], args=[A, B, C])
        def gemma(
            local_A: TyI[M, K] @ LyA, local_B: TyI[K, N] @ LyB, local_C: TyO[M, N] @ LyC
        ):
            pk, pm, pn = df.get_pid()
            C_in: TyO[Mt, Nt]
            with allo.meta_if(pk > 0):
                C_in[:, :] = pipe_a[pk - 1, pm, pn].get()
            with allo.meta_else():
                C_in[:, :] = 0
            C_out: TyO[Mt, Nt] = allo.add(allo.matmul(local_A, local_B), C_in)
            with allo.meta_if(pk < Pk - 1):
                pipe_a[pk, pm, pn].put(C_out)
            with allo.meta_elif(pk == Pk - 1):
                local_C[:, :] = C_out

        pipe_b: Stream[TyO[Mt, Nt], 2][Pk - 1, Pm, Pn]

        @df.kernel(mapping=[Pk, Pm, Pn], args=[D, E, F])
        def gemmb(
            local_D: TyI[M, K] @ LyA, local_E: TyI[K, N] @ LyB, local_F: TyO[M, N] @ LyC
        ):
            pk, pm, pn = df.get_pid()
            F_in: TyO[Mt, Nt]
            with allo.meta_if(pk > 0):
                F_in[:, :] = pipe_b[pk - 1, pm, pn].get()
            with allo.meta_else():
                F_in[:, :] = 0
            F_out: TyO[Mt, Nt] = allo.add(allo.matmul(local_D, local_E), F_in)
            with allo.meta_if(pk < Pk - 1):
                pipe_b[pk, pm, pn].put(F_out)
            with allo.meta_elif(pk == Pk - 1):
                local_F[:, :] = F_out

    mapping_primitives = gen_pingpong_gemm_mapping_primitive(
        "gemma", Pm, Pn, Pk, col_num=2, row_num=4
    )
    mapping_primitives.extend(
        gen_pingpong_gemm_mapping_primitive("gemmb", Pm, Pn, Pk, col_num=2, row_num=4)
    )
    return df.build(
        top,
        project=prj,
        target="aie",
        mapping_primitives=mapping_primitives,
        profile=profile,
        warmup=200,
        num_iters=1000,
        # device_type="npu1_2col",
    )


def _test_batched_gemm(M, N, K, Pm, Pn, Pk, TyI, TyO, prj="top.prj"):
    mod = build_batched_gemm(M, N, K, Pm, Pn, Pk, TyI, TyO, prj, profile=True)
    rng = np.random.default_rng(M)
    if TyI is bfloat16:
        A = rng.random((M, K)).astype(np_bfloat16)
        B = rng.random((K, N)).astype(np_bfloat16)
        C = np.zeros((M, N)).astype(np_bfloat16)
        D = np.zeros((M, N)).astype(np_bfloat16)
    elif TyI is int8:
        A = rng.integers(-8, 8, (M, K)).astype(np.int8)
        B = rng.integers(-8, 8, (K, N)).astype(np.int8)
        C = np.zeros((M, N)).astype(np.int8)
        D = np.zeros((M, N)).astype(np.int8)
    elif TyI is int16:
        A = rng.integers(-8, 8, (M, K)).astype(np.int16)
        B = rng.integers(-8, 8, (K, N)).astype(np.int16)
        C = np.zeros((M, N)).astype(np.int16)
        D = np.zeros((M, N)).astype(np.int16)
    else:
        raise ValueError(f"unsupported data type {TyI}")
    mod(A, B, C, A, B, D)


if __name__ == "__main__":
    os.environ["FACTOR"] = "2"
    os.environ["ENABLE_AGGRESSIVE_PORT_UTILIZATION_PATCH"] = "1"

    seq_len_list = [128, 256, 512, 1024, 2048]
    for seq_len in seq_len_list:
        print(f"Fusion benchmark: gemm {seq_len}", flush=True)
        _test_batched_gemm(
            seq_len,
            3072,
            768,
            seq_len // 64,
            3072 // 64,
            768 // 64,
            bfloat16,
            bfloat16,
            f"ffn_{seq_len}.prj",
        )

    del os.environ["ENABLE_AGGRESSIVE_PORT_UTILIZATION_PATCH"]
    del os.environ["FACTOR"]
