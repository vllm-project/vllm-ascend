# SPDX-License-Identifier: Apache-2.0
"""TileLang BF16 endpoint projections."""

import tilelang.ascend.language as T


def projection_program(input_size, output_size, m, n, k, *, k_group=0, weight_cache_policy=None):
    rows = T.dynamic("rows")
    padded_rows = T.dynamic("padded_rows")
    cores = 32
    column_tiles = T.ceildiv(output_size, n)

    @T.prim_func
    def main(
        X: T.Tensor((rows, input_size), "bfloat16"),  # type: ignore[valid-type]
        W: T.Tensor((output_size, input_size), "bfloat16"),  # type: ignore[valid-type]
        Y: T.Tensor((padded_rows, output_size), "bfloat16"),  # type: ignore[valid-type]
    ):
        with T.Kernel(cores) as (bx,):
            a = T.alloc_l1((m, k), "bfloat16")
            b = T.alloc_l1((n, k), "bfloat16")
            acc = T.alloc_l0c((m, n), "float32")
            for it in T.Serial(T.ceildiv(T.ceildiv(rows, m) * column_tiles - bx, cores)):
                # Neighboring cores share a weight panel across row tiles.
                tile = it * cores + bx
                column = tile // T.ceildiv(rows, m) * n
                row = tile % T.ceildiv(rows, m) * m
                valid_rows = T.min(m, rows - row)
                valid_columns = T.min(n, output_size - column)
                for kk in T.Pipelined(input_size // k, num_stages=2, annotations={"enable_offset": True}):
                    # Stagger weight loads while covering the complete reduction.
                    panel = (kk + bx // k_group * k_group) % (input_size // k) if k_group else kk
                    start = panel * k
                    T.copy(X[row : row + valid_rows, start : start + k], a[:valid_rows, :])
                    T.copy(
                        W[column : column + valid_columns, start : start + k],
                        b[:valid_columns, :],
                        l2_cache_ctrl=weight_cache_policy,
                    )
                    T.gemm(a, b, acc, transpose_B=True, clear_accum=(kk == 0))
                T.copy(acc[:, :valid_columns], Y[row : row + m, column : column + valid_columns])

    return main
