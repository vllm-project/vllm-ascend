# SPDX-License-Identifier: Apache-2.0
"""Model-owned registration of the BF16 Union launchers before graph capture.

The operator keeps a direct-launch standalone API. Once selected by a model,
registration and runtime execution use the same Ascend launcher instances and
the same raw JIT kernel objects; warmup never executes a cache write.
"""

from dataclasses import dataclass
from typing import Any

import torch
from vllm.model_executor.warmup.jit_warmup import kernel_launcher
from vllm.model_executor.warmup.jit_warmup_triton_helper import TritonWarmupTensor

from vllm_ascend.ops.triton.ascend_jit_warmup import AscendTritonJitKernel


class UnionBF16Launcher(AscendTritonJitKernel["UnionBF16Launcher.CompileKey"]):
    bind_launch_inputs = False

    @dataclass(frozen=True)
    class CompileKey:
        arguments: tuple[tuple[str, Any], ...]

    def __init__(self, kernel):
        self.kernel = kernel
        self.completed_warmup_calls = 0

    def get_warmup_keys(self, *, cases):
        return list(dict.fromkeys(self.CompileKey(tuple(case.items())) for case in cases))

    def warmup_inputs(self, compile_key):
        return {"grid": (1,), "arguments": dict(compile_key.arguments)}

    def compile(self, compile_key):
        super().compile(compile_key)
        self.completed_warmup_calls += 1

    @kernel_launcher
    def __call__(self, grid, arguments):
        return grid, arguments


def register_union_bf16_launchers(owners, kernels, vllm_config, query_heads, key_cache, value_cache):
    """Register the selected component's reachable dtype/scalar classes.

    Row counts and task counts are do_not_specialize parameters. Their pointer
    buffers use representative shapes; actual cache strides/storage range are
    retained. Main metadata may use int32 or int64 positions/slots. Table
    dimensions retain exact-one, divisible-by-16 and generic scalar variants.
    """
    rows, batches = 16, 4
    heads, dim = key_cache.shape[1], 256
    page_stride, head_stride, stripe_stride = key_cache.stride()[:3]
    pages = key_cache.shape[0]
    q_stride = query_heads * dim
    gqa = query_heads // heads
    padded_heads = 1 << (gqa - 1).bit_length()
    heads_per_tile = padded_heads if padded_heads < 8 else 8
    head_tiles = (gqa + heads_per_tile - 1) // heads_per_tile
    tile_m = 16 if heads_per_tile <= 4 else 32
    ptr = TritonWarmupTensor
    shape = (batches, 4096)
    i32 = ptr(torch.int32, shape=shape)
    f32 = ptr(torch.float32, shape=shape)
    i64 = ptr(torch.int64, shape=shape)
    counts = ptr(torch.int32, shape=(batches,))
    cache_k = ptr(
        torch.bfloat16,
        shape=tuple(key_cache.shape),
        strides=key_cache.stride(),
        ptr_range_bytes=key_cache.untyped_storage().nbytes(),
    )
    cache_v = ptr(
        torch.bfloat16,
        shape=tuple(value_cache.shape),
        strides=value_cache.stride(),
        ptr_range_bytes=value_cache.untyped_storage().nbytes(),
    )
    cases = {name: [] for name in kernels}

    def add(name, arguments):
        # Fail on missing/extra parameters while still outside capture.
        if set(arguments) != set(kernels[name].arg_names):
            raise ValueError(f"Incomplete BF16 Union warmup binding for {name}")
        cases[name].append(arguments)

    for slot_dtype in (torch.int32, torch.int64):
        add(
            "store",
            dict(
                key_ptr=ptr(torch.bfloat16, shape=(rows, heads, dim)),
                value_ptr=ptr(torch.bfloat16, shape=(rows, heads, dim)),
                slots_ptr=ptr(slot_dtype, shape=(rows,)),
                key_cache_ptr=cache_k,
                value_cache_ptr=cache_v,
                num_rows=rows,
                num_pages=pages,
                key_row_stride=heads * dim,
                key_head_stride=dim,
                key_dim_stride=1,
                value_row_stride=heads * dim,
                value_head_stride=dim,
                value_dim_stride=1,
                page_stride=page_stride,
                head_stride=head_stride,
                stripe_stride=stripe_stride,
                NUM_HEADS=heads,
                HEAD_DIM=dim,
                TILE=256,
            ),
        )
    maximum_requests = vllm_config.scheduler_config.max_num_seqs
    request_counts = (1,) if maximum_requests == 1 else ((1, 2, 16) if maximum_requests >= 16 else (1, 2))
    table_cases = ((1, 1), (2, 17), (16, 32), (2, 32), (16, 17))
    for position_dtype in (torch.int32, torch.int64):
        for requests in request_counts:
            for columns, table_stride in table_cases:
                add(
                    "encode",
                    dict(
                        groups_ptr=ptr(torch.int32, shape=(rows, 512)),
                        positions_ptr=ptr(position_dtype, shape=(rows,)),
                        owners_ptr=ptr(torch.int32, shape=(rows,)),
                        lengths_ptr=ptr(torch.int32, shape=(requests,)),
                        table_ptr=ptr(
                            torch.int32,
                            shape=(requests, columns),
                            strides=(table_stride, 1),
                        ),
                        encoded_ptr=f32,
                        num_rows=rows,
                        num_requests=requests,
                        num_pages=pages,
                        table_columns=columns,
                        group_row_stride=512,
                        group_column_stride=1,
                        table_row_stride=table_stride,
                        table_column_stride=1,
                        tasks=batches * 16,
                        TILE=256,
                    ),
                )
    add("sort", dict(encoded_ptr=f32, WIDTH=4096))
    add(
        "merge",
        dict(
            encoded_ptr=f32,
            sparse_physical_ptr=i32,
            sparse_masks_ptr=i32,
            columns_ptr=f32,
            counts_ptr=counts,
            WIDTH=4096,
        ),
    )
    add(
        "blocks",
        dict(
            columns_ptr=f32,
            sparse_physical_ptr=i32,
            sparse_masks_ptr=i32,
            physical_ptr=i32,
            masks_ptr=i32,
            counts_ptr=counts,
            WIDTH=4096,
        ),
    )
    add(
        "coalesce",
        dict(
            physical_ptr=i32,
            masks_ptr=i32,
            counts_ptr=counts,
            descriptors_ptr=i64,
            columns_ptr=f32,
            partial_counts_ptr=ptr(torch.int32, shape=(batches, 64)),
            tasks=batches * 64,
            WIDTH=4096,
            TILE=64,
            PARTS=64,
        ),
    )
    add(
        "pieces",
        dict(
            columns_ptr=f32,
            descriptors_ptr=i64,
            partial_counts_ptr=ptr(torch.int32, shape=(batches, 64)),
            pieces_ptr=i64,
            counts_ptr=counts,
            WIDTH=4096,
            PARTS=64,
        ),
    )
    for splits in (1, 2, 4, 8, 16):
        add(
            "attention",
            dict(
                query_ptr=ptr(torch.bfloat16, shape=(rows, query_heads, dim)),
                key_ptr=cache_k,
                value_ptr=cache_v,
                pieces_ptr=i64,
                counts_ptr=counts,
                output_ptr=ptr(
                    torch.bfloat16 if splits == 1 else torch.float32,
                    shape=(rows, query_heads, dim),
                ),
                partial_max_ptr=ptr(
                    torch.bfloat16 if splits == 1 else torch.float32,
                    shape=(rows, query_heads),
                ),
                partial_sum_ptr=ptr(
                    torch.bfloat16 if splits == 1 else torch.float32,
                    shape=(rows, query_heads),
                ),
                num_rows=rows,
                tasks=batches * heads * head_tiles * splits,
                scale=dim**-0.5,
                query_row_stride=q_stride,
                query_head_stride=dim,
                query_dim_stride=1,
                page_stride=page_stride,
                cache_head_stride=head_stride,
                cache_stripe_stride=stripe_stride,
                output_row_stride=q_stride,
                output_head_stride=dim,
                output_dim_stride=1,
                KV_HEADS=heads,
                GQA=gqa,
                HEAD_DIM=dim,
                HEAD_TILES=head_tiles,
                HEADS_PER_TILE=heads_per_tile,
                TILE_M=tile_m,
                TILE_N=32,
                WIDTH=4096,
                SPLITS=splits,
                QUERY_HEADS=query_heads,
            ),
        )
        if splits > 1:
            add(
                "reduce",
                dict(
                    partial_ptr=ptr(torch.float32, shape=(splits, rows, query_heads, dim)),
                    partial_max_ptr=ptr(torch.float32, shape=(splits, rows, query_heads)),
                    partial_sum_ptr=ptr(torch.float32, shape=(splits, rows, query_heads)),
                    output_ptr=ptr(torch.bfloat16, shape=(rows, query_heads, dim)),
                    num_rows=rows,
                    tasks=rows * query_heads,
                    output_row_stride=q_stride,
                    output_head_stride=dim,
                    output_dim_stride=1,
                    QUERY_HEADS=query_heads,
                    HEAD_DIM=dim,
                    SPLITS=splits,
                ),
            )
    add(
        "tiles",
        dict(
            physical_ptr=i32,
            counts_ptr=counts,
            tiles_ptr=i64,
            tile_counts_ptr=counts,
            WIDTH=4096,
        ),
    )
    for arguments in cases["attention"]:
        tiled = dict(arguments)
        tiled.update(physical_ptr=i32, masks_ptr=i32, block_counts_ptr=counts)
        add("tile_attention", tiled)
    for name, kernel in kernels.items():
        if name not in owners:
            owners[name] = UnionBF16Launcher(kernel)
        elif owners[name].kernel is not kernel:
            raise RuntimeError("BF16 Union kernel identity changed after registration")
        owners[name].register_warmup(cases=tuple(cases[name]))
