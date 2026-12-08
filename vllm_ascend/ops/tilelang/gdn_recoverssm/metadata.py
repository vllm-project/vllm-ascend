# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# mypy: disable-error-code="valid-type"
"""Integer metadata staging and align bookkeeping for synchronous recovery."""

from functools import lru_cache

import torch

METADATA_THREADS = 256
METADATA_BLOCK_CAP = 64


def _flat(tensor: torch.Tensor) -> torch.Tensor:
    """Keep storage offsets and positive-stride layouts without copying data."""
    if any(stride < 0 for stride in tensor.stride()):
        raise ValueError("Recovery metadata does not support negative strides")
    span = 0 if tensor.numel() == 0 else 1 + sum((n - 1) * s for n, s in zip(tensor.shape, tensor.stride()))
    return tensor.as_strided((span,), (1,))


def _key(tensors: tuple[torch.Tensor, ...]):
    # Extents and values are runtime inputs. In particular, changing the live
    # batch within a prepared bucket must not trigger a compilation miss.
    return tuple(str(t.dtype).removeprefix("torch.") for t in tensors), tuple(t.stride() for t in tensors)


def stage_kernel(dtypes, strides, bucket, capacity, width, mapped, align, copy_accepted):
    import tilelang.ascend.language as T

    na, ni, no, nm, nt, nc = T.dynamic("na ni no nm nt nc")
    count = max(capacity * width if align else capacity, bucket + 1)
    blocks = min((count + METADATA_THREADS - 1) // METADATA_THREADS, METADATA_BLOCK_CAP)

    @T.prim_func
    def stage(
        accepted: T.Tensor((na,), dtypes[0]),
        indices: T.Tensor((ni,), dtypes[1]),
        offsets: T.Tensor((no,), dtypes[2]),
        mapping: T.Tensor((nm,), dtypes[3]),
        table: T.Tensor((nt,), dtypes[4]),
        computed: T.Tensor((nc,), dtypes[5]),
        out_accepted: T.Tensor((capacity,), dtypes[6]),
        out_indices: T.Tensor((bucket,), dtypes[7]),
        out_offsets: T.Tensor((bucket + 1,), dtypes[8]),
        out_mapping: T.Tensor((bucket,), dtypes[9]),
        out_table: T.Tensor((capacity * width if align else capacity,), dtypes[10]),
        out_computed: T.Tensor((capacity,), dtypes[11]),
        batch: T.int32,
        sampled_rows: T.int32,
    ):
        with T.Kernel(blocks) as block:  # noqa: SIM117 - nested TileLang launch and thread domains
            with T.SimtVF(threads=METADATA_THREADS):
                for wave in T.serial((count + blocks * METADATA_THREADS - 1) // (blocks * METADATA_THREADS)):
                    i = (wave * blocks + block) * METADATA_THREADS + T.get_thread_binding(0)
                    if copy_accepted and i < capacity:
                        value = T.alloc_var(dtypes[6], init=0)
                        if i < sampled_rows:
                            value = T.cast(accepted[i * strides[0][0]], dtypes[6])
                        out_accepted[i] = value
                    if i < bucket:
                        page = T.alloc_var(dtypes[7], init=0)
                        row = T.alloc_var(dtypes[9], init=0)
                        if i < batch:
                            page = T.cast(indices[i * strides[1][0]], dtypes[7])
                            if mapped:
                                row = T.cast(mapping[i * strides[3][0]], dtypes[9])
                            else:
                                row = T.cast(i, dtypes[9])
                        out_indices[i] = page
                        out_mapping[i] = row
                    if i < bucket + 1:
                        out_offsets[i] = T.cast(offsets[T.min(i, batch) * strides[2][0]], dtypes[8])
                    if align:
                        if i < capacity:
                            tokens = T.alloc_var(dtypes[11], init=0)
                            if i < sampled_rows:
                                tokens = T.cast(computed[i * strides[5][0]], dtypes[11])
                            out_computed[i] = tokens
                        if i < capacity * width:
                            row = i // width
                            column = i % width
                            page = T.alloc_var(dtypes[10], init=0)
                            if row < sampled_rows:
                                page = T.cast(table[row * strides[4][0] + column * strides[4][1]], dtypes[10])
                            out_table[i] = page

    return stage


@lru_cache(maxsize=128)
def _compiled_stage(*key):
    import tilelang

    return tilelang.compile(stage_kernel(*key), target="ascend", execution_backend="tvm_ffi")


def stage_commit_metadata(
    accepted: torch.Tensor,
    indices: torch.Tensor,
    offsets: torch.Tensor,
    mapping: torch.Tensor | None,
    table: torch.Tensor | None,
    computed: torch.Tensor | None,
    out_accepted: torch.Tensor,
    out_indices: torch.Tensor,
    out_offsets: torch.Tensor,
    out_mapping: torch.Tensor,
    out_table: torch.Tensor | None,
    out_computed: torch.Tensor | None,
    *,
    copy_accepted: bool = True,
) -> None:
    """Copy one group's metadata into contiguous graph-stable output buffers."""
    batch, bucket, capacity = indices.numel(), out_indices.numel(), out_accepted.numel()
    if indices.ndim != 1 or offsets.shape != (batch + 1,) or batch > bucket:
        raise ValueError("Staging request metadata does not fit the output bucket")
    if accepted.ndim != 1 or not accepted.numel() or accepted.numel() > capacity:
        raise ValueError("Staging sampler counts must be nonempty and fit capacity")
    if out_offsets.shape != (bucket + 1,) or out_mapping.shape != (bucket,):
        raise ValueError("Staging output offsets and mapping must match the bucket")
    if mapping is None and accepted.numel() < batch:
        raise ValueError("Staging sampler counts do not cover the requests")
    if mapping is not None and (mapping.ndim != 1 or mapping.numel() < batch):
        raise ValueError("Staging request mapping does not cover the requests")
    align = table is not None
    if table is not None and table.ndim != 2:
        raise ValueError("Align staging requires a two-dimensional table")
    width = table.shape[1] if table is not None else 1
    if align and (computed is None or out_table is None or out_computed is None):
        raise ValueError("Align staging requires input and output tables and computed lengths")
    if table is not None:
        assert computed is not None and out_table is not None and out_computed is not None
        if (
            table.ndim != 2
            or width < 1
            or table.shape[0] < accepted.numel()
            or computed.ndim != 1
            or computed.numel() < accepted.numel()
            or out_table.shape != (capacity, width)
            or out_computed.shape != (capacity,)
        ):
            raise ValueError("Align staging metadata must cover the sampler rows and output capacity")
    tensors = (
        accepted,
        indices,
        offsets,
        mapping if mapping is not None else accepted,
        table if table is not None else accepted,
        computed if align and computed is not None else accepted,
        out_accepted,
        out_indices,
        out_offsets,
        out_mapping,
        out_table if align and out_table is not None else out_accepted,
        out_computed if align and out_computed is not None else out_accepted,
    )
    if any(t.dtype not in (torch.int32, torch.int64) or t.device != accepted.device for t in tensors):
        raise ValueError("Recovery metadata must be INT32/INT64 on one device")
    if any(not t.is_contiguous() for t in tensors[6:]):
        raise ValueError("Staging outputs must be contiguous")
    key = (*_key(tensors), out_indices.numel(), out_accepted.numel(), width, mapping is not None, align, copy_accepted)
    _compiled_stage(*key)(*(_flat(t) for t in tensors), indices.numel(), accepted.numel())


def align_kernel(dtypes, strides, block_size, width, mapped):
    import tilelang.ascend.language as T

    ni, na, nm, nc, ns, no = T.dynamic("ni na nm nc ns no")

    @T.prim_func
    def align(
        idx_mapping: T.Tensor((ni,), dtypes[0]),
        accepted: T.Tensor((na,), dtypes[1]),
        mapping: T.Tensor((nm,), dtypes[2]),
        computed: T.Tensor((nc,), dtypes[3]),
        state_indices: T.Tensor((ns,), dtypes[4]),
        num_accepted: T.Tensor((no,), dtypes[5]),
        count: T.int32,
    ):
        with T.Kernel(METADATA_BLOCK_CAP) as block:  # noqa: SIM117 - nested TileLang launch and thread domains
            with T.SimtVF(threads=METADATA_THREADS):
                for wave in T.serial(
                    (count + METADATA_BLOCK_CAP * METADATA_THREADS - 1) // (METADATA_BLOCK_CAP * METADATA_THREADS)
                ):
                    row = (wave * METADATA_BLOCK_CAP + block) * METADATA_THREADS + T.get_thread_binding(0)
                    if row < count:
                        request = T.alloc_var("int64", init=T.cast(row, "int64"))
                        if mapped:
                            request = T.cast(mapping[row * strides[2][0]], "int64")
                        slot = T.cast(idx_mapping[request * strides[0][0]], "int64")
                        if slot >= 0:
                            end = computed[request * strides[3][0]] + accepted[request * strides[1][0]] - 1
                            state_indices[slot * strides[4][0]] = T.cast(
                                T.min(T.max(end, 0) // block_size, width - 1), dtypes[4]
                            )
                            num_accepted[slot * strides[5][0]] = T.cast(1, dtypes[5])

    return align


@lru_cache(maxsize=128)
def _compiled_align(*key):
    import tilelang

    return tilelang.compile(align_kernel(*key), target="ascend", execution_backend="tvm_ffi")


def postprocess_align(
    idx_mapping: torch.Tensor,
    accepted: torch.Tensor,
    mapping: torch.Tensor | None,
    computed: torch.Tensor,
    state_indices: torch.Tensor,
    num_accepted: torch.Tensor,
    *,
    count: int,
    block_size: int,
    width: int,
) -> None:
    """Update running columns and reset copy bias after committing accepted state."""
    if not count:
        return
    if block_size < 1 or width < 1:
        raise ValueError("Align bookkeeping requires a positive block size and table width")
    tensors = (
        idx_mapping,
        accepted,
        mapping if mapping is not None else accepted,
        computed,
        state_indices,
        num_accepted,
    )
    if any(t.dtype not in (torch.int32, torch.int64) or t.device != accepted.device for t in tensors):
        raise ValueError("Align metadata must be INT32/INT64 on one device")
    key = (*_key(tensors), block_size, width, mapping is not None)
    _compiled_align(*key)(*(_flat(t) for t in tensors), count)


def warmup_align_metadata(
    computed: torch.Tensor,
    state_indices: torch.Tensor,
    num_accepted: torch.Tensor,
    *,
    block_size: int,
    width: int,
) -> None:
    """Compile both request-mapping modes without allocating or running a kernel.

    The upstream input batch uses contiguous INT64 request-slot mappings and
    INT32 sampler counts; the local RecoverSSM builder uses INT32 row mappings.
    The remaining layouts come from the actual cache group and model state.
    """
    dtypes = (
        "int64",
        "int32",
        "int32",
        str(computed.dtype).removeprefix("torch."),
        str(state_indices.dtype).removeprefix("torch."),
        str(num_accepted.dtype).removeprefix("torch."),
    )
    strides = ((1,), (1,), (1,), computed.stride(), state_indices.stride(), num_accepted.stride())
    for mapped in (False, True):
        _compiled_align(dtypes, strides, block_size, width, mapped)
