# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections.abc import Callable
from functools import cache
from typing import TYPE_CHECKING, Any, NamedTuple

import torch
from vllm.logger import logger
from vllm.model_executor.warmup.jit_warmup_tilelang_helper import kernel_launcher

from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.ops.tilelang import HAS_TILELANG
from vllm_ascend.ops.tilelang.ascend_jit_warmup import AscendTileLangJitKernel

if TYPE_CHECKING:
    from vllm.config import VllmConfig

    from vllm_ascend.attention.sfa_v1 import AscendSFAMetadata

KEYPOOL_HISTORY = 2048
KEYPOOL_SIZE = 4
KEYPOOL_CANDIDATES = KEYPOOL_HISTORY + KEYPOOL_SIZE - 1
PAGE_SIZE = 128
PADDED_KEYPOOL_CANDIDATES = (KEYPOOL_CANDIDATES + PAGE_SIZE - 1) // PAGE_SIZE * PAGE_SIZE
QUERY_HEADS = 64
_DECODE_HEAD_TILES = (16, 32, QUERY_HEADS)
_KV_DIM = 512
_KV_HEADS = 1
_PACKED_SLOT_BYTES = 528
_MIN_PREFILL_TOKEN_PAIRS = 2048
VECTOR_CORES_PER_BLOCK = 2


def _uses_packed_keypool(config) -> bool:
    return (getattr(config, "index_topk", None), getattr(config, "index_kpool", None)) == (
        KEYPOOL_HISTORY,
        KEYPOOL_SIZE,
    )


def _use_tilelang_batch(metadata: "AscendSFAMetadata", *, decode: bool) -> bool:
    if decode:
        return (
            not metadata.num_prefills
            and not metadata.uses_pcp_sharded_layout
            and 0 < metadata.num_decode_tokens == metadata.num_actual_tokens
        )
    if not metadata.num_prefills or metadata.num_decode_tokens or not metadata.uses_pcp_sharded_layout:
        return False
    # The scheduler's upper bound avoids reading device lengths to skip small eager steps.
    return metadata.num_actual_tokens * metadata.max_seq_len >= _MIN_PREFILL_TOKEN_PAIRS


def _supports_layout(device, query, kv, indices, table, query_ends, kv_lengths) -> bool:
    return (
        query.device == device
        and query.ndim == 3
        and query.shape[0] > 0
        and query.shape[1:] == (QUERY_HEADS, _KV_DIM)
        and query.dtype == torch.bfloat16
        and kv.ndim == 4
        and 0 < kv.shape[0] <= (1 << 31) // PAGE_SIZE
        and kv.shape[1:] == (PAGE_SIZE, _KV_HEADS, _PACKED_SLOT_BYTES)
        and kv.dtype == torch.float8_e4m3fn
        and kv.is_contiguous()
        and kv.storage_offset() % 4 == 0
        and kv.device == query.device
        and indices.ndim == 3
        and indices.shape[:2] == (query.shape[0], 1)
        and indices.shape[-1] in (KEYPOOL_CANDIDATES, PADDED_KEYPOOL_CANDIDATES)
        and indices.stride(-1) == 1
        and indices.stride(0) >= indices.shape[-1]
        and table.ndim == 2
        and table.shape[0] > 0
        and table.shape[1] > 0
        and query_ends.shape == kv_lengths.shape == (table.shape[0],)
        and all(t.dtype == torch.int32 and t.device == query.device for t in (indices, table, query_ends, kv_lengths))
    )


class _QsfaKey(NamedTuple):
    scale: float
    head_tile: int


class PackedQsfa(AscendTileLangJitKernel[_QsfaKey]):
    """Specialize only the model scale and the on-chip head tile."""

    CompileKey = _QsfaKey

    def __init__(self, device: torch.device, decode: bool):
        super().__init__()
        self.device = device
        self.decode = decode
        self._device_index = device.index
        self._jit_impl: Any = None
        properties = torch.npu.get_device_properties(device)
        self.max_blocks = getattr(properties, "cube_core_num", None) or 0
        if self.max_blocks <= 0:
            vector_cores = getattr(properties, "vector_core_num", None) or 0
            self.max_blocks = vector_cores // VECTOR_CORES_PER_BLOCK

        tiles = _DECODE_HEAD_TILES if decode else (QUERY_HEADS,)
        self.head_tiles = tuple(tile for tile in tiles if QUERY_HEADS // tile <= self.max_blocks)

    def dispatch(self, *, scale: float, head_tile: int) -> _QsfaKey:
        return self.CompileKey(scale=scale, head_tile=head_tile)

    def get_warmup_keys(self, scale: float) -> list[_QsfaKey]:
        return self._trace_dispatch(self.dispatch)(scale=scale, head_tile=self.head_tiles)

    def warmup_inputs(self, compile_key: _QsfaKey) -> dict[str, _QsfaKey]:
        return {"key": compile_key}

    def _launch_shape(self, rows: int) -> tuple[int, int]:
        # Splitting heads repeats KV loads. Use idle blocks only when the whole batch fits in one wave.
        for tile in self.head_tiles:
            tasks = rows * (QUERY_HEADS // tile)
            if tasks <= self.max_blocks:
                return tile, tasks
        return QUERY_HEADS, self.max_blocks

    def kernel(self):
        if self._jit_impl is None:
            from vllm_ascend.ops.tilelang.qsfa_nope_kernel import make_qsfa_kernel

            self._jit_impl = make_qsfa_kernel()
        return self._jit_impl

    @kernel_launcher
    def __call__(self, key: _QsfaKey):
        return (), key

    def is_warmed(self, key: _QsfaKey) -> bool:
        if self._jit_impl is None:
            return False
        native_key, _ = self._jit_impl.func.parse_args(*key)
        return self._jit_impl._kernel_cache.get(native_key) is not None

    def run(
        self,
        query: torch.Tensor,
        kv: torch.Tensor,
        indices: torch.Tensor,
        table: torch.Tensor,
        query_ends: torch.Tensor,
        kv_lengths: torch.Tensor,
        scale: float,
        metadata: "AscendSFAMetadata",
    ) -> torch.Tensor | None:
        """Use the warmed specialization or leave the batch on native QSFA."""
        if (
            torch.compiler.is_compiling()
            or not _use_tilelang_batch(metadata, decode=self.decode)
            or not _supports_layout(self.device, query, kv, indices, table, query_ends, kv_lengths)
            or (not self.decode and torch.npu.is_current_stream_capturing())
        ):
            return None

        head_tile, blocks = self._launch_shape(query.shape[0])
        key = self.dispatch(scale=scale, head_tile=head_tile)
        if not self.is_warmed(key):
            return None

        kernel = self(key)
        q = query.contiguous()
        output = torch.empty_like(q)
        kernel(
            q,
            kv.squeeze(2).view(torch.float32),
            indices.squeeze(1),
            table.contiguous(),
            query_ends.contiguous(),
            kv_lengths.contiguous(),
            output,
            blocks,
        )
        return output

    def warmup_eager_prefill(self, scale: float) -> None:
        # Enforced eager PCP disables runner warmup. Compile the single tile once at model load.
        if not self.is_warmed(self.dispatch(scale=scale, head_tile=QUERY_HEADS)):
            self.warmup(scale)


@cache
def _qsfa_for_device(device: torch.device, decode: bool) -> PackedQsfa | None:
    qsfa = PackedQsfa(device, decode)
    if qsfa.max_blocks <= 0:
        return None
    try:
        # Resolve the optional Ascend backend before handing the wrapper to the registry.
        qsfa.kernel()
    except (ImportError, OSError) as exc:
        logger.warning_once("Using native C8 QSFA because TileLang could not load (%s).", str(exc))
        return None
    return qsfa


def initialize_qsfa(
    config: "VllmConfig",
    *,
    scale: float,
    cache_dtype: torch.dtype,
    num_heads: int,
    num_kv_heads: int,
    kv_lora_rank: int,
    qk_rope_head_dim: int,
    is_kimi_k31: bool,
) -> Callable[..., torch.Tensor | None] | None:
    """Bind eligible SFA layers to the worker's precompiled QSFA tiles."""
    model = config.model_config
    parallel = config.parallel_config
    if (
        not HAS_TILELANG
        or is_kimi_k31
        or cache_dtype != torch.float8_e4m3fn
        or qk_rope_head_dim != 0
        or kv_lora_rank != _KV_DIM
        or num_heads != QUERY_HEADS
        or num_kv_heads != _KV_HEADS
        or model.dtype != torch.bfloat16
        or parallel.tensor_parallel_size != 1
        or parallel.decode_context_parallel_size != 1
        or not _uses_packed_keypool(getattr(model, "hf_text_config", None))
        or not get_current_hardware_profile().supports(HardwareCapability.SUPPORT_TILELANG)
    ):
        return None

    transfer = config.kv_transfer_config
    dedicated_prefill = transfer is not None and transfer.is_kv_producer and not transfer.is_kv_consumer
    enable_jit_warmup = config.kernel_config.enable_jit_warmup
    if dedicated_prefill:
        if parallel.prefill_context_parallel_size <= 1 or not model.enforce_eager or parallel.data_parallel_size != 1:
            return None
    elif parallel.prefill_context_parallel_size != 1 or not enable_jit_warmup:
        return None

    return _bind_qsfa(scale, decode=not dedicated_prefill, enable_jit_warmup=enable_jit_warmup)


def _bind_qsfa(scale: float, *, decode: bool, enable_jit_warmup: bool) -> Callable[..., torch.Tensor | None] | None:
    qsfa = _qsfa_for_device(torch.device("npu", torch.npu.current_device()), decode)
    if qsfa is None:
        return None
    if enable_jit_warmup:
        # V2 drafts constructed outside the registry reuse the target's warmed tiles.
        qsfa.register_warmup(scale)
    else:
        qsfa.warmup_eager_prefill(scale)
    return qsfa.run
