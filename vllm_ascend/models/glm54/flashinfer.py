# SPDX-License-Identifier: Apache-2.0
"""Optional FlashInfer Ascend operators for GLM-5.4."""

from functools import lru_cache
from importlib import import_module

import torch
from vllm.logger import logger

from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.models.glm54.config import GLM54_INDEX_TOPK
from vllm_ascend.ops.catlass import HAS_CATLASS
from vllm_ascend.ops.catlass.compile_lock import ensure_catlass_compile_lock

PAGE_SIZE = 128
INDEX_HEADS = 32
INDEX_DIM = 128
MAX_QLI_ROWS = 4096
GLM_DSL_MODULE = "flashinfer.catlass_dsl.models.glm_v5"
QSFA = "quant_sparse_flash_attention"
QSMLA = "mixed_quant_sparse_flash_mla"
_QLI_PATH = "attention/quant_lightning_indexer"


@lru_cache(maxsize=1)
def catlass_available() -> bool:
    if not get_current_hardware_profile().supports(HardwareCapability.FP8_ATTENTION):
        return False
    # The wheel exports both Python entry points even without the optional DSL.
    # Check before selecting a kernel, since retrying after a KV write is unsafe.
    try:
        if import_module("flashinfer.config").jit_disabled():
            return False
        import_module("catlass.tla")
        if HAS_CATLASS:
            ensure_catlass_compile_lock()
    except (ImportError, AttributeError, OSError):
        return False
    return True


def prepare_paged_attention(name: str, options: tuple[bool, ...]) -> None:
    # TODO: Replace the two private launch APIs with FlashInfer's public compile-only entry.
    try:
        kernels = import_module(f"{GLM_DSL_MODULE}.{name}.kernels")
        launcher = import_module(f"{GLM_DSL_MODULE}.{QSFA}.qsfa_launch")
        kernel = kernels.online_attention_kernel if name == QSFA else kernels.csa_attention_kernel
        cache, arch, scalar_types = kernels._cache, kernels.base.NPU_ARCH, kernels._SCALARS
        launch_args = getattr(launcher, "launch_args", None)
        if launch_args is None:
            prepare, lock = launcher._prepare, launcher._compile_lock
    except (ImportError, AttributeError, OSError) as error:
        logger.warning_once("Skipping FlashInfer %s warmup, incompatible compile-only API (%s).", name, error)
        return

    # FlashInfer flattens contiguous arguments and rebinds their sizes and pointers at launch.
    device = torch.npu.current_device()
    q = torch.empty(1, dtype=torch.bfloat16, device=device)
    kv = torch.empty(1, dtype=torch.uint8, device=device)
    index = torch.empty(1, dtype=torch.int32, device=device)
    stats = torch.empty(1, dtype=torch.float32, device=device)
    tensors: tuple[torch.Tensor, ...]
    if name == QSFA:
        tensors = (q, kv, index, index, index, index, index, stats, q, stats, index)
    else:
        tensors = (q, kv, kv, index, index, index, index, index, index, q, stats, index)
    scalars = (1.0,) + (1,) * (len(scalar_types) - 1)
    if launch_args is not None:
        launch_args(cache, kernel, tensors, scalars, options, arch, scalar_types=scalar_types)
        return

    # launch_attention also launches the kernel. Publish only its prepared entry under the same lock.
    key = (q.device.index, tuple((t.dtype, t.is_contiguous()) for t in tensors), options)
    with lock:
        if key not in cache:
            cache[key] = prepare(f"glm_v5.{name}", kernel, tensors, scalars, options, arch, scalar_types)


@lru_cache(maxsize=1)
def load_qli():
    if not catlass_available():
        return None
    try:
        from flashinfer.attention import quant_lightning_indexer
    except (ImportError, AttributeError, OSError):
        logger.warning_once("FlashInfer lacks quant_lightning_indexer. Using native MXFP8 Top-K.")
        return None
    return quant_lightning_indexer


@lru_cache(maxsize=3)
def can_capture(path, *, decode=False):
    try:
        from flashinfer.npu import GraphCapability, graph_requirements
        from flashinfer.runtime import SchemaError
    except ImportError:
        return False
    kernel_id = f"catlass_dsl/{path}/Ascend950"
    try:
        capability, updates = graph_requirements(kernel_id)
    except SchemaError:
        if path != _QLI_PATH or not decode:
            return False
        # TODO: ce47a6f declares QLI capture-safe but omits GraphReplaySpec.
        # Use the registered capability for warmed one-token decode only.
        # Remove this branch once supported wheels include QLI replay evidence.
        try:
            from flashinfer.runtime import get_global_registry

            descriptor = get_global_registry().get(kernel_id)
            if descriptor.graph_replay is not None:
                return False
            capability, updates = descriptor.graph_capability, descriptor.graph_param_updates
        except (ImportError, AttributeError, SchemaError, KeyError, ValueError, RuntimeError):
            return False
    except (KeyError, ValueError, RuntimeError):
        return False
    return capability == GraphCapability.CAPTURE_SAFE and not updates


class QliSelector:
    """Only capture shapes warmed with this layer's cache and page layout."""

    def __init__(self):
        self.ready: set[tuple] = set()

    def __call__(self, query, query_scale, weights, key, key_scale, metadata, topk):
        capturing = torch.npu.is_current_stream_capturing()
        signature = (query.device, query.shape, metadata.block_table.shape, key.shape, key.stride(), key_scale.stride())
        if capturing and signature not in self.ready:
            return None
        result = select_indices(query, query_scale, weights, key, key_scale, metadata, topk)
        if result is None or capturing:
            return result
        if can_capture(_QLI_PATH, decode=query.shape[0] == metadata.block_table.shape[0]):
            if len(self.ready) >= 512:
                self.ready.clear()
            self.ready.add(signature)
        return result


def _qli_tile_lengths(starts, lengths, begin, end):
    """Rebase the queries and trim the unseen suffix of each request on device."""
    tile_starts = (starts - begin).clamp_(0, end - begin)
    # Visibility is right-aligned. A request crossing the tile end must not
    # attend to tokens computed in subsequent tiles. Keep the source views
    # unchanged for shared layers and graph replay.
    unseen = (starts[1:] - end).clamp_min_(0)
    tile_lengths = (lengths - unseen).masked_fill_(tile_starts[1:] == tile_starts[:-1], 0)
    return tile_starts, tile_lengths


def select_indices(query, query_scale, weights, key, key_scale, metadata, topk):
    """Run all live MXFP8 Top-K rows through the public CATLASS wheel entry."""
    rows = query.shape[0]
    table = metadata.block_table
    # Graph replay reads the same buffers the indexer builder refreshes for
    # each step, even when the scheduler replaces its input tensors.
    prepared = getattr(metadata, "qli_inputs", None)
    starts = prepared.query_start_loc if prepared is not None else metadata.query_start_loc
    lengths = prepared.seq_lens if prepared is not None else metadata.actual_seq_lengths_key
    if rows == 0 or topk != GLM54_INDEX_TOPK:
        return None
    if (
        query.shape != (rows, INDEX_HEADS, INDEX_DIM)
        or query.dtype != torch.float8_e4m3fn
        or query_scale.shape != (rows, INDEX_HEADS, 2, 2)
        or query_scale.dtype != torch.float8_e8m0fnu
        or weights.shape != (rows, INDEX_HEADS)
        or key.shape[1:] != (PAGE_SIZE, 1, INDEX_DIM)
        or key.dtype != torch.float8_e4m3fn
        or key_scale.shape != (*key.shape[:3], 2, 2)
        or key_scale.dtype != torch.float8_e8m0fnu
    ):
        raise ValueError("MXFP8 CATLASS QLI requires E4M3 Q/K, grouped E8M0 scales and 128-token pages")
    if (
        table.ndim != 2
        or not 0 < table.shape[0] <= 256
        or not 0 < table.shape[1] <= 32768
        or table.dtype != torch.int32
        or starts is None
        or starts.shape != (table.shape[0] + 1,)
        or lengths is None
        or lengths.shape != (table.shape[0],)
    ):
        return None

    op = load_qli()
    if op is None:
        return None
    starts = starts.int().contiguous()
    lengths = lengths.int().contiguous()
    table = table.contiguous()
    outputs = []
    for begin in range(0, rows, MAX_QLI_ROWS):
        end = min(begin + MAX_QLI_ROWS, rows)
        cu_q, used_k = starts, lengths
        if rows > MAX_QLI_ROWS:
            cu_q, used_k = _qli_tile_lengths(starts, lengths, begin, end)
        indices, _ = op(
            query[begin:end].contiguous(),
            key,
            weights[begin:end].float().contiguous(),
            query_scale[begin:end].contiguous(),
            key_scale,
            cu_q,
            used_k,
            table,
            topk=GLM54_INDEX_TOPK,
            backend="catlass_dsl",
        )
        outputs.append(indices)
    output = outputs[0] if len(outputs) == 1 else torch.cat(outputs, dim=0)
    logger.info_once("GLM-5.4 FlashInfer CATLASS QLI (indexer_kv_dtype=mxfp8, backend=catlass_dsl)")
    return output
