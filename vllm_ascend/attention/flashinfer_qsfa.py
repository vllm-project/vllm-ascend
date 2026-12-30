# SPDX-License-Identifier: Apache-2.0
"""Eager GLM-5.3 adapter for FlashInfer's paged FP8 attention."""

from dataclasses import dataclass
from functools import lru_cache
from itertools import pairwise

import torch
from vllm.logger import logger

from vllm_ascend.attention.flashinfer_qli import is_glm53


@lru_cache(maxsize=1)
def get_qsfa_kernel():
    """Probe the optional runtime once per worker, before preparing step metadata."""
    try:
        from catlass import tla  # noqa: F401
        from flashinfer import config
        from flashinfer.glm_v5 import quant_sparse_flash_attention

        if callable(quant_sparse_flash_attention) and not config.jit_disabled():
            return quant_sparse_flash_attention
    except (ImportError, OSError, AttributeError) as exc:
        logger.warning_once("FlashInfer QSFA unavailable, using native SFA: %s", str(exc))
    return None


def supports_qsfa(config, block_size: int) -> bool:
    model = config.model_config
    hf = model.hf_text_config
    return (
        is_glm53(hf)
        and model.enforce_eager
        and not getattr(getattr(config, "kv_transfer_config", None), "is_kv_consumer", False)
        and model.dtype == torch.bfloat16
        and config.cache_config.cache_dtype == "fp8"
        and config.parallel_config.tensor_parallel_size == 1
        and config.parallel_config.decode_context_parallel_size == 1
        and block_size == 128
        and getattr(hf, "num_attention_heads", None) == 64
        and getattr(hf, "kv_lora_rank", None) == 512
        and getattr(hf, "qk_rope_head_dim", None) == 64
        and getattr(hf, "index_topk", None) == 2048
        and getattr(hf, "qk_nope_head_dim", None) == 192
        and getattr(hf, "q_lora_rank", None) == 2048
    )


@dataclass(frozen=True)
class FlashInferQSFA:
    # Step-local metadata. Never cache K/V, Q or top-k across layers/steps.
    rows: int
    table: torch.Tensor
    lengths: torch.Tensor
    offsets: torch.Tensor | None

    @classmethod
    def prepare(cls, metadata, query_start_loc_cpu: torch.Tensor):
        table, lengths, cu = metadata.block_table, metadata.seq_lens, metadata.query_start_loc
        rows = metadata.num_actual_tokens
        if not rows or table.ndim != 2 or not 1 <= table.shape[1] <= 8192:
            return None
        batch = table.shape[0]
        if (
            not batch
            or lengths.shape != (batch,)
            or cu is None
            or cu.shape != (batch + 1,)
            or any(t.dtype != torch.int32 or t.device != table.device for t in (table, lengths, cu))
            or query_start_loc_cpu is None
            or query_start_loc_cpu.device.type != "cpu"
        ):
            return None
        # The PCP CPU mirror is in local request order (including dual chunks).
        # Uniform batches avoid the eager runner's device-to-host cu.tolist().
        starts = query_start_loc_cpu[: batch + 1].tolist()
        if len(starts) != batch + 1 or starts[0] != 0 or starts[-1] != rows:
            return None
        if any(b < a for a, b in pairwise(starts)):
            return None
        uniform = all(b - a == starts[1] for a, b in pairwise(starts))
        return cls(rows, table.contiguous(), lengths.contiguous(), None if uniform else cu.contiguous())

    def run(self, nope, rope, kv, indices, scale):
        rows = self.rows
        if (
            rope is None
            or nope.ndim != 3
            or nope.shape[1:] != (64, 512)
            or nope.shape[0] < rows
            or rope.shape != (nope.shape[0], 64, 64)
            or nope.dtype != torch.bfloat16
            or rope.dtype != torch.bfloat16
            or kv.dtype != torch.float8_e4m3fn
            or kv.ndim != 4
            or kv.shape[1:] != (128, 1, 656)
            or not 0 < kv.shape[0] < (1 << 25)
            or kv.stride(3) != 1
            or kv.stride(1) != 656
            or (kv.shape[0] > 1 and kv.stride(0) < 128 * 656)
            or indices.dtype != torch.int32
            or indices.shape[1:] not in ((2048,), (1, 2048))
            or indices.shape[0] < rows
            or any(t.device != self.table.device or t.requires_grad for t in (nope, rope, kv, indices))
        ):
            return None

        quant_sparse_flash_attention = get_qsfa_kernel()
        if quant_sparse_flash_attention is None:
            return None

        # query_layout=1 from MLA Prolog can be split into two views by SFA.
        # Only rejoin views proven to cover the same packed TND allocation.
        if (
            nope.stride() == rope.stride() == (64 * 576, 576, 1)
            and rope.storage_offset() == nope.storage_offset() + 512
            and nope.untyped_storage() is rope.untyped_storage()
        ):
            query = nope.as_strided((rows, 64, 576), nope.stride())
        else:
            query = torch.cat((nope[:rows], rope[:rows]), dim=-1)

        # The main cache already contains FP8 latent, BF16 RoPE and FP32
        # group scales in the required order. Keep any inter-page pitch.
        output, _ = quant_sparse_flash_attention(
            query,
            kv,
            indices[:rows].contiguous(),
            self.table,
            self.lengths,
            cu_seqlens_q=self.offsets,
            softmax_scale=float(scale),
            sparse_mode=3,
            return_softmax_lse=False,
        )
        # PCP collectives and O projection still consume padded token rows.
        if rows != nope.shape[0]:
            output = torch.nn.functional.pad(output, (0, 0, 0, 0, 0, nope.shape[0] - rows))
        return output
