# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Self-contained specialized decode backend for DeepSeek-V4.1 on Ascend 950DT (RFC #60904)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch


@dataclass
class TargetEmbedBootSlot:
    use_table_flag: torch.Tensor
    dummy_embeds_ptr: int
    captured_input_ids_ptr: int | None = None
    active: bool = False


@dataclass(frozen=True)
class CachedDecodeIndices:
    idx_mapping: torch.Tensor
    cu_num_logits: torch.Tensor
    expanded_idx_mapping: torch.Tensor
    expanded_local_pos: torch.Tensor
    query_start_loc: torch.Tensor


@dataclass(frozen=True)
class DeferredEngramPost:
    output: torch.Tensor
    post: torch.Tensor
    comb: torch.Tensor


@dataclass
class TailAuxCollector:
    residuals: list[torch.Tensor]
    outputs: list[torch.Tensor]


@dataclass
class ActiveDecodeStep:
    batch: Any
    slot: int
    num_spec_tokens: int
    aux_hidden_states: list[torch.Tensor] | None = None
    stage_done: bool = False
    counts: tuple[torch.Tensor, torch.Tensor] | None = None
    staged_buffers: Any | None = None


def _check_kernel_wheel_abi() -> tuple[bool, str]:
    try:
        import dsv41_kernels

        abi = dsv41_kernels.ABI_VERSION
        if abi != "1.0":
            return False, f"ascend-dsv41-kernels ABI 1.0 (found {abi!r})"
        report = dsv41_kernels.check_compatibility()
        if report.abi_version != abi or not report.eligible_950dt_tp8:
            return False, f"ascend-dsv41-kernels 950DT TP8 support ({report.reason})"
        return True, ""
    except (ImportError, AttributeError, OSError, RuntimeError, TypeError, ValueError) as exc:
        return False, f"ascend-dsv41-kernels ABI 1.0 ({exc})"


def unsupported_specialized_decode_reasons(vllm_config: Any) -> list[str]:
    """Return every requirement missed by ``vllm_config`` for ``decode_backend=latency_specialized``."""
    from vllm import envs
    from vllm.config.compilation import CUDAGraphMode

    from vllm_ascend.device.device_config import is_950
    from vllm_ascend.utils import is_deepseek_v41

    p = getattr(vllm_config, "parallel_config", None)
    mc = getattr(vllm_config, "model_config", None)
    spec = getattr(vllm_config, "speculative_config", None)
    cg = getattr(getattr(vllm_config, "compilation_config", None), "cudagraph_mode", None)
    decode_mode = cg.decode_mode() if hasattr(cg, "decode_mode") else cg
    hf_cfg = getattr(mc, "hf_config", None)
    reqs = {
        "an Ascend 950DT NPU": is_950(),
        "a DeepSeek-V4.1 model architecture": hf_cfg is not None and is_deepseek_v41(hf_cfg),
        "tensor parallel size 8 without pipeline, data, expert, or context parallelism or micro-batching": (
            p is not None
            and (p.tensor_parallel_size, p.pipeline_parallel_size, p.data_parallel_size, p.decode_context_parallel_size, p.prefill_context_parallel_size) == (8, 1, 1, 1, 1)
            and not p.enable_expert_parallel
            and not getattr(p, "use_ubatching", False)
        ),
        "DSpark speculative decoding (num_speculative_tokens=5) without adaptive verification": (
            spec is not None and spec.method == "dspark" and spec.num_speculative_tokens == 5 and not getattr(spec, "enable_adaptive_verification", False)
        ),
        "FULL ACLGraph mode for decode batches": decode_mode == CUDAGraphMode.FULL,
        "no LoRA, sleep mode, or batch invariance": getattr(vllm_config, "lora_config", None) is None and not getattr(mc, "enable_sleep_mode", False) and not envs.VLLM_BATCH_INVARIANT,
    }
    missing = [need for need, ok in reqs.items() if not ok]
    ok, reason = _check_kernel_wheel_abi()
    if not ok:
        missing.append(reason)
    return missing


def validate_specialized_decode_deployment(vllm_config: Any) -> None:
    missing = unsupported_specialized_decode_reasons(vllm_config)
    if missing:
        raise ValueError(f"decode_backend=latency_specialized needs {'; '.join(missing)}.")


def is_specialized_decode_enabled(ascend_config: Any | None = None) -> bool:
    if ascend_config is None:
        from vllm_ascend.ascend_config import get_ascend_config

        try:
            ascend_config = get_ascend_config()
        except RuntimeError:
            return False
    return getattr(ascend_config, "decode_backend", "auto") == "latency_specialized"


is_low_latency_enabled = is_specialized_decode_enabled


def is_tp8_vocab_embedding_eligible(config: Any, parallel: Any) -> bool:
    return (
        is_specialized_decode_enabled()
        and not parallel.use_sequence_parallel_moe
        and not getattr(config, "tie_word_embeddings", False)
        and (config.vocab_size, config.hidden_size, config.hc_mult) == (129280, 5120, 4)
        and (parallel.tensor_parallel_size, parallel.pipeline_parallel_size, parallel.data_parallel_size, parallel.prefill_context_parallel_size, parallel.decode_context_parallel_size) == (8, 1, 1, 1, 1)
    )


def is_single_dspark_decode_batch(batch: Any) -> bool:
    return batch.num_reqs == 1 and batch.num_tokens == 6 and not batch.has_prefill and not batch.has_structured_output_reqs and not batch.is_dummy
