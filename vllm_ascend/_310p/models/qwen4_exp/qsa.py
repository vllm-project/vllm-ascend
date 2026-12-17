# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project

"""Qwen4 QSA configuration and execution dispatch on 310P."""

import torch

from .qsa_inputs import DenseDecodeInputs, SparseDecodeBatch
from .qsa_sparse import eager_paged_qsa, graph_paged_qsa, graph_sparse_paged_qsa


def project_mtp_qkv_gate(
    layer,
    qkv: torch.Tensor,
    positions: torch.Tensor,
    gate_out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    from vllm_ascend.models.qwen4_exp.qsa import apply_qsa_rope

    # 310P draft runs outside target position preparation. Gather
    # the draft layer's own rotary cache instead of target cos/sin.
    q_width = layer.q_size * (2 if layer.attn_output_gate else 1)
    q, k, v = qkv.split((q_width, layer.kv_size, layer.kv_size), dim=-1)
    q = q.reshape(-1, layer.num_heads, q_width // layer.num_heads)
    gate = None
    if layer.attn_output_gate:
        q, gate = q.chunk(2, dim=-1)
        gate = gate.flatten(-2)
    q = apply_qsa_rope(layer.rotary_emb, positions, layer.q_norm(q))
    k = k.reshape(-1, layer.num_kv_heads, layer.head_dim)
    k = apply_qsa_rope(layer.rotary_emb, positions, layer.k_norm(k))
    if gate_out is not None and gate is not None:
        gate_out.copy_(gate.view_as(gate_out))
        gate = gate_out.view(gate.shape)
    return q.flatten(-2), k.flatten(-2), v, gate


def use_native_qsa(vllm_config):
    from vllm_ascend.ascend_config import get_ascend_config

    return (
        get_ascend_config().enable_native_sparse_attention
        and vllm_config.model_config.dtype == torch.float16
        and vllm_config.speculative_config is None
    )


def use_native_qsa_decode(vllm_config):
    from vllm.config.compilation import CUDAGraphMode

    return (
        use_native_qsa(vllm_config)
        and not vllm_config.model_config.enforce_eager
        and vllm_config.compilation_config.cudagraph_mode == CUDAGraphMode.FULL_DECODE_ONLY
    )


def configure_paged_qsa(self, vllm_config):
    from .patch_metadata import install_qsa_metadata_patch

    install_qsa_metadata_patch()

    self._dense_qsa_budget = vllm_config.model_config.hf_text_config.indexer_budget
    self._use_native_qsa_310 = use_native_qsa(vllm_config)
    speculative = vllm_config.speculative_config
    self._requires_sparse_qsa_310 = vllm_config.model_config.max_model_len > self._dense_qsa_budget
    # The upstream projections validate TP, and vLLM sizes the KV cache
    # for the requested context. The Torch path uses the local head counts.
    parallel = vllm_config.parallel_config
    single_replica_and_stage = parallel.data_parallel_size == parallel.pipeline_parallel_size == 1
    supported_spec = speculative is None or (speculative.method == "mtp" and speculative.num_speculative_tokens == 1)
    if self._requires_sparse_qsa_310 and (
        vllm_config.model_config.dtype != torch.float16 or speculative is not None or not single_replica_and_stage
    ):
        raise ValueError("310P long QSA requires FP16, DP1, PP1, and MTP disabled.")
    from vllm.config.compilation import CUDAGraphMode

    graph_decode = (
        vllm_config.compilation_config.cudagraph_mode == CUDAGraphMode.FULL_DECODE_ONLY and single_replica_and_stage
    )
    if (
        vllm_config.cache_config.cache_dtype not in ("auto", "float16")
        or parallel.prefill_context_parallel_size != 1
        or parallel.decode_context_parallel_size != 1
        or not supported_spec
        or (not vllm_config.model_config.enforce_eager and not graph_decode)
        or vllm_config.cache_config.enable_prefix_caching
        or vllm_config.kv_transfer_config is not None
    ):
        raise ValueError(
            "310P Qwen4 requires local KV without prefix cache. Long QSA requires MTP disabled. "
            "Use FULL_DECODE_ONLY without MTP or with one MTP draft token."
        )


def run_paged_qsa(self, hidden_states, positions, query, key, value, output, metadata, main_metadata, side_metadata):
    if query is None or key is None or value is None:
        raise RuntimeError("QSA preparation did not produce Q/K/V tensors")
    decode_inputs = getattr(main_metadata, "qsa_310_decode_inputs", None)
    if isinstance(decode_inputs, SparseDecodeBatch):
        graph_sparse_paged_qsa(
            self.indexer,
            hidden_states,
            positions,
            query,
            key,
            value,
            self.kv_cache,
            output,
            decode_inputs,
            self.impl.scale,
            self._dense_qsa_budget,
        )
        return
    if isinstance(decode_inputs, DenseDecodeInputs):
        graph_paged_qsa(query, key, value, self.kv_cache, output, decode_inputs, self.impl.scale)
        return
    compressed = None
    if self._requires_sparse_qsa_310 or self._use_native_qsa_310:
        compressed = metadata[self.indexer.compressed_key_cache.prefix]
    eager_paged_qsa(
        self.indexer,
        hidden_states,
        positions,
        query,
        key,
        value,
        self.kv_cache,
        output,
        main_metadata,
        side_metadata,
        compressed,
        self.impl.scale,
        self._dense_qsa_budget,
    )
