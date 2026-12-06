#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# Copyright 2024 The vLLM team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# This file is a part of the vllm-ascend project.
#

import math
import os
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
import torch_npu

from vllm_ascend.utils import enable_custom_op

enable_custom_op()

# Metrics log: survives vLLM stdout/stderr redirection; path via env.
_METRICS_LOG_PATH = os.environ.get(
    "SFA_V1_PRECISION_METRICS_LOG",
    "/tmp/sfa_v1_precision_metrics.log",
)
with open(_METRICS_LOG_PATH, "w", encoding="utf-8"):
    pass


def _emit_metric(line: str) -> None:
    """Append ``line`` to the metrics log and echo it to stderr."""
    with open(_METRICS_LOG_PATH, "a", encoding="utf-8") as f:
        f.write(line + "\n")
    try:
        sys.stderr.write(line + "\n")
        sys.stderr.flush()
    except Exception:
        pass


if "torch_npu._inductor" not in sys.modules:
    sys.modules["torch_npu._inductor"] = MagicMock()

from vllm.forward_context import set_forward_context  # noqa: E402

from tests.e2e.pull_request.one_card.attention_utils import (  # noqa: E402
    BatchSpec,
    create_common_attn_metadata,
    create_vllm_config,
)
from vllm_ascend.attention.sfa_v1 import AscendSFAImpl  # noqa: E402
from vllm_ascend.device.device_config import is_950  # noqa: E402
from vllm_ascend.quantization.methods import AscendW8A8MXFP8DynamicLinearMethod  # noqa: E402

SPARSE_COUNT = 2048  # indexer_select_post_process (sfa_v1)

DEFAULT_RTOL = 1e-2
DEFAULT_ATOL = 1e-2

# Signal-relative checks (per-element |err|/|ref| near zero ref is unstable).
_MAX_SIG_REL_ERR = 1e-2  # max |out-ref| / peak |ref|
_MAX_MEAN_SIG_ERR = 5e-3  # mean |out-ref| / mean |ref|
_MAX_REL_ERR = 1e-2  # max per-element rel err where |ref| >= floor
_SIG_FLOOR_FRAC = 5e-1  # floor = this fraction of peak |ref|

_BLOCK_SIZE = 128
_TEST_NUM_HEADS = 8

BATCH_SPECS: dict[str, BatchSpec] = {
    "pure_decode_single": BatchSpec(
        seq_lens=[1024],
        query_lens=[1],
        name="pure_decode_single",
    ),
    "pure_decode_small_batch": BatchSpec(
        seq_lens=[64, 128, 256, 512],
        query_lens=[1, 1, 1, 1],
        name="pure_decode_small_batch",
    ),
    "pure_decode_large_batch": BatchSpec(
        seq_lens=[2048] * 16,
        query_lens=[1] * 16,
        name="pure_decode_large_batch",
    ),
    "pure_prefill_single": BatchSpec(
        seq_lens=[256],
        query_lens=[256],
        name="pure_prefill_single",
    ),
    "pure_prefill_small_batch": BatchSpec(
        seq_lens=[128, 256, 384],
        query_lens=[128, 256, 384],
        name="pure_prefill_small_batch",
    ),
    "pure_prefill_with_context": BatchSpec(
        seq_lens=[512, 1024],
        query_lens=[128, 256],
        name="pure_prefill_with_context",
    ),
    "mixed_small": BatchSpec(
        seq_lens=[64, 128, 256, 512],
        query_lens=[1, 1, 64, 128],
        name="mixed_small",
    ),
    "mixed_medium": BatchSpec(
        seq_lens=[1024, 1536, 2048, 256, 512],
        query_lens=[1, 1, 1, 64, 128],
        name="mixed_medium",
    ),
    "mtp_1_plus_1": BatchSpec(
        seq_lens=[256, 512, 1024],
        query_lens=[2, 2, 2],
        name="mtp_1_plus_1",
    ),
    "mtp_1_plus_3": BatchSpec(
        seq_lens=[256, 512, 1024, 1536],
        query_lens=[4, 4, 4, 4],
        name="mtp_1_plus_3",
    ),
    "mtp_1_plus_7": BatchSpec(
        seq_lens=[512, 1024, 2048],
        query_lens=[8, 8, 8],
        name="mtp_1_plus_7",
    ),
}


def _validate_spec(spec: BatchSpec) -> None:
    """Require seq_len <= SPARSE_COUNT so sparse matches dense reference."""
    for s, q in zip(spec.seq_lens, spec.query_lens):
        assert q <= s, f"query_len ({q}) must not exceed seq_len ({s})"
        assert s <= SPARSE_COUNT, (
            f"seq_len ({s}) must be <= SPARSE_COUNT ({SPARSE_COUNT}) so the "
            "sparse attention degenerates into dense attention for the "
            "reference comparison."
        )


_VLLM_CONFIG_CACHE: dict = {}


def _get_vllm_config(
    model: str,
    dtype: torch.dtype,
    *,
    max_model_len: int = 4096,
    tensor_parallel_size: int = 1,
):
    """Cached ``VllmConfig`` for DSA/SFA (fp8 quant stripped; heads capped for UT)."""
    key = (model, dtype, tensor_parallel_size)
    cfg = _VLLM_CONFIG_CACHE.get(key)
    if cfg is not None:
        return cfg
    dtype_str = "bfloat16" if dtype == torch.bfloat16 else "float16"
    cfg = create_vllm_config(
        model_name=model,
        tensor_parallel_size=tensor_parallel_size,
        max_model_len=max_model_len,
        dtype=dtype_str,
        block_size=_BLOCK_SIZE,
        num_gpu_blocks=4096,
        max_num_seqs=64,
        max_num_batched_tokens=max(8192, max_model_len * 2),
        enable_chunked_prefill=True,
        hf_overrides={"quantization_config": None},
        hf_config_override={
            "num_attention_heads": _TEST_NUM_HEADS,
            "num_key_value_heads": 1,
        },
    )
    _VLLM_CONFIG_CACHE[key] = cfg
    return cfg


def _build_paged_kv_cache_from_metadata(
    common_attn_metadata,
    seq_lens: list[int],
    k_nope_contexts: list[torch.Tensor],
    k_rope_contexts: list[torch.Tensor],
    block_size: int,
    kv_lora_rank: int,
    qk_rope_head_dim: int,
    dtype: torch.dtype,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Paged k_nope / k_rope caches from metadata block layout."""
    blocks_per_seq = [(s + block_size - 1) // block_size for s in seq_lens]
    total_blocks = sum(blocks_per_seq) + 1

    k_nope_cache = torch.zeros(total_blocks, block_size, 1, kv_lora_rank, dtype=dtype, device=device)
    k_rope_cache = torch.zeros(total_blocks, block_size, 1, qk_rope_head_dim, dtype=dtype, device=device)

    block_table = common_attn_metadata.block_table_tensor
    block_table.zero_()
    next_block_id = 1
    for b, s_len in enumerate(seq_lens):
        n_blocks = blocks_per_seq[b]
        for i in range(n_blocks):
            block_id = next_block_id
            block_table[b, i] = block_id
            tok_start = i * block_size
            tok_end = min(tok_start + block_size, s_len)
            length = tok_end - tok_start
            k_nope_cache[block_id, :length, 0, :] = k_nope_contexts[b][tok_start:tok_end]
            k_rope_cache[block_id, :length, 0, :] = k_rope_contexts[b][tok_start:tok_end]
            next_block_id += 1

    return k_nope_cache, k_rope_cache, block_table


def _build_topk_indices(
    seq_lens: list[int],
    query_lens: list[int],
    sparse_count: int,
    device: torch.device,
) -> torch.Tensor:
    """Causal top-k indices; shape ``(T, 1, sparse_count)`` int32, -1 pad."""
    num_tokens = sum(query_lens)
    topk = torch.full((num_tokens, 1, sparse_count), -1, dtype=torch.int32, device=device)

    cum_q = 0
    for b, s_len in enumerate(seq_lens):
        q_len = query_lens[b]
        ctx_len = s_len - q_len
        for j in range(q_len):
            valid_end = ctx_len + j + 1
            topk[cum_q + j, 0, :valid_end] = torch.arange(valid_end, dtype=torch.int32, device=device)
        cum_q += q_len

    return topk


def _reference_sparse_attention(
    ql_nope: torch.Tensor,
    q_pe: torch.Tensor,
    k_nope_cache: torch.Tensor,
    k_rope_cache: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: list[int],
    query_lens: list[int],
    scale: float,
    block_size: int,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """Fp32 dense MQA softmax baseline over causal prefix."""
    batch_size = len(seq_lens)
    outputs: list[torch.Tensor] = []

    cum_q = 0
    for b in range(batch_size):
        s_len = seq_lens[b]
        q_len = query_lens[b]
        ctx_len = s_len - q_len

        n_blocks = (s_len + block_size - 1) // block_size
        block_ids = block_table[b, :n_blocks].long()
        k_blocks = k_nope_cache[block_ids]
        k_rope_blocks = k_rope_cache[block_ids]

        k_full = k_blocks.reshape(n_blocks * block_size, -1)[:s_len]
        k_rope_full = k_rope_blocks.reshape(n_blocks * block_size, -1)[:s_len]

        K = torch.cat([k_full, k_rope_full], dim=-1).float()
        V = k_full.float()

        for j in range(q_len):
            t = cum_q + j
            valid_end = ctx_len + j + 1

            q_n = ql_nope[t].float()
            q_p = q_pe[t].float()
            Q = torch.cat([q_n, q_p], dim=-1)

            K_b = K[:valid_end]
            V_b = V[:valid_end]

            scores = (Q @ K_b.transpose(0, 1)) * scale
            attn = torch.softmax(scores, dim=-1)
            out = attn @ V_b
            outputs.append(out.to(out_dtype))

        cum_q += q_len

    return torch.stack(outputs, dim=0)


def _run_sfa_kernel(
    ql_nope: torch.Tensor,
    q_pe: torch.Tensor,
    k_nope_cache: torch.Tensor,
    k_rope_cache: torch.Tensor,
    block_table: torch.Tensor,
    topk_indices: torch.Tensor,
    cum_query_lens: torch.Tensor,
    seq_lens_tensor: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    """Call kernel via MagicMock self (only ``scale`` needed)."""
    fake_self = MagicMock()
    fake_self.scale = scale
    # An unset attribute on a MagicMock is truthy, which would select the
    # TurboQuant branch below.
    fake_self.enable_sparse_sfa_turboquant = False

    fake_attn_metadata = MagicMock()
    fake_attn_metadata.block_table = block_table

    return AscendSFAImpl._execute_sparse_flash_attention_process(
        fake_self,
        ql_nope,
        q_pe,
        (k_nope_cache, k_rope_cache),
        topk_indices,
        fake_attn_metadata,
        cum_query_lens,
        seq_lens_tensor,
    )


def _run_precision_check(
    spec: BatchSpec,
    dtype: torch.dtype,
    vllm_config,
    *,
    tensor_parallel_size: int,
) -> None:
    torch.manual_seed(2026)
    _validate_spec(spec)

    device = torch.device("npu")
    seq_lens = list(spec.seq_lens)
    query_lens = list(spec.query_lens)
    batch_size = spec.batch_size
    num_tokens = spec.compute_num_tokens()

    cache_config = vllm_config.cache_config
    hf_text = vllm_config.model_config.hf_text_config
    block_size = cache_config.block_size
    qk_rope_head_dim = hf_text.qk_rope_head_dim
    kv_lora_rank = hf_text.kv_lora_rank
    num_heads = hf_text.num_attention_heads

    head_dim = kv_lora_rank + qk_rope_head_dim
    scale = 1.0 / math.sqrt(head_dim)

    common_attn_metadata = create_common_attn_metadata(spec, block_size=block_size, device=device)

    k_nope_contexts = [torch.randn(s, kv_lora_rank, dtype=dtype, device=device) for s in seq_lens]
    k_rope_contexts = [torch.randn(s, qk_rope_head_dim, dtype=dtype, device=device) for s in seq_lens]

    k_nope_cache, k_rope_cache, block_table = _build_paged_kv_cache_from_metadata(
        common_attn_metadata=common_attn_metadata,
        seq_lens=seq_lens,
        k_nope_contexts=k_nope_contexts,
        k_rope_contexts=k_rope_contexts,
        block_size=block_size,
        kv_lora_rank=kv_lora_rank,
        qk_rope_head_dim=qk_rope_head_dim,
        dtype=dtype,
        device=device,
    )

    ql_nope = torch.randn(num_tokens, num_heads, kv_lora_rank, dtype=dtype, device=device)
    q_pe = torch.randn(num_tokens, num_heads, qk_rope_head_dim, dtype=dtype, device=device)

    topk_indices = _build_topk_indices(seq_lens, query_lens, SPARSE_COUNT, device)

    cum_query_lens = torch.tensor(
        [sum(query_lens[: i + 1]) for i in range(batch_size)],
        dtype=torch.int32,
        device=device,
    )
    seq_lens_tensor = torch.tensor(seq_lens, dtype=torch.int32, device=device)

    with set_forward_context(attn_metadata=None, vllm_config=vllm_config):
        backend_output = _run_sfa_kernel(
            ql_nope=ql_nope,
            q_pe=q_pe,
            k_nope_cache=k_nope_cache,
            k_rope_cache=k_rope_cache,
            block_table=block_table,
            topk_indices=topk_indices,
            cum_query_lens=cum_query_lens,
            seq_lens_tensor=seq_lens_tensor,
            scale=scale,
        )
    reference_output = _reference_sparse_attention(
        ql_nope=ql_nope,
        q_pe=q_pe,
        k_nope_cache=k_nope_cache,
        k_rope_cache=k_rope_cache,
        block_table=block_table,
        seq_lens=seq_lens,
        query_lens=query_lens,
        scale=scale,
        block_size=block_size,
        out_dtype=dtype,
    )

    tag = f"{spec.name},tp={tensor_parallel_size}"
    assert backend_output.shape == reference_output.shape, (
        f"[{tag}] backend shape {tuple(backend_output.shape)} != reference shape {tuple(reference_output.shape)}"
    )
    assert backend_output.dtype == reference_output.dtype, (
        f"[{tag}] backend dtype {backend_output.dtype} != reference dtype {reference_output.dtype}"
    )
    assert torch.isfinite(backend_output).all(), f"[{tag}] sparse flash attention produced non-finite values"

    torch.testing.assert_close(
        backend_output,
        reference_output,
        rtol=DEFAULT_RTOL,
        atol=DEFAULT_ATOL,
        msg=lambda m: f"[SFA:{tag}] kernel output diverges from baseline. {m}",
    )

    ref_f32 = reference_output.float()
    out_f32 = backend_output.float()
    diff = (out_f32 - ref_f32).abs()
    ref_abs = ref_f32.abs()
    peak = float(ref_abs.max())
    mean_ref_abs = float(ref_abs.mean())
    sig_floor = peak * _SIG_FLOOR_FRAC

    max_abs_err = float(diff.max())
    mean_abs_err = float(diff.mean())
    max_sig_rel_err = max_abs_err / peak if peak > 0 else 0.0
    mean_sig_rel_err = mean_abs_err / mean_ref_abs if mean_ref_abs > 0 else 0.0

    significant_mask = ref_abs >= sig_floor
    if significant_mask.any():
        per_elem_rel = diff[significant_mask] / ref_abs[significant_mask]
        max_rel_err_sig = float(per_elem_rel.max())
    else:
        max_rel_err_sig = 0.0

    _emit_metric(
        f"[SFA:{spec.name}] tp={tensor_parallel_size} dtype={dtype} "
        f"peak={peak:.4e} "
        f"max_abs_err={max_abs_err:.4e} "
        f"max_sig_rel_err={max_sig_rel_err * 100:.4f}% "
        f"mean_sig_rel_err={mean_sig_rel_err * 100:.4f}% "
        f"max_rel_err_sig(>={int(_SIG_FLOOR_FRAC * 100)}%peak)="
        f"{max_rel_err_sig * 100:.4f}%"
    )

    assert max_sig_rel_err < _MAX_SIG_REL_ERR, (
        f"[SFA:{tag}] dtype={dtype} signal-relative max error "
        f"{max_sig_rel_err * 100:.4f}% exceeds 1% budget "
        f"(peak={peak:.4e}, max_abs_err={max_abs_err:.4e})"
    )
    assert mean_sig_rel_err < _MAX_MEAN_SIG_ERR, (
        f"[SFA:{tag}] dtype={dtype} signal-relative mean error "
        f"{mean_sig_rel_err * 100:.4f}% exceeds 0.5% drift budget "
        f"(mean_ref_abs={mean_ref_abs:.4e}, mean_abs_err={mean_abs_err:.4e})"
    )
    assert max_rel_err_sig < _MAX_REL_ERR, (
        f"[SFA:{tag}] dtype={dtype} per-element relative error on "
        f">={int(_SIG_FLOOR_FRAC * 100)}%-of-peak elements "
        f"{max_rel_err_sig * 100:.4f}% exceeds 1% budget "
        f"(peak={peak:.4e}, max_abs_err={max_abs_err:.4e})"
    )


@patch("vllm_ascend.quantization.utils.detect_quantization_method", new=MagicMock(return_value=None))
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("model", ["deepseek-ai/DeepSeek-V3.2-Exp"])
@pytest.mark.parametrize("batch_spec_name", list(BATCH_SPECS.keys()))
@pytest.mark.parametrize("tensor_parallel_size", [1, 2, 4])
def test_sfa_sparse_flash_attention_precision(
    batch_spec_name: str,
    model: str,
    dtype: torch.dtype,
    tensor_parallel_size: int,
) -> None:
    """SFA V1 kernel vs fp32 dense MQA reference (decode, prefill, mixed, MTP)."""
    vllm_config = _get_vllm_config(model, dtype, tensor_parallel_size=tensor_parallel_size)
    _run_precision_check(
        BATCH_SPECS[batch_spec_name],
        dtype,
        vllm_config,
        tensor_parallel_size=tensor_parallel_size,
    )


@pytest.mark.parametrize("has_indexer", [True, False])
@pytest.mark.parametrize("kv_role", [None, "kv_producer", "kv_consumer"])
@pytest.mark.parametrize("is_mtp", [False, True])
def test_quant_mla_prolog_matches_v3(has_indexer, kv_role, is_mtp):
    """Compare both prologs on the same MXFP8 projections and cross-page slots."""
    if not is_950():
        pytest.skip("requires Ascend 950")
    ops = pytest.importorskip("cann_ops_transformer.ops")
    if not hasattr(ops, "quant_mla_prolog"):
        pytest.skip("requires CANN QuantMlaProlog")

    gen = torch.Generator().manual_seed(42)
    tokens, hidden_size, heads = 3, 6144, 8
    rank, latent, nope, rope = 2048, 512, 192, 64

    def bf16(*shape):
        return torch.randn(shape, generator=gen).bfloat16().npu()

    def projection(k, n):
        weight = (bf16(k, n) * 0.125).to(torch.float8_e4m3fn)
        scale = torch.randint(125, 129, (k // 64, n, 2), generator=gen, dtype=torch.uint8).npu()
        return SimpleNamespace(weight=weight, weight_scale=scale)

    layer = AscendSFAImpl.__new__(AscendSFAImpl)
    model = SimpleNamespace(
        dtype=torch.bfloat16,
        hf_config=SimpleNamespace(model_type="deepseek_mtp" if is_mtp else "glm_moe_dsa", rope_interleave=True),
    )
    layer.vllm_config = SimpleNamespace(
        model_config=model,
        kv_transfer_config=SimpleNamespace(kv_role=kv_role) if kv_role else None,
        speculative_config=SimpleNamespace(
            target_model_config=SimpleNamespace(hf_config=SimpleNamespace(model_type="glm_moe_dsa"))
        ),
    )
    layer.use_rope = layer.enable_sparse_sfa_c8 = True
    layer._is_mtp_layer = is_mtp
    layer.rl_weight_update_enabled = False
    layer.is_kv_consumer = kv_role == "kv_consumer"
    layer._nope_native_indexer_query = False
    layer._quant_type = AscendW8A8MXFP8DynamicLinearMethod
    layer.kv_cache_dtype, layer.c8_cache_dtype = "fp8", torch.float8_e4m3fn
    layer.q_lora_rank, layer.kv_lora_rank, layer.qk_rope_head_dim = rank, latent, rope
    layer.local_num_heads, layer.sfa_qsfa_tile_size = heads, 128
    layer.has_indexer = has_indexer
    layer.q_a_layernorm = SimpleNamespace(weight=bf16(rank), variance_epsilon=1e-5)
    layer.kv_a_layernorm = SimpleNamespace(weight=bf16(latent), variance_epsilon=1e-5)
    qkv_projection = projection(hidden_size, rank + latent + rope)
    q_projection = projection(rank, heads * (nope + rope))
    layer.W_UK_T = bf16(heads, nope, latent)
    layer.sfa_qsfa_k_nope_clip_alpha = None
    layer.sfa_qsfa_kr_cache_dummy = torch.empty(0, dtype=torch.bfloat16, device="npu")
    hidden = bf16(tokens, hidden_size)
    angle = bf16(tokens, rope // 2).repeat(1, 2)
    slots = torch.tensor([127, 128, -1], dtype=torch.int64, device="npu")
    rounds = 5 if is_mtp else 1
    inputs = [
        (
            (hidden + step / 16).bfloat16(),
            (angle + step / 16).cos(),
            (angle + step / 16).sin(),
            torch.where(slots >= 0, slots + step, slots),
        )
        for step in range(rounds)
    ]

    # Keep the old kernel only as a test oracle. Production MXFP8 no longer
    # contains its weight preparation, dispatch or opt-in/fallback switch.
    reference_weights = dict(
        weight_dq=torch_npu.npu_format_cast(qkv_projection.weight[:, :rank].contiguous(), 29),
        weight_dkv_kr=torch_npu.npu_format_cast(qkv_projection.weight[:, rank:].contiguous(), 29),
        weight_uq_qr=torch_npu.npu_format_cast(q_projection.weight.contiguous(), 29),
        weight_uk=layer.W_UK_T,
        dequant_scale_w_dq=qkv_projection.weight_scale.transpose(0, 1)[:rank]
        .contiguous()
        .flatten(1)
        .view(torch.float8_e8m0fnu),
        dequant_scale_w_dkv_kr=qkv_projection.weight_scale.transpose(0, 1)[rank:]
        .contiguous()
        .flatten(1)
        .view(torch.float8_e8m0fnu),
        dequant_scale_w_uq_qr=q_projection.weight_scale.transpose(0, 1)
        .contiguous()
        .flatten(1)
        .view(torch.float8_e8m0fnu),
    )

    def run(use_new):
        if use_new:
            layer.fused_qkv_a_proj, layer.q_proj = (
                SimpleNamespace(weight=p.weight.clone(), weight_scale=p.weight_scale.clone())
                for p in (qkv_projection, q_projection)
            )
            layer._process_weights_for_fused_prolog_v3()
            assert layer._quant_mla_prolog is not None
        cache = torch.zeros(2, 128, 1, 656, dtype=torch.uint8, device="npu").view(torch.float8_e4m3fn)
        outputs = []
        for step_hidden, step_cos, step_sin, step_slots in inputs:
            if use_new:
                _, q, qpe, qr = layer._sfa_preprocess_prolog_v3(step_hidden, (cache,), step_cos, step_sin, step_slots)
            else:
                x, scale = torch_npu.npu_dynamic_mx_quant(step_hidden, dst_type=torch.float8_e4m3fn)
                q, qpe, _, qr, qr_scale = torch_npu.npu_mla_prolog_v3(
                    token_x=x,
                    dequant_scale_x=scale.flatten(1).view(torch.float8_e8m0fnu),
                    rope_sin=step_sin,
                    rope_cos=step_cos,
                    kv_cache=cache,
                    kr_cache=layer.sfa_qsfa_kr_cache_dummy,
                    cache_index=step_slots,
                    rmsnorm_gamma_cq=layer.q_a_layernorm.weight,
                    rmsnorm_gamma_ckv=layer.kv_a_layernorm.weight,
                    rmsnorm_epsilon_cq=1e-5,
                    rmsnorm_epsilon_ckv=1e-5,
                    query_norm_flag=has_indexer,
                    qc_qr_scale=1.0,
                    kc_scale=1.0,
                    cache_mode="PA_BSND",
                    query_quant_mode=0,
                    weight_quant_mode=3,
                    kv_cache_quant_mode=3,
                    ckvkr_repo_mode=1,
                    quant_scale_repo_mode=1,
                    tile_size=128,
                    k_nope_clip_alpha=None,
                    **reference_weights,
                )
                q, qpe = q.view(tokens, heads, latent), qpe.view(tokens, heads, rope)
                if has_indexer:
                    qr = (qr.view(tokens, rank), qr_scale.view(tokens, -1))
            outputs.extend((q.float().cpu(), qpe.float().cpu()))
            if has_indexer:
                query, scale = qr
                outputs.append(
                    query.float().cpu().view(tokens, -1, 32)
                    * scale.view(torch.uint8).cpu().view(torch.float8_e8m0fnu).float().unsqueeze(-1)
                )
        raw = cache.view(torch.uint8).cpu().view(256, -1)
        assert raw.any(dim=1).nonzero().flatten().tolist() == list(range(127, 128 + rounds))
        rows = raw[127 : 128 + rounds]
        k = rows[:, :512].contiguous().view(torch.float8_e4m3fn).float().view(-1, 4, 128)
        k_scale = rows[:, 640:].contiguous().view(torch.float32).unsqueeze(-1)
        outputs.extend(
            [
                k * k_scale,
                rows[:, 512:640].contiguous().view(torch.bfloat16).float(),
            ]
        )
        return outputs

    reference, candidate = run(False), run(True)
    for expected, actual in zip(reference, candidate, strict=True):
        torch.testing.assert_close(actual.norm(), expected.norm(), rtol=0.02, atol=0.0)
        assert torch.nn.functional.cosine_similarity(actual.reshape(-1), expected.reshape(-1), dim=0) > 0.999
