#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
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
from contextlib import contextmanager
from typing import cast

import torch
import torch_npu
from vllm.config import get_current_vllm_config
from vllm.distributed import get_tp_group
from vllm.forward_context import is_forward_context_available
from vllm.logger import logger
from vllm.model_executor.layers import rotary_embedding as upstream_rope
from vllm.model_executor.layers.rotary_embedding import (
    DeepseekScalingRotaryEmbedding,
    DynamicNTKAlphaRotaryEmbedding,
    DynamicNTKScalingRotaryEmbedding,
    Gemma4RotaryEmbedding,
    Llama3RotaryEmbedding,
    MRotaryEmbedding,
    NTKScalingRotaryEmbedding,
    RotaryEmbedding,
    YaRNScalingRotaryEmbedding,
)
from vllm.model_executor.layers.rotary_embedding.common import ApplyRotaryEmb
from vllm.triton_utils import HAS_TRITON

from vllm_ascend.ascend_forward_context import _EXTRA_CTX
from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.platform import NPUPlatform
from vllm_ascend.utils import enable_sp, has_rope, is_vl_model

if HAS_TRITON:
    from vllm.model_executor.layers.rotary_embedding.mrope import triton_mrope

    from vllm_ascend.ops.triton.rope import rope_forward_triton, rope_forward_triton_siso

# Currently, rope ops used on npu requires detached cos && sin as inputs.
# However, RotaryEmbedding in vllm use cos_sin_cache as a whole variable.
# So we have to preprocess cos_sin_cache int cos && sin. In the future,
# we shall implement a new rope ops which accept cos_sin_cache as inputs.
# NOTE(Angazenn): MLA && SFA models uses attn_metadata to pass cos && sin
# to rope in AscendMLA(SFA)Impl. However, since rope is isolated from
# AscendAttentionBackendImpl for GQA models, we cannot pass cos && sin by
# attn_metadata. This causes that rope in GQA models must pass cos && sin
# by different approaches.
_cos_mla: torch.Tensor = None
_sin_mla: torch.Tensor = None
_cos_cache: torch.Tensor = None
_sin_cache: torch.Tensor = None
_cos_sin_flat: torch.Tensor | None = None
_cos_sin_cache: torch.Tensor = None
_cos: torch.Tensor = None
_sin: torch.Tensor = None
_cos_slice: torch.Tensor = None
_sin_slice: torch.Tensor = None


def set_cos_and_sin(vllm_config, max_num_reqs, decode_token_per_req, dtype, device):
    global _cos_mla
    global _sin_mla
    global _cos
    global _sin

    if _cos_mla is not None or _sin_mla is not None or _cos is not None or _sin is not None:
        return

    model_config = vllm_config.model_config
    max_num_batched_tokens = vllm_config.scheduler_config.max_num_batched_tokens

    if model_config.use_mla:
        rope_dim = model_config.hf_text_config.qk_rope_head_dim
        _cos_mla = torch.ones(max_num_batched_tokens, 1, 1, rope_dim, dtype=dtype, device=device)
        _sin_mla = torch.zeros(max_num_batched_tokens, 1, 1, rope_dim, dtype=dtype, device=device)
    elif not is_vl_model(vllm_config) and has_rope(vllm_config):
        rope_dim = model_config.get_head_size()
        # For models using partial rope like Qwen3-Next.
        if hasattr(model_config.hf_text_config, "partial_rotary_factor"):
            rope_dim = int(rope_dim * model_config.hf_text_config.partial_rotary_factor)
        elif hasattr(model_config.hf_text_config, "rotary_dim"):
            rope_dim = int(model_config.hf_text_config.rotary_dim)
        _cos = torch.ones(1, max_num_batched_tokens, 1, rope_dim, dtype=dtype, device=device)
        _sin = torch.zeros(1, max_num_batched_tokens, 1, rope_dim, dtype=dtype, device=device)


def apply_mla_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    B, N, D = x.shape
    S = 1
    x = x.view(B, N, S, D)
    x = torch_npu.npu_interleave_rope(x, cos, sin)
    return x.view(B, N, D)


def apply_indexer_rope(
    states: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, rope_dim: int, *, is_neox_style: bool
) -> torch.Tensor:
    """Rotate indexer queries and keys with the same output layout."""
    if rope_dim == 0:
        return states
    if HAS_TRITON:
        return rope_forward_triton_siso(states, cos, sin, rope_dim=rope_dim, is_neox_style=is_neox_style)

    rotary, tail = states.split([rope_dim, states.shape[-1] - rope_dim], dim=-1)
    rotary = rotary.unsqueeze(2)
    cos = cos.view(-1, 1, 1, rope_dim)
    sin = sin.view(-1, 1, 1, rope_dim)
    if is_neox_style:
        rotary = torch_npu.npu_rotary_mul(rotary, cos, sin)
    else:
        rotary = torch_npu.npu_interleave_rope(rotary, cos, sin)
        # The NPU operator emits split halves. Keep the same interleaved
        # cache layout as the Triton path.
        rotary = torch.stack(rotary.chunk(2, dim=-1), dim=-1).flatten(-2)
    return torch.cat([rotary.squeeze(2), tail], dim=-1)


def gather_mla_rope(cos_sin_cache: torch.Tensor, positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Gather positions from a model-owned cache in MLA's cos/sin layout."""
    cos, sin = cos_sin_cache.index_select(0, positions).chunk(2, dim=-1)
    return cos.repeat(1, 2)[:, None, None, :], sin.repeat(1, 2)[:, None, None, :]


def get_mla_rotary_buffers() -> tuple[torch.Tensor, torch.Tensor]:
    """Return the persistent MLA output buffers initialized by the runner."""
    return _cos_mla, _sin_mla


def get_cos_and_sin_mla(positions, use_cache=False, *, use_rope=True):
    global _cos_cache
    global _sin_cache
    global _cos_mla
    global _sin_mla
    global _cos_sin_flat
    num_tokens = positions.size(0)
    # Kimi's NoPE MLA retains a nonzero shared K projection; its dimensions
    # describe checkpoint storage, rather than an instruction to rotate it.
    if not use_rope:
        return _cos_mla[:num_tokens], _sin_mla[:num_tokens]
    # MLA-NoPE skip rope cache (e.g. GLM-5.3-Flash qk_rope_head_dim=0).
    # Do not copy indexer RoPE (last dim 32) into a 0-width MLA buffer.
    if _cos_mla is not None and _cos_mla.shape[-1] == 0:
        return _cos_mla[:num_tokens], _sin_mla[:num_tokens]
    # Layout dispatch, not a fast/slow fallback: the two registration paths
    # produce mutually exclusive cache layouts. The flat base only exists for
    # interleaved registration (row 2i / 2i+1 addressing); contiguous
    # registration has no interleaved base, and its per-half tables are
    # already contiguous. Each branch is the optimal gather for its own
    # layout, so neither can be dropped.
    if _cos_sin_flat is not None:
        # Interleaved registration (AscendRotaryEmbedding, MLA/SFA models):
        # gather from the contiguous flat view of the interleaved base, where
        # row 2i holds _cos_cache[i] and row 2i + 1 holds _sin_cache[i]. A row
        # gather from the strided per-half views would make aclnnIndex
        # materialize the whole cache table on every lookup; the flat base is
        # contiguous, so this is a plain row copy.
        even_positions = positions * 2
        cos = _cos_sin_flat[even_positions]
        sin = _cos_sin_flat[even_positions + 1]
    else:
        # Contiguous registration (AscendDeepseekScalingRotaryEmbedding):
        # the per-half tables are already contiguous, so indexing them
        # directly is a plain row gather with no materialization.
        cos = _cos_cache[positions]
        sin = _sin_cache[positions]
    cos = cos.unsqueeze(1).unsqueeze(2)
    sin = sin.unsqueeze(1).unsqueeze(2)
    if not use_cache:
        return cos, sin
    if _cos_mla is None or _cos_mla.shape[-1] != cos.shape[-1]:
        # use_cache=True callers expect a fixed-address slice of the persistent
        # buffer, because ACL graph replay reuses the captured cos/sin pointers.
        # This path cannot honour that, so it is only safe on the eager path:
        # reaching it inside a capture region would leave the replay reading
        # stale addresses. Upstream crashed here instead, so warn loudly.
        logger.warning_once(
            "MLA rope cache is unusable (buffer rope_dim=%s, requested rope_dim=%d);"
            " returning a temporary cos/sin pair instead of the persistent buffer."
            " This is unsafe inside ACL graph capture.",
            "unset" if _cos_mla is None else _cos_mla.shape[-1],
            cos.shape[-1],
        )
        return cos, sin
    _cos_mla[:num_tokens, ...] = cos
    _sin_mla[:num_tokens, ...] = sin
    return _cos_mla[:num_tokens, ...], _sin_mla[:num_tokens, ...]


_STATIC_ROPE_CACHES = ("_cos_sin_cache", "_cos_cache", "_sin_cache", "_cos_sin_flat")


def clear_rope_caches() -> None:
    """Drop references to cached RoPE modules and their static buffers."""
    upstream_rope._ROPE_DICT.clear()
    for name in _STATIC_ROPE_CACHES:
        globals()[name] = None


@contextmanager
def rope_cache_construction():
    """Start with empty RoPE caches and restore the previous references on failure."""
    instances = upstream_rope._ROPE_DICT
    previous_instances = dict(instances)
    previous_caches = {name: globals()[name] for name in _STATIC_ROPE_CACHES}
    clear_rope_caches()
    try:
        yield
    except BaseException:
        instances.clear()
        instances.update(previous_instances)
        globals().update(previous_caches)
        raise


def rebind_rope_caches(model: torch.nn.Module) -> None:
    """Publish the first RoPE module's buffers after IPC replaces them."""
    global _cos_sin_cache, _cos_cache, _sin_cache, _cos_sin_flat

    for module in model.modules():
        if isinstance(module, (AscendRotaryEmbedding, AscendYaRNRotaryEmbedding, AscendGemma4RotaryEmbedding)):
            _cos_sin_cache = module.cos_sin_cache
            if not isinstance(module, AscendRotaryEmbedding):
                # YaRN and Gemma4 publish only the main table at construction;
                # IPC replaces that buffer but cannot update its global alias.
                return
            cos = module._rope_derived_cos_cache
            sin = module._rope_derived_sin_cache
            _cos_cache, _sin_cache = cos, sin
            width = cos.shape[-1]
            if (
                cos.untyped_storage().data_ptr() == sin.untyped_storage().data_ptr()
                and cos.stride() == sin.stride() == (2 * width, 1)
                and sin.storage_offset() == cos.storage_offset() + width
            ):
                # Restore the daemon's interleaved view without allocating.
                flat = cos.as_strided((cos.shape[0] * 2, width), (width, 1))
            else:
                # Defensive path for a producer that published the two views
                # in separate storages; own the rebuilt cache as a buffer.
                flat = torch.stack((cos, sin), dim=1).flatten(0, 1)
                module.register_buffer("_rope_preload_interleaved_cache", flat, persistent=False)
            _cos_sin_flat = flat
            return


def _record_cos_sin_cache(cos_sin_cache):
    global _cos_sin_cache
    if _cos_sin_cache is not None:
        return
    _cos_sin_cache = cos_sin_cache


def _record_cos_and_sin_cache(cos_cache, sin_cache):
    global _cos_cache
    global _sin_cache
    global _cos_sin_flat
    _cos_cache = cos_cache
    _sin_cache = sin_cache
    # Contiguous registration: these per-half tables are already contiguous, so
    # get_cos_and_sin_mla gathers from them directly. Drop the interleaved flat
    # view so the fast path cannot read a stale buffer from the previous
    # registration.
    _cos_sin_flat = None


def _record_cos_and_sin_cache_interleaved(owner: "torch.nn.Module", cos_sin_cache) -> None:
    """Publish the interleaved cos/sin pair derived from ``cos_sin_cache``.

    ``cos_sin_cache`` is a non-persistent buffer of ``owner``, but the
    de-interleaved pair every MLA/SFA rope lookup reads through the module
    globals is a *derived* tensor pair, allocated while
    ``NPUWorker.load_model()`` holds the sleep-mode ``weights`` mem-pool.
    Holding them only in module globals makes them invisible to the level-2
    wake backup, which walks ``model.named_buffers()``: a level-2 wake then
    leaves every rope lookup reading discarded (remapped, zeroed) storage and
    silently changes the model output, while the pointers stay valid so nothing
    crashes. This is the ownership bug RFC #16558 describes.

    Own the pair as non-persistent buffers of the module that built it, the
    contract RFC #16558 section "Prefer model buffers or host values for static
    state" prescribes: the globals keep the very same tensor objects, so the
    lookup path and the addresses baked into captured ACL graphs are unchanged,
    ``named_buffers()`` de-duplicates the shared pair, and ``persistent=False``
    keeps them out of ``state_dict()`` and makes vLLM's layerwise reload keep
    their bytes instead of re-materialising them from meta storage.
    """
    global _cos_cache
    global _sin_cache
    global _cos_sin_flat
    if _cos_cache is not None or _sin_cache is not None:
        return
    hidden_dim = cos_sin_cache.shape[-1] // 2
    repeated = cos_sin_cache.view(-1, 2, hidden_dim).repeat(1, 1, 2)
    cos_cache, sin_cache = repeated.chunk(2, dim=1)
    _cos_cache = cos_cache.squeeze(1)
    _sin_cache = sin_cache.squeeze(1)
    owner.register_buffer("_rope_derived_cos_cache", _cos_cache, persistent=False)
    owner.register_buffer("_rope_derived_sin_cache", _sin_cache, persistent=False)
    # Contiguous flat view of the interleaved buffer: row 2i == _cos_cache[i]
    # and row 2i + 1 == _sin_cache[i]. get_cos_and_sin_mla gathers rows from
    # this view because a row gather from the strided per-half views makes
    # aclnnIndex materialize the whole cache per lookup; from the contiguous
    # flat base it is a plain row copy. The strided pair above must stay: it is
    # the registered derived-buffer pair (see docstring) and remains the gather
    # source for registrations that do not provide this view. The flat view
    # shares the same storage, so the sleep-mode wake backup that restores
    # those buffers in place covers it as well.
    _cos_sin_flat = repeated.view(-1, repeated.shape[-1])


def refresh_cos_and_sin_cache_interleaved(owner: "torch.nn.Module", cos_sin_cache) -> None:
    """Re-derive the published cos/sin pair after a reload rebuilt *cos_sin_cache*.

    Registration above is first-wins on purpose, so a layer that builds its own
    rotary module cannot displace the table the model published. A weight reload
    is the one case that has to overwrite it, and only for a table that is
    itself derived from the weights: Mistral Large 4's LeRoPE cache, which
    ``load_weights`` rebuilds. Every other model derives its table from the
    config, so a reload cannot make it stale and this path is not needed.

    The derived tables are refreshed **in place**. ``_cos_cache`` and
    ``_sin_cache`` are registered as the owner's buffers and are views over the
    one storage ``_cos_sin_flat`` spans, and those addresses are baked into
    captured ACL graphs; rebinding them would leave replay reading the previous
    allocation while the pointers stay valid, so nothing would crash and the
    rotation would silently use the pre-reload table. Writing through the two
    views covers every row of that storage — row 2i through ``_cos_cache[i]``,
    row 2i + 1 through ``_sin_cache[i]`` — so the flat view follows along
    without being rebuilt.
    """
    global _cos_sin_cache
    if _cos_cache is None or _sin_cache is None:
        _record_cos_sin_cache(cos_sin_cache)
        _record_cos_and_sin_cache_interleaved(owner, cos_sin_cache)
        return
    hidden_dim = cos_sin_cache.shape[-1] // 2
    repeated = cos_sin_cache.view(-1, 2, hidden_dim).repeat(1, 1, 2)
    cos_cache, sin_cache = repeated.chunk(2, dim=1)
    cos_cache = cos_cache.squeeze(1)
    sin_cache = sin_cache.squeeze(1)
    if cos_cache.shape != _cos_cache.shape or sin_cache.shape != _sin_cache.shape:
        raise ValueError(
            "The rebuilt rotary cache has a different shape than the published "
            f"one ({tuple(cos_cache.shape)} against {tuple(_cos_cache.shape)}). "
            "The published tables cannot be refreshed in place, and captured "
            "graphs hold their addresses."
        )
    # Unlike the derived pair, this one is dereferenced on every lookup rather
    # than captured, so rebinding the reference is what keeps it current.
    _cos_sin_cache = cos_sin_cache
    _cos_cache.copy_(cos_cache)
    _sin_cache.copy_(sin_cache)


def update_cos_sin(positions):
    global _cos
    global _sin
    global _cos_slice
    global _sin_slice

    if _cos_sin_cache is None or _cos is None or _sin is None:
        return

    num_tokens = positions.size(0)
    _cos[:, :num_tokens] = (
        _cos_sin_cache.index_select(0, positions).view(num_tokens, 2, -1).repeat(1, 1, 2).chunk(2, dim=-2)[0]
    )
    _sin[:, :num_tokens] = (
        _cos_sin_cache.index_select(0, positions).view(num_tokens, 2, -1).repeat(1, 1, 2).chunk(2, dim=-2)[1]
    )
    _cos_slice = _cos[:, :num_tokens]
    _sin_slice = _sin[:, :num_tokens]


def get_cos_and_sin_slice():
    return _cos_slice, _sin_slice


def rope_forward_oot(
    positions: torch.Tensor,
    query: torch.Tensor,
    key: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    head_size: int,
    rotary_dim: int,
    is_neox_style: bool,
    offsets: torch.Tensor | None = None,
    out_dtype: torch.dtype | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if out_dtype == torch.float8_e4m3fn and key is None:
        raise ValueError("float8_e4m3fn RoPE output requires a key tensor")
    query_shape, key_shape = query.shape, key.shape
    if offsets is not None:
        raise NotImplementedError("Batched rotary embedding is currently not supported on NPU.")
    if out_dtype is not None and out_dtype != torch.float8_e4m3fn:
        raise NotImplementedError(f"Unsupported RoPE output dtype: {out_dtype}")
    if HAS_TRITON:
        num_tokens = query.shape[0]
        if out_dtype == torch.float8_e4m3fn:
            if num_tokens == 0:
                return (
                    torch.empty(query_shape, dtype=out_dtype, device=query.device),
                    torch.empty(key_shape, dtype=out_dtype, device=key.device),
                )
            query_width = query.numel() // num_tokens
            key_width = key.numel() // num_tokens
            if query_width % head_size != 0 or key_width % head_size != 0:
                head_size = key_width
                if head_size == 0 or query_width % head_size != 0:
                    raise ValueError(
                        f"Cannot infer the FP8 RoPE head size from query_width={query_width}, key_width={key_width}"
                    )
            rotary_dim = min(rotary_dim, head_size)
        if out_dtype is None:
            # Ordinary Triton RoPE rotates its buffers in place. Copy them before calling
            # the kernel to preserve inputs and honor the custom op's out-of-place schema.
            query = query.clone(memory_format=torch.contiguous_format)
            key = key.clone(memory_format=torch.contiguous_format)
        query, key = rope_forward_triton(
            query.view(num_tokens, -1, head_size),
            key.view(num_tokens, -1, head_size),
            cos_sin_cache=cos_sin_cache,
            positions=positions,
            rope_dim=rotary_dim,
            is_neox_style=is_neox_style,
            out_dtype=out_dtype,
        )
    else:
        if out_dtype == torch.float8_e4m3fn:
            raise RuntimeError("float8_e4m3fn RoPE output requires Triton")
        # npu_mrope handles both full and partial rotary internally:
        # it splits query into queryRot[..., :rotary_dim] and queryPass[..., rotary_dim:],
        # where rotary_dim is inferred from cos_sin_cache.shape[-1].
        rotary_mode = "half" if is_neox_style else "interleave"
        query, key = torch_npu.npu_mrope(
            positions,
            query.contiguous().view(query.shape[0], -1),
            key.contiguous().view(key.shape[0], -1),
            cos_sin_cache,
            head_size,
            mrope_section=[0, 0, 0],
            rotary_mode=rotary_mode,
            cache_mode="default",
        )
    return query.view(query_shape), key.view(key_shape)


class AscendRotaryEmbedding(RotaryEmbedding):
    def __init__(
        self,
        head_size: int,
        rotary_dim: int,
        max_position_embeddings: int,
        base: float,
        is_neox_style: bool,
        dtype: torch.dtype,
        init_cache: bool = True,
    ) -> None:
        super().__init__(head_size, rotary_dim, max_position_embeddings, base, is_neox_style, dtype, init_cache)
        vllm_config = get_current_vllm_config()
        self.use_mtp = vllm_config.speculative_config and vllm_config.speculative_config.method == "mtp"
        _record_cos_sin_cache(self.cos_sin_cache)
        _record_cos_and_sin_cache_interleaved(self, self.cos_sin_cache)

    def forward_oot(
        self,
        positions: torch.Tensor,
        query: torch.Tensor,
        key: torch.Tensor | None,
        offsets: torch.Tensor | None = None,
        is_neox_style_override: bool | None = None,
        out_dtype: torch.dtype | None = None,
    ):
        if offsets is not None:
            raise NotImplementedError("Batched rotary embedding is currently not supported on NPU.")
        is_neox_style = self.is_neox_style
        if is_neox_style_override is not None:
            is_neox_style = is_neox_style_override
        is_draft_model = _EXTRA_CTX.is_draft_model if is_forward_context_available() else False
        if is_draft_model and self.use_mtp and enable_sp():
            tp_group = get_tp_group()
            positions = torch.ops.vllm.all_gather(positions.contiguous(), 0, tp_group.world_size, tp_group.unique_name)

        if key is None:
            if out_dtype == torch.float8_e4m3fn:
                raise ValueError("float8_e4m3fn RoPE output requires a key tensor")
            if out_dtype is not None:
                raise NotImplementedError(f"Unsupported RoPE output dtype: {out_dtype}")
            dummy_key = (
                torch.empty(query.shape[0], 0, self.head_size, dtype=query.dtype, device=query.device)
                if HAS_TRITON
                else torch.empty(
                    (query.shape[0], 1, self.head_size) if query.ndim == 3 else (query.shape[0], self.head_size),
                    dtype=query.dtype,
                    device=query.device,
                )
            )
            query, _ = rope_forward_oot(
                positions,
                query,
                dummy_key,
                self.cos_sin_cache,
                self.head_size,
                self.rotary_dim,
                is_neox_style,
            )
            return query, None
        rope_args = (
            positions,
            query,
            key,
            self.cos_sin_cache,
            self.head_size,
            self.rotary_dim,
            is_neox_style,
        )
        if out_dtype is None:
            return torch.ops.vllm.npu_rotary_embedding(*rope_args)
        return torch.ops.vllm.npu_rotary_embedding(*rope_args, out_dtype=out_dtype)


class AscendYaRNRotaryEmbedding(YaRNScalingRotaryEmbedding):
    def __init__(
        self,
        head_size: int,
        rotary_dim: int,
        max_position_embeddings: int,
        base: float,
        is_neox_style: bool,
        scaling_factor: float,
        dtype: torch.dtype,
        *,
        extrapolation_factor: float = 1,
        attn_factor: float = 1,
        beta_fast: int = 32,
        beta_slow: int = 1,
        apply_yarn_scaling: bool = True,
        mscale: float | None = None,
        mscale_all_dim: float | None = None,
        attention_factor: float | None = None,
        truncate: bool = False,
    ) -> None:
        # vLLM main (#56446) replaced the YaRN mscale parameters with
        # mscale/mscale_all_dim/attention_factor.
        extra_kwargs = {
            "beta_fast": beta_fast,
            "beta_slow": beta_slow,
            "mscale": mscale,
            "mscale_all_dim": mscale_all_dim,
            "attention_factor": attention_factor,
            "truncate": truncate,
        }
        super().__init__(
            head_size, rotary_dim, max_position_embeddings, base, is_neox_style, scaling_factor, dtype, **extra_kwargs
        )
        vllm_config = get_current_vllm_config()
        self.use_mtp = vllm_config.speculative_config and vllm_config.speculative_config.method == "mtp"
        _record_cos_sin_cache(self.cos_sin_cache)

    def forward_oot(
        self,
        positions: torch.Tensor,
        query: torch.Tensor,
        key: torch.Tensor,
        offsets: torch.Tensor | None = None,
        is_neox_style_override: bool | None = None,
        out_dtype: torch.dtype | None = None,
    ):
        return AscendRotaryEmbedding.forward_oot(
            self,
            positions,
            query,
            key,
            offsets,
            is_neox_style_override,
            out_dtype,
        )


class _AscendScaledRopeMixin:
    """Route a scaled RoPE variant to the NPU rotary kernel.

    Every variant that mixes this in differs from `RotaryEmbedding` only in
    how the cos/sin table is built: the scaling correction is folded into the
    base or the inverse frequencies once, when `_compute_cos_sin_cache` runs
    at init. Their forward is the inherited one, so swapping it for the fused
    NPU kernel leaves the result defined by the upstream cache, which the
    subclass must not touch.

    Variants that do more than reshape the table are deliberately left out:
    `Phi3LongRoPEScaledRotaryEmbedding` and `FourierRotaryEmbedding` override
    the forward, and `LinearScalingRotaryEmbedding` indexes a concatenated
    multi-factor cache through the `offsets` argument that `rope_forward_oot`
    rejects.
    """

    # Built by the `RotaryEmbedding` subclass this is mixed into. Declared so
    # the mixin type-checks on its own, since nothing it inherits provides it.
    cos_sin_cache: torch.Tensor

    def _init_ascend_rope(self) -> None:
        vllm_config = get_current_vllm_config()
        self.use_mtp = vllm_config.speculative_config and vllm_config.speculative_config.method == "mtp"
        _record_cos_sin_cache(self.cos_sin_cache)

    def forward_oot(
        self,
        positions: torch.Tensor,
        query: torch.Tensor,
        key: torch.Tensor | None,
        offsets: torch.Tensor | None = None,
        is_neox_style_override: bool | None = None,
        out_dtype: torch.dtype | None = None,
    ):
        # The delegate reads only what any `RotaryEmbedding` carries plus
        # `use_mtp`, which `_init_ascend_rope` sets, so the cast asserts a
        # contract the mixin satisfies without inheriting from it.
        return AscendRotaryEmbedding.forward_oot(
            cast(AscendRotaryEmbedding, self),
            positions,
            query,
            key,
            offsets,
            is_neox_style_override,
            out_dtype,
        )


class AscendDynamicNTKScalingRotaryEmbedding(_AscendScaledRopeMixin, DynamicNTKScalingRotaryEmbedding):
    """Dynamic NTK scaled RoPE (`rope_scaling.type == "dynamic"` with `factor`).

    Used by InternLM2 and InternLM2.5.
    """

    def __init__(
        self,
        head_size: int,
        rotary_dim: int,
        max_position_embeddings: int,
        max_trained_positions: int,
        base: float,
        is_neox_style: bool,
        scaling_factor: float,
        dtype: torch.dtype,
    ) -> None:
        super().__init__(
            head_size=head_size,
            rotary_dim=rotary_dim,
            max_position_embeddings=max_position_embeddings,
            max_trained_positions=max_trained_positions,
            base=base,
            is_neox_style=is_neox_style,
            scaling_factor=scaling_factor,
            dtype=dtype,
        )
        self._init_ascend_rope()


class AscendDynamicNTKAlphaRotaryEmbedding(_AscendScaledRopeMixin, DynamicNTKAlphaRotaryEmbedding):
    """Dynamic NTK RoPE parameterised by `alpha` instead of `factor`.

    Used by Hunyuan checkpoints.
    """

    def __init__(
        self,
        head_size: int,
        rotary_dim: int,
        max_position_embeddings: int,
        base: float,
        is_neox_style: bool,
        scaling_alpha: float,
        dtype: torch.dtype,
    ) -> None:
        super().__init__(
            head_size=head_size,
            rotary_dim=rotary_dim,
            max_position_embeddings=max_position_embeddings,
            base=base,
            is_neox_style=is_neox_style,
            scaling_alpha=scaling_alpha,
            dtype=dtype,
        )
        self._init_ascend_rope()


class AscendNTKScalingRotaryEmbedding(_AscendScaledRopeMixin, NTKScalingRotaryEmbedding):
    """Fixed and mixed NTK scaled RoPE (`rope_scaling.type == "ntk"`)."""

    def __init__(
        self,
        head_size: int,
        rotary_dim: int,
        max_position_embeddings: int,
        base: float,
        is_neox_style: bool,
        scaling_factor: float,
        dtype: torch.dtype,
        mixed_b: float | None = None,
    ) -> None:
        super().__init__(
            head_size=head_size,
            rotary_dim=rotary_dim,
            max_position_embeddings=max_position_embeddings,
            base=base,
            is_neox_style=is_neox_style,
            scaling_factor=scaling_factor,
            dtype=dtype,
            mixed_b=mixed_b,
        )
        self._init_ascend_rope()


class AscendLlama3RotaryEmbedding(_AscendScaledRopeMixin, Llama3RotaryEmbedding):
    """Llama 3 frequency-smoothed RoPE (`rope_scaling.type == "llama3"`)."""

    def __init__(
        self,
        head_size: int,
        rotary_dim: int,
        max_position_embeddings: int,
        base: float,
        is_neox_style: bool,
        dtype: torch.dtype,
        scaling_factor: float,
        low_freq_factor: float,
        high_freq_factor: float,
        orig_max_position: int,
    ) -> None:
        super().__init__(
            head_size=head_size,
            rotary_dim=rotary_dim,
            max_position_embeddings=max_position_embeddings,
            base=base,
            is_neox_style=is_neox_style,
            dtype=dtype,
            scaling_factor=scaling_factor,
            low_freq_factor=low_freq_factor,
            high_freq_factor=high_freq_factor,
            orig_max_position=orig_max_position,
        )
        self._init_ascend_rope()


# The op names of the variants built on `_AscendScaledRopeMixin`. They all reach
# `AscendRotaryEmbedding.forward_oot`, so a hardware profile that replaces that
# forward has to say what happens to these too: `register_ascend_customop` drops
# them on 310P, where the generic forward would select a kernel the hardware does
# not implement.
SCALED_ROPE_OP_NAMES = (
    "DynamicNTKScalingRotaryEmbedding",
    "DynamicNTKAlphaRotaryEmbedding",
    "NTKScalingRotaryEmbedding",
    "Llama3RotaryEmbedding",
)


class AscendGemma4RotaryEmbedding(Gemma4RotaryEmbedding):
    """Gemma4 proportional RoPE on the NPU rotary kernel.

    Subclasses rather than reusing AscendRotaryEmbedding so Gemma4's
    `_compute_inv_freq`, which zero-pads the non-rotated frequency pairs, keeps
    building the cos/sin cache. Only the forward is swapped, which lets full
    attention layers emit `npu_rotary_embedding` like the sliding ones instead
    of an unfused rotate_half chain.
    """

    def __init__(
        self,
        head_size: int,
        rotary_dim: int,
        max_position_embeddings: int,
        base: float,
        is_neox_style: bool,
        dtype: torch.dtype,
        scaling_factor: float = 1.0,
    ) -> None:
        # v0.36.0 added `scaling_factor` to the upstream proportional RoPE; both
        # the release lane and vLLM main forward it, so drop the old 0.35 branch.
        super().__init__(
            head_size,
            rotary_dim,
            max_position_embeddings,
            base,
            is_neox_style,
            dtype,
            scaling_factor=scaling_factor,
        )
        vllm_config = get_current_vllm_config()
        self.use_mtp = vllm_config.speculative_config and vllm_config.speculative_config.method == "mtp"
        _record_cos_sin_cache(self.cos_sin_cache)

    def forward_oot(
        self,
        positions: torch.Tensor,
        query: torch.Tensor,
        key: torch.Tensor | None,
        offsets: torch.Tensor | None = None,
        is_neox_style_override: bool | None = None,
        out_dtype: torch.dtype | None = None,
    ):
        return AscendRotaryEmbedding.forward_oot(
            self,
            positions,
            query,
            key,
            offsets,
            is_neox_style_override,
            out_dtype,
        )


class AscendDeepseekScalingRotaryEmbedding(DeepseekScalingRotaryEmbedding):
    def __init__(
        self,
        head_size: int,
        rotary_dim: int,
        max_position_embeddings: int,
        base: int,
        is_neox_style: bool,
        scaling_factor: float,
        dtype: torch.dtype,
        *,
        extrapolation_factor: float = 1,
        attn_factor: float = 1,
        beta_fast: int = 32,
        beta_slow: int = 1,
        mscale: float = 1,
        mscale_all_dim: float = 0,
    ) -> None:
        # Note: we adopt the native huggingface deepseek rope initialization code from
        # https://huggingface.co/deepseek-ai/DeepSeek-V3-0324/blob/main/modeling_deepseek.py for
        # its more ascend compute friendly
        self.scaling_factor = scaling_factor
        self.extrapolation_factor = extrapolation_factor
        self.attn_factor = attn_factor
        self.beta_fast = beta_fast
        self.beta_slow = beta_slow
        # Get n-d magnitude scaling corrected for interpolation.
        self.mscale = float(
            self._yarn_get_mscale(self.scaling_factor, float(mscale))
            / self._yarn_get_mscale(self.scaling_factor, float(mscale_all_dim))
            * attn_factor
        )
        super(DeepseekScalingRotaryEmbedding, self).__init__(
            head_size, rotary_dim, max_position_embeddings, base, is_neox_style, dtype
        )

        # NOTE: For ascend friendly computing, reorder sin and cos cache
        self.max_seq_len = math.ceil(max_position_embeddings * scaling_factor)
        self._set_cos_sin_cache(self.max_seq_len, device=NPUPlatform.device_type, dtype=dtype)

    def _yarn_get_mscale(self, scale: float = 1, mscale: float = 1) -> float:
        if scale <= 1:
            return 1.0
        return 0.1 * mscale * math.log(scale) + 1.0

    def _rotate_half(self, x):
        """Rotates half the hidden dims of the input."""
        x1 = x[..., : x.shape[-1] // 2]
        x2 = x[..., x.shape[-1] // 2 :]
        return torch.cat((-x2, x1), dim=-1)

    def _yarn_linear_ramp_mask(self, min_value, max_value, dim):
        # Note: The if conditional branch is not used here
        # to solve MTP compilation error.
        max_value += (min_value == max_value).float() * 0.001
        linear_func = (torch.arange(dim, dtype=torch.float32) - min_value) / (max_value - min_value)
        ramp_func = torch.clamp(linear_func, 0, 1)
        return ramp_func

    # Inverse dim formula to find dim based on number of rotations
    def _yarn_find_correction_dim(self, num_rotations, dim, base=10000, max_position_embeddings=2048):
        # Note: use torch instead of math to solve MTP compilation error.
        return (dim * torch.log(torch.tensor(max_position_embeddings) / (num_rotations * 2 * torch.pi))) / (
            2 * torch.log(torch.tensor(base))
        )

    # Find dim range bounds based on rotations
    def _yarn_find_correction_range(self, low_rot, high_rot, dim, base=10000, max_position_embeddings=2048):
        # Note: use torch instead of math to solve MTP compilation error.
        low = torch.floor(self._yarn_find_correction_dim(low_rot, dim, base, max_position_embeddings))
        high = torch.ceil(self._yarn_find_correction_dim(high_rot, dim, base, max_position_embeddings))
        # Note: use torch instead of max/min to solve MTP compilation error.
        return torch.clamp(low, min=0), torch.clamp(high, max=dim - 1)

    # Copied from transformers.models.llama.modeling_llama.apply_rotary_pos_emb
    def _apply_rotary_pos_emb(self, q, k, cos, sin, position_ids, unsqueeze_dim=1):
        """Applies Rotary Position Embedding to the query and key tensors.
        Args:
            q (`torch.Tensor`): The query tensor.
            k (`torch.Tensor`): The key tensor.
            cos (`torch.Tensor`): The cosine part of the rotary embedding.
            sin (`torch.Tensor`): The sine part of the rotary embedding.
            position_ids (`torch.Tensor`):
                The position indices of the tokens corresponding to the query and key tensors. For example, this can be
                used to pass offsetted position ids when working with a KV-cache.
            unsqueeze_dim (`int`, *optional*, defaults to 1):
                The 'unsqueeze_dim' argument specifies the dimension along which to unsqueeze cos[position_ids] and
                sin[position_ids] so that they can be properly broadcasted to the dimensions of q and k. For example,
                note that cos[position_ids] and sin[position_ids] have the shape [batch_size, seq_len, head_dim].
                Then, if q and k have the shape [batch_size, heads, seq_len, head_dim], then setting unsqueeze_dim=1
                makes cos[position_ids] and sin[position_ids] broadcastable to the shapes of q and k. Similarly,
                if q and k have the shape [batch_size, seq_len, heads, head_dim], then set unsqueeze_dim=2.
        Returns:
            `tuple(torch.Tensor)` comprising of the query and key tensors rotated using the Rotary Position Embedding.
        """
        cos = cos[position_ids]
        sin = sin[position_ids]
        cos = cos[:, None, None, :]
        sin = sin[:, None, None, :]

        if len(q.shape) == 3:
            q = q[:, :, None, :]
        if len(k.shape) == 2:
            k = k[:, None, None, :]
        elif len(k.shape) == 3:
            k = k[:, :, None, :]

        b, h_q, s, d = q.shape
        q = q.view(b, h_q, s, d // 2, 2).transpose(4, 3).reshape(b, h_q, s, d)

        b, h_k, s, d = k.shape
        k = k.view(b, h_k, s, d // 2, 2).transpose(4, 3).reshape(b, h_k, s, d)

        q_embed = (q * cos) + (self._rotate_half(q) * sin)
        k_embed = (k * cos) + (self._rotate_half(k) * sin)

        q_embed = q_embed.view(b, h_q, d)
        k_embed = k_embed.view(b, h_k, d)

        return q_embed, k_embed

    def _set_cos_sin_cache(self, max_seq_len, device, dtype):
        dim = self.rotary_dim

        freq_extra = 1.0 / (self.base ** (torch.arange(0, dim, 2, dtype=torch.float32, device=device) / dim))
        freq_inter = 1.0 / (
            self.scaling_factor * self.base ** (torch.arange(0, dim, 2, dtype=torch.float32, device=device) / dim)
        )

        low, high = self._yarn_find_correction_range(
            self.beta_fast,
            self.beta_slow,
            dim,
            self.base,
            self.max_position_embeddings,
        )
        inv_freq_mask = 1.0 - self._yarn_linear_ramp_mask(low, high, dim // 2).to(device=device, dtype=torch.float32)
        inv_freq = freq_inter * (1 - inv_freq_mask) + freq_extra * inv_freq_mask
        self.register_buffer("inv_freq", inv_freq, persistent=False)

        t = torch.arange(max_seq_len, device=device, dtype=torch.float32)

        freqs = torch.outer(t, inv_freq)
        cos_cached = torch.cat([freqs, freqs], dim=-1).cos() * self.mscale
        sin_cached = torch.cat([freqs, freqs], dim=-1).sin() * self.mscale
        cos_cached = cos_cached.to(dtype)
        sin_cached = sin_cached.to(dtype)
        cache = torch.cat([freqs.cos() * self.mscale, freqs.sin() * self.mscale], dim=-1).to(dtype)
        self.register_buffer("cos_sin_cache", cache, persistent=False)
        self.register_buffer("cos_cached", cos_cached, persistent=False)
        self.register_buffer("sin_cached", sin_cached, persistent=False)
        _record_cos_sin_cache(cache)
        _record_cos_and_sin_cache(cos_cached, sin_cached)

    def forward(
        self, positions: torch.Tensor, query: torch.Tensor, key: torch.Tensor, offsets: torch.Tensor | None = None
    ):
        if len(key.shape) == 2:
            key = key[:, None, :]
        # Note: we implement the non neox_style method with shuffle the last dim and neox style
        # calculation method which is also more compute friendly to the ascend machine
        # https://huggingface.co/deepseek-ai/DeepSeek-V3-0324/blob/main/modeling_deepseek.py
        is_neox_style = True
        if self.is_neox_style is False:
            b, h_q, d = query.shape
            query = query.view(b, h_q, d // 2, 2).transpose(3, 2).reshape(b, h_q, d)
            b, h_k, d = key.shape
            key = key.view(b, h_k, d // 2, 2).transpose(3, 2).reshape(b, h_k, d)
        q_pe, k_pe = torch.ops.vllm.npu_rotary_embedding(
            positions, query, key, self.cos_sin_cache, self.head_size, self.rotary_dim, is_neox_style
        )
        return q_pe, k_pe


class AscendMRotaryEmbedding(MRotaryEmbedding):
    # Empirical safety threshold for large Triton grids on Ascend NPU
    _ASCEND_TRITON_GRID_LIMIT = 65535

    def forward_triton(
        self,
        positions: torch.Tensor,
        query: torch.Tensor,
        key: torch.Tensor | None = None,
        offsets: torch.Tensor | None = None,
    ):
        assert positions.ndim == 2
        assert key is not None

        self._match_cos_sin_cache_dtype(query)
        self.cos = None
        self.sin = None
        if self.cos is None and self.sin is None:
            cos_sin = self.cos_sin_cache[positions]  # type: ignore
            cos, sin = cos_sin.chunk(2, dim=-1)
            self.cos = cos.contiguous()
            self.sin = sin.contiguous()
        query_shape = query.shape
        key_shape = key.shape

        assert self.mrope_section

        # When the grid becomes large, enable TRITON_ALL_BLOCKS_PARALLEL
        # to avoid scheduler/runtime failures.
        if query_shape[0] > self._ASCEND_TRITON_GRID_LIMIT and os.environ.get("TRITON_ALL_BLOCKS_PARALLEL") != "1":
            os.environ["TRITON_ALL_BLOCKS_PARALLEL"] = "1"

        q, k = triton_mrope(
            query,
            key,
            self.cos,
            self.sin,
            self.mrope_section,
            self.head_size,
            self.rotary_dim,
            self.mrope_interleaved,
            self.is_neox_style,
        )

        return q.reshape(query_shape), k.reshape(key_shape)

    def forward_oot(
        self,
        positions: torch.Tensor,
        query: torch.Tensor,
        key: torch.Tensor | None = None,
    ):
        if positions.ndim == 1 and key is None:
            # DFlash rotates fused context keys through the query argument.
            # For text positions M-RoPE equals RoPE; avoid a dummy key tensor.
            q_in = query
            query, unused_key = RotaryEmbedding.forward_static(
                positions,
                query,
                None,
                self.head_size,
                self.rotary_dim,
                self._match_cos_sin_cache_dtype(query),
                self.is_neox_style,
            )
            q_in.copy_(query.view(q_in.shape))
            return q_in, unused_key

        assert key is not None
        q_in, k_in = query, key
        if HAS_TRITON and positions.ndim == 2 and self.mrope_interleaved:
            # todo: need cann update in 8.5.0
            query, key = self.forward_triton(positions, query, key)
        elif self.mrope_section is None or tuple(self.mrope_section) not in ((16, 24, 24), (8, 12, 12)):
            query, key = super().forward_oot(positions, query, key)
        else:
            import torch_npu

            mrope_section = [0, 0, 0] if positions.ndim == 1 else self.mrope_section

            if self.cos_sin_cache.device != query.device:  # type: ignore
                self.cos_sin_cache = self.cos_sin_cache.to(  # type: ignore
                    query.device
                )  # type: ignore

            if self.cos_sin_cache.dtype != query.dtype:  # type: ignore
                self.cos_sin_cache = self.cos_sin_cache.to(  # type: ignore
                    query.dtype
                )  # type: ignore

            rotary_mode = "half" if self.is_neox_style else "interleave"

            query, key = torch_npu.npu_mrope(
                positions.to(dtype=torch.int64).contiguous(),
                query.contiguous(),
                key.contiguous(),
                self.cos_sin_cache.contiguous(),
                self.head_size,
                mrope_section=mrope_section,
                rotary_mode=rotary_mode,
            )

        # Upstream DFlash/DSpark assumes RoPE is in-place and discards the
        # return value; copy the rotated values back so that assumption holds.
        q_in.copy_(query.view(q_in.shape))
        k_in.copy_(key.view(k_in.shape))
        return q_in, k_in


class AscendApplyRotaryEmb(ApplyRotaryEmb):
    def __init__(
        self,
        enforce_enable: bool = False,
        is_neox_style: bool = True,
        enable_fp32_compute: bool = False,
    ) -> None:
        super().__init__(
            enforce_enable=enforce_enable,
            is_neox_style=is_neox_style,
            enable_fp32_compute=enable_fp32_compute,
        )

    def forward_oot(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        x, cos, sin, origin_shape, origin_dtype = self._pre_process(x, cos, sin)

        head_dim = x.shape[-1]
        rotary_dim = cos.shape[-1] * 2
        if rotary_dim > head_dim:
            raise ValueError(f"rotary_dim ({rotary_dim}) must not exceed head_dim ({head_dim})")

        if not self.is_neox_style and not get_current_hardware_profile().supports(
            HardwareCapability.FUSED_ROTARY_MUL_INTERLEAVE
        ):
            # The legacy ACL backend only supports half pairing.
            output = self.forward_static(x[..., :rotary_dim], cos, sin, is_neox_style=False)
            if rotary_dim < head_dim:
                output = torch.cat((output, x[..., rotary_dim:]), dim=-1)
            return self._post_process(output, origin_shape, origin_dtype)

        # cos, sin: [seq_len, rotary_dim // 2]
        if self.is_neox_style:
            cos = torch.cat((cos, cos), dim=-1)
            sin = torch.cat((sin, sin), dim=-1)
            rotary_mode = "half"
        else:
            # GPT-J/Kimi pairs adjacent dimensions and repeats each coefficient.
            cos = cos.repeat_interleave(2, dim=-1)
            sin = sin.repeat_interleave(2, dim=-1)
            rotary_mode = "interleave"
        # cos, sin: [1, seq_len, 1, rotary_dim]
        cos = cos.reshape(1, -1, 1, rotary_dim)
        sin = sin.reshape(1, -1, 1, rotary_dim)

        if rotary_dim == head_dim:
            output = torch_npu.npu_rotary_mul(x, cos, sin, rotary_mode=rotary_mode)
        else:
            x_rot = torch_npu.npu_rotary_mul(x[..., :rotary_dim], cos, sin, rotary_mode=rotary_mode)
            output = torch.cat((x_rot, x[..., rotary_dim:]), dim=-1)

        output = self._post_process(output, origin_shape, origin_dtype)

        return output
