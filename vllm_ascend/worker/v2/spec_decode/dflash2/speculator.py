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

from typing import Any

from vllm.triton_utils import tl, triton
from vllm.v1.kv_cache_interface import AttentionSpec
from vllm.v1.worker.gpu.sample.gumbel import _DRAFT_NOISE_SALT, _log1p_neg_stable, spec_step_seed, tl_rand32
from vllm.v1.worker.gpu.spec_decode.dflash2.speculator import DFlash2Speculator, DFlash2TreeSpeculator
from vllm.v1.worker.gpu.spec_decode.dflash2.tree_commit import PagedKVCommit

from vllm_ascend.worker.v2.spec_decode.dflash.speculator import (
    AscendDFlashSpeculator,
)


@triton.jit
def _selector_walk_kernel_ascend(
    scores_ptr,
    candidate_ptr,
    sample_pos_ptr,
    req_state_ptr,
    temperature_ptr,
    seeds_ptr,
    tokens_ptr,
    realized_scores_ptr,
    num_steps: tl.constexpr,
    top_k: tl.constexpr,
    BLOCK_K: tl.constexpr,
    SAMPLE_PROBABILISTIC: tl.constexpr,
    USE_FP64: tl.constexpr,
):
    """Ascend variant of upstream ``_selector_walk_kernel``.

    The upstream stable ``log1p(-u)`` helper avoids libdevice log1p and
    preserves the positive Gumbel tail for small uniform draws.
    The signature mirrors upstream so the shared ``CandidateSampler`` can
    call it unmodified:
    ``SAMPLE_PROBABILISTIC`` gates greedy vs. probabilistic, and ``USE_FP64``
    is rejected via ``tl.static_assert`` (NPU Triton has no fp64
    philox/rand path), matching the other vllm_ascend gumbel kernels.
    """
    tl.static_assert(not USE_FP64, "fp64 gumbel is not supported on NPU")
    row = tl.program_id(0)
    offsets = tl.arange(0, BLOCK_K)
    mask = offsets < top_k
    req_state = tl.load(req_state_ptr + row * num_steps)
    valid = req_state >= 0
    temperature = tl.load(temperature_ptr + req_state, mask=valid, other=0.0)
    seed = tl.load(seeds_ptr + req_state, mask=valid, other=0)
    # Match upstream: a non-probabilistic draft is always greedy, regardless
    # of the request temperature
    effective_temp = temperature if SAMPLE_PROBABILISTIC else 0.0
    previous = 0
    for step in range(num_steps):
        flat = row * num_steps + step
        score_base = (flat * top_k + previous) * top_k
        scores = tl.load(
            scores_ptr + score_base + offsets,
            mask=mask & valid,
            other=float("-inf"),
        ).to(tl.float32)
        candidate_base = flat * top_k
        candidates = tl.load(
            candidate_ptr + candidate_base + offsets,
            mask=mask & valid,
            other=0,
        )

        if effective_temp == 0.0:
            # torch.argmax picks the first NaN even when another candidate is +inf.
            is_nan = scores != scores
            choice_scores = tl.where(tl.max(is_nan.to(tl.int32), axis=0) != 0, is_nan.to(tl.float32), scores)
        else:
            # Verification uses a probability-ratio test, so draft and target
            # draws must use independent noise streams, as in Ascend's sampler.
            position = tl.load(sample_pos_ptr + flat) - 1 + _DRAFT_NOISE_SALT
            # Int32 offsets select the 32-bit Philox counter path, which
            # consumes both halves of the seed.
            step_seed = spec_step_seed(seed, step)
            gumbel_seed = tl.randint(step_seed, position.to(tl.int32))
            uniform = tl_rand32(gumbel_seed, candidates.to(tl.int32), includes_zero=False)
            noise = -tl.log(-_log1p_neg_stable(uniform))
            sampled_scores = scores / effective_temp + noise
            # An all-NaN proposal ties at -inf and selects the first candidate.
            choice_scores = tl.where(sampled_scores == sampled_scores, sampled_scores, -float("inf"))

        _, index = tl.max(tl.where(mask, choice_scores, -float("inf")), axis=0, return_indices=True)
        tl.store(
            realized_scores_ptr + candidate_base + offsets,
            scores,
            mask=mask & valid,
        )
        token = tl.load(candidate_ptr + candidate_base + index, mask=valid, other=0)
        tl.store(tokens_ptr + flat, token, mask=valid)
        previous = index


class AscendDFlash2Speculator(DFlash2Speculator, AscendDFlashSpeculator):
    """DFlash2 speculative drafter on Ascend NPUs.

    The common Ascend behavior is inherited from AscendDFlashSpeculator:
    the NPU attention-metadata building (build_draft_attn_metadatas), the
    aclgraph manager wiring (init_cudagraph_manager), KV-cache/slot bookkeeping
    (set_attn), and the propose wrapper. Placing DFlash2Speculator first in
    the MRO makes its ``__init__`` (selector buffers) and its
    ``_generate_draft`` override win: the
    candidate top-k, selector scoring, sequential path walk, and draft-logits
    scatter run instead of plain DFlash drafting -- including inside the
    aclgraph capture, which captures ``self._generate_draft``. Selector scoring
    inherits the upstream context-free call: any internal ACLGraphWrapper
    bypasses its own capture/replay, while device operations still participate
    in an active outer draft capture.
    """

    # The model's compute_candidates aligns DP rows and exchanges TopK
    # candidates directly, without going through sample_draft.
    _lmhead_tp_sample_draft_supported = True


def _normalize_ascend_kv_cache_views(
    kv_cache: object,
    *,
    num_kv_heads: int,
    block_size: int,
) -> list[Any]:
    """Normalize Ascend's 5D / tuple / NHD KV cache into 4D HND-ordered views
    `(num_blocks, num_heads, tokens_per_block, dim)` with `stride(-1) == 1` so
    upstream vLLM's `PagedKVCommit` Triton kernel can be reused directly."""
    import torch

    raw_tensors: list[torch.Tensor]
    if isinstance(kv_cache, torch.Tensor):
        if kv_cache.dim() == 5 and kv_cache.shape[0] == 2:
            raw_tensors = [kv_cache[0], kv_cache[1]]
        elif kv_cache.dim() == 4:
            raw_tensors = [kv_cache]
        else:
            raise ValueError(
                f"Unsupported Ascend KV cache tensor shape {tuple(kv_cache.shape)} for DFlash2Tree commit."
            )
    elif isinstance(kv_cache, (tuple, list)) and len(kv_cache) >= 2:
        raw_tensors = [t for t in kv_cache if isinstance(t, torch.Tensor) and t.numel() > 0]
    else:
        raise ValueError(f"Unsupported Ascend KV cache container {type(kv_cache).__name__} for DFlash2Tree commit.")

    views: list[torch.Tensor] = []
    for tensor in raw_tensors:
        if tensor.dim() != 4 or tensor.stride(-1) != 1:
            raise ValueError(
                f"Expected 4D contiguous-tail KV cache view for DFlash2Tree commit, "
                f"got shape={tuple(tensor.shape)}, stride={tensor.stride()}."
            )
        if tensor.shape[1] == num_kv_heads and tensor.shape[2] == block_size:
            views.append(tensor)
        elif tensor.shape[1] == block_size and tensor.shape[2] == num_kv_heads:
            # NHD -> HND zero-copy view preserving stride(-1) == 1.
            views.append(tensor.transpose(1, 2))
        else:
            # Already 4D (e.g. packed/non-standard heads); pass through if head/block dims match upstream.
            views.append(tensor)
    return views


class AscendDFlash2TreeSpeculator(DFlash2TreeSpeculator, AscendDFlash2Speculator):
    """Calibrated DFlash-2 Tree-16 speculative drafter on Ascend NPUs.

    Reuses upstream `DFlash2TreeSpeculator` (`CalibratedTreeBuilder`,
    `PagedKVCommit`, `compact_tree_taps_and_positions`, `restore_chain_positions`)
    together with Ascend's DFlash ACLGraph/metadata machinery from
    `AscendDFlash2Speculator`. Only `_bind_commits()` is adapted to unwrap
    Ascend's split / NHD 5D KV cache layout into 4D views for upstream
    `PagedKVCommit`.
    """

    def _bind_commits(self) -> None:
        caches = []
        slot_mappings = []
        for gid, group in enumerate(self.kv_cache_config.kv_cache_groups):
            for name in group.layer_names:
                layer = self.target_layers.get(name)
                if layer is None:
                    continue
                spec = group.kv_cache_specs[name]
                if isinstance(spec, AttentionSpec):
                    if getattr(layer, "kv_sharing_target_layer_name", None):
                        continue
                    views = _normalize_ascend_kv_cache_views(
                        layer.kv_cache,
                        num_kv_heads=spec.num_kv_heads,
                        block_size=spec.block_size,
                    )
                    slot_mapping = self.block_tables.slot_mappings[gid]
                    for view in views:
                        caches.append(view)
                        slot_mappings.append(slot_mapping)
                else:
                    raise ValueError(
                        f"DFlash2Tree has no tree commit for layer {name} ({type(spec).__name__})."
                    )
        self.kv_commit = PagedKVCommit(caches, slot_mappings, self.num_speculative_steps + 1)
