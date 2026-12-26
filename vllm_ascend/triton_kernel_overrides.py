#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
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
#
"""NPU Triton kernel overrides registered with the vLLM kernel dispatcher.

This table replaces the retired ``patch/worker/patch_triton.py``
monkey-patch file. Each entry maps one upstream Triton kernel to its Ascend
implementation; ``register_triton_kernels()`` hands the whole table to
``vllm.triton_utils.dispatcher.register_kernels``, which swaps the defining
attribute and sweeps every ``from``-import copy by identity.

Three rules when editing the table:

- Keys must target the module where the kernel is *defined*
  (``func.__module__``), never a from-import copy site. The identity sweep
  matches the original object; a key pointing at a copy silently defeats it.
- Parameter contract, per call shape:

  * Plain calls (``kernel(...)``) and positional ``kernel[grid]``
    calls reach the impl untouched. Plain calls bind by name, so the
    impl must carry every original parameter name explicitly -- an
    impl-side ``**kwargs`` would swallow a renamed or dropped name
    silently, it only legitimately absorbs caller-only extras;
    positional calls bind by slot, so only the arity matters.
  * Keyword-only ``kernel[grid]`` calls are adapted: when the impl's
    parameter tuple equals the original's -- names *and* order -- the
    dispatcher forwards by name; otherwise it forwards positionally
    in the original's order, skipping arguments the caller omitted
    (later values shift left) and rejecting names outside the
    original's signature, so the impl must keep the original's
    relative order or values land in the wrong slots.

  Mirroring names covers plain call sites, mirroring order covers
  ``[grid]`` sites, and mirroring both also enables the by-name fast
  path. Two consequences: never rename an original parameter -- a
  verbatim call site that passes it by name hits a TypeError, and a
  keyword-only ``[grid]`` call silently shifts the value into the
  wrong positional slot. Keep NPU-only parameters in the impl's tail
  with defaults so a keyword-only ``[grid]`` relaunch still binds
  every original argument to its slot (see ``rejection_sample``).
- Values are either plain callables or raw ``@triton.jit`` kernels. The
  dispatcher swaps a raw kernel in directly -- never wrapping it -- so it
  launches natively with the caller's grid and must mirror the original
  kernel's parameter names and order; this is also the only shape that
  works for Triton *device functions*, which are inlined into other
  kernels at compile time. A plain callable is wrapped in
  ``KernelOverride`` and invoked as a plain function: launch arguments
  are forwarded, but the caller's grid reaches the impl only when it
  reimplements ``__getitem__`` -- so impls that relaunch with a different
  grid are written as launch adapters (see the ``ops/triton/`` modules).

Warmup: ``KernelOverride.warmup`` delegates only to values that are
themselves Triton kernels, so raw swaps keep compiling before ACL graph
capture while plain callables compile lazily on first launch. That
matches the retired patch: the JIT warmup registry only ever registered
vllm-ascend-owned kernels, so no table entry had pre-capture compilation
to lose.
"""

from __future__ import annotations

import functools
from collections.abc import Callable
from importlib.util import find_spec
from typing import Any

from vllm_ascend.logger import init_logger_ascend
from vllm_ascend.ops.causal_conv1d import causal_conv1d_fn, causal_conv1d_update
from vllm_ascend.ops.fused_qk_rmsnorm import fused_q_kv_rmsnorm
from vllm_ascend.ops.triton.apply_grammar_bitmask import apply_grammar_bitmask_npu
from vllm_ascend.ops.triton.fla.chunk import chunk_gated_delta_rule
from vllm_ascend.ops.triton.hy_v4_flash.build_dfly_reuse_indices import build_dfly_reuse_indices_kernel
from vllm_ascend.ops.triton.kda.kda import (
    chunk_kda,
    chunk_kda_with_fused_gate,
    fused_kda_gate,
    fused_recurrent_kda,
)
from vllm_ascend.ops.triton.mamba.precopy import precopy_mamba_align_fused_kernel
from vllm_ascend.ops.triton.metrics.num_nans import get_num_nans
from vllm_ascend.ops.triton.sample.categorical_sample import categorical_sample
from vllm_ascend.ops.triton.sample.fill_logprob_token_idx import (
    _fill_logprob_token_ids_kernel,
)
from vllm_ascend.ops.triton.sample.sampling_mask import sampling_mask_from_logits_npu
from vllm_ascend.ops.triton.sample.thinking_budget import (
    _load_effective_token_ascend,
    _update_committed_marker_cache_kernel_ascend,
)
from vllm_ascend.ops.triton.spec_decode.fused_add_argmax_to_blk import fused_add_argmax_to_blk
from vllm_ascend.ops.triton.spec_decode.suffix_corpus import launch_suffix_ingest
from vllm_ascend.ops.triton.spec_decode.suffix_finalize import launch_suffix_finalize
from vllm_ascend.ops.triton.spec_decode.suffix_local_scan import launch_suffix_local_scan
from vllm_ascend.ops.triton.spec_decode.suffix_observe import launch_suffix_observe
from vllm_ascend.ops.triton.spec_decode.xpress_latent_pass import xpress_latent_pass
from vllm_ascend.utils import vllm_version_is
from vllm_ascend.worker.v2.sample.apply_top_k_top_p import apply_top_k_top_p
from vllm_ascend.worker.v2.sample.bad_words import apply_bad_words
from vllm_ascend.worker.v2.sample.gumbel import apply_temperature
from vllm_ascend.worker.v2.sample.logprob import (
    compute_token_logprobs,
    compute_topk_scores,
)
from vllm_ascend.worker.v2.sample.min_p import apply_min_p
from vllm_ascend.worker.v2.sample.penalties import apply_penalties, bincount
from vllm_ascend.worker.v2.sample.trace_replay import apply_trace_tokens
from vllm_ascend.worker.v2.spec_decode.rejection_sampler_utils import (
    rejection_sample as npu_rejection_sample,
)

# A stdlib logger on the vllm_ascend tree, immune to the UCM monkey-patch
# of vllm.logger.init_logger; configure_ascend_logging() (NPUPlatform
# startup) attaches the console handler that makes these logs visible.
logger = init_logger_ascend(__name__)

# vLLM #66792 bypasses the inner Triton kernel on Ascend in verified main.
# Keep the selected definition in the table inspected by E2E and the dispatcher.
_TOP_K_TOP_P_TARGET = (
    "vllm.v1.sample.ops.topk_topp_triton.apply_top_k_top_p_triton"
    if vllm_version_is("0.35.0")
    else "vllm.v1.worker.gpu.sample.topk_topp_sampler.apply_top_k_top_p"
)


def _xpress_kernel_overrides() -> dict[str, Callable[..., Any]]:
    # Older vLLM releases lack the XPress package; their workers must not
    # ask the dispatcher to resolve these names, even for unrelated models.
    if find_spec("vllm.v1.worker.gpu.spec_decode.xpress") is None:
        return {}
    # Qwen3 XPressRefinerHead calls these wrappers through the kernels module.
    # TODO: Remove the latent override when upstream fits Ascend on-chip memory
    # and honors the checkpoint mixer stride for short speculative blocks.
    # TODO: Remove the full-vocab override when upstream matches Ascend
    # rounding, NaN masking and first-index tie semantics.
    return {
        "vllm.v1.worker.gpu.spec_decode.xpress.kernels.xpress_latent_pass": xpress_latent_pass,
        "vllm.v1.worker.gpu.spec_decode.xpress.kernels.fused_add_argmax_to_blk": fused_add_argmax_to_blk,
    }


# Shared entries that 310P registers too: its hook skips the full table but
# keeps the overrides the retired patch installed under HAS_TRITON.
_SHARED_KERNEL_OVERRIDES: dict[str, Callable[..., Any]] = {
    "vllm.model_executor.layers.mamba.ops.causal_conv1d.causal_conv1d_fn": causal_conv1d_fn,
    "vllm.model_executor.layers.mamba.ops.causal_conv1d.causal_conv1d_update": causal_conv1d_update,
    "vllm.models.common.ops.fused_qk_rmsnorm.fused_q_kv_rmsnorm": fused_q_kv_rmsnorm,
}

TRITON_KERNEL_OVERRIDES: dict[str, Callable[..., Any]] = {
    **_xpress_kernel_overrides(),
    # ---- vllm.v1.worker.gpu.sample.* host wrappers ------------------------
    # gumbel_sample is defined in gumbel.py; the eagle / spec-decode base /
    # dspark speculators and the sampler only from-import it. The identity
    # sweep covers every copy (the retired patch needed five assignments).
    "vllm.v1.worker.gpu.sample.gumbel.gumbel_sample": categorical_sample,
    # apply_temperature is also defined in gumbel.py; states.py is a copy
    # site (retired patch: two assignments).
    "vllm.v1.worker.gpu.sample.gumbel.apply_temperature": apply_temperature,
    # apply_min_p is defined in min_p.py; states.py only from-imports it.
    # The identity sweep covers every copy site.
    "vllm.v1.worker.gpu.sample.min_p.apply_min_p": apply_min_p,
    "vllm.v1.worker.gpu.sample.penalties.apply_penalties": apply_penalties,
    "vllm.v1.worker.gpu.sample.penalties.bincount": bincount,
    "vllm.v1.worker.gpu.sample.bad_words.apply_bad_words": apply_bad_words,
    "vllm.v1.worker.gpu.sample.logprob.compute_token_logprobs": compute_token_logprobs,
    # Upstream renamed compute_topk_logprobs to compute_topk_scores and
    # moved the definition into logprob.py; the other three modules
    # from-import it. One registration covers the three from-import copies
    # of the retired patch. The Ascend impl carries the same name and
    # signature as upstream and wires the custom logprob_token_ids branch
    # through the Ascend fill wrapper.
    "vllm.v1.worker.gpu.sample.logprob.compute_topk_scores": compute_topk_scores,
    # TODO: Remove when upstream guards empty launch grids (Ascend
    # rejects an empty grid with coreDim=0).
    "vllm.v1.worker.gpu.sample.trace_replay.apply_trace_tokens": apply_trace_tokens,
    # TODO: Remove after Triton-Ascend 3.6.0 is the minimum supported
    # version.
    "vllm.v1.worker.gpu.sample.thinking_budget._update_committed_marker_cache_kernel": (  # noqa: E501
        _update_committed_marker_cache_kernel_ascend
    ),
    # A Triton *device function* (inlined into other kernels at compile
    # time), so the value must itself be a Triton kernel: the dispatcher
    # swaps such values in directly and never wraps them, and the impl
    # mirrors the original's parameter names and order. The Ascend
    # rewrite replaces the upstream branch-local return with a masked
    # tl.load.
    # TODO: Remove after the new Q4 Triton-Ascend release is available.
    "vllm.v1.worker.gpu.sample.thinking_budget._load_effective_token": (  # noqa: E501
        _load_effective_token_ascend
    ),
    # In the tested Ascend configurations, upstream local_scan and ingest fail to
    # compile. Upstream finalize fails at runtime with shared-corpus decoding enabled.
    "vllm.v1.worker.gpu.spec_decode.suffix.speculator._suffix_local_scan_kernel": launch_suffix_local_scan,
    "vllm.v1.worker.gpu.spec_decode.suffix.speculator._suffix_finalize_kernel": launch_suffix_finalize,
    "vllm.v1.worker.gpu.spec_decode.suffix.speculator._suffix_ingest_kernel": launch_suffix_ingest,
    # Upstream observe runs correctly on Ascend. In the benchmark, bucket reduction
    # was faster than upstream atomic adds, including the cost of clearing request markers.
    "vllm.v1.worker.gpu.spec_decode.suffix.speculator._suffix_observe_kernel": launch_suffix_observe,
    # Class mount. KernelOverride is not a descriptor, so no implicit `cls`
    # is passed at call time; sampling_mask_from_logits_npu therefore keeps
    # a cls-free signature (the retired patch wrapped it in classmethod()).
    # Rationale: strided vocab-dimension loads over-allocate NPU UB.
    # TODO: Remove when Triton-Ascend can compile and efficiently lower
    # the upstream kernel.
    "vllm.v1.worker.gpu.sample.output.SamplingMaskTensors.from_logits": sampling_mask_from_logits_npu,
    # Upstream's only call site sits inside its compute_topk_scores, which
    # the registration above replaces with the Ascend host path; that
    # path wires the custom logprob_token_ids branch and calls the Ascend
    # fill wrapper directly (worker/v2/sample/logprob.py), so the upstream
    # kernel definition swapped here is not launched on the production
    # path. The raw swap stays as the defensive passthrough for direct
    # callers.
    # TODO: Remove once the compiler and Triton-Ascend toolkit support
    # the upstream fill_logprob_token_ids_kernel.
    "vllm.v1.worker.gpu.sample.logprob._fill_logprob_token_ids_kernel": _fill_logprob_token_ids_kernel,
    # Defined in metrics/logits.py; sampler.py and rejection_sampler.py are
    # copy sites (retired patch: two assignments).
    # TODO: Remove once the compiler and Triton-Ascend toolkit support the
    # upstream get_num_nans.
    "vllm.v1.worker.gpu.metrics.logits.get_num_nans": get_num_nans,
    # ---- vllm.v1.worker.gpu.spec_decode ------------------------------------
    # rejection_sample is defined in rejection_sampler_utils; the
    # rejection_sampler module only from-imports it. One registration
    # covers both retired assignments.
    "vllm.v1.worker.gpu.spec_decode.rejection_sampler_utils.rejection_sample": npu_rejection_sample,
    # ---- other upstream modules --------------------------------------------
    # The impl accepts the RC kernel's optional fill value. A non-default
    # fill value uses the reference filter because the fused NPU ABI has no
    # fill-value argument.
    _TOP_K_TOP_P_TARGET: apply_top_k_top_p,
    "vllm.v1.worker.gpu.structured_outputs._apply_grammar_bitmask_kernel": apply_grammar_bitmask_npu,
    "vllm.v1.worker.mamba_utils.precopy_mamba_align_fused_kernel": precopy_mamba_align_fused_kernel,
    # ---- vllm.model_executor / vllm.models ---------------------------------
    # The upstream causal_conv1d kernels and the fused Q/K RMSNorm kernel
    # reference tl.extra.cuda.gdc_wait, which Ascend Triton rejects at
    # compile time even when launch_pdl is False. Neither has a backend
    # dispatch path upstream yet.
    # TODO: Remove when upstream dispatches these kernels per backend.
    **_SHARED_KERNEL_OVERRIDES,
    # ---- vllm.third_party.flash_linear_attention.* ------------------------
    # chunk_gated_delta_rule is defined in ops/chunk.py; the ops package
    # re-exports it and the olmo/qwen GDN layers import that copy. The
    # identity sweep rebinds every copy (the retired patch reassigned the
    # package attribute directly).
    "vllm.third_party.flash_linear_attention.ops.chunk.chunk_gated_delta_rule": (  # noqa: E501
        chunk_gated_delta_rule
    ),
    # The KDA primitives are defined in ops/kda.py. The upstream
    # bailing_moe_v3 layer from-imports them directly from the module
    # and is their only consumer on this route: Kimi K3 ships a
    # self-contained vendored copy under models/kimi_k3/nvidia and
    # GLM-5 runs the AscendC kernels through
    # vllm_ascend/models/glm5next/ops/kda.py, so neither reaches these
    # keys. chunk_kda_with_fused_gate has no upstream caller today; it
    # stays for parity with the retired patch so a future
    # vllm.third_party consumer lands on the NPU impl.
    "vllm.third_party.flash_linear_attention.ops.kda.chunk_kda": chunk_kda,
    # Intentional deviation: upstream's ``lower_bound`` is itself the
    # formula switch (None disables the bound), while this impl
    # follows the glm5next vendored copy's API -- ``safe_gate``
    # selects the formula and ``lower_bound`` is only the value.
    # No caller reaches this key today.
    "vllm.third_party.flash_linear_attention.ops.kda.chunk_kda_with_fused_gate": (  # noqa: E501
        chunk_kda_with_fused_gate
    ),
    # The impl accepts ``lower_bound`` and mirrors upstream's
    # ``USE_LOWER_BOUND`` branch (``lower_bound * sigmoid(a*g)``), so
    # bailing_moe_v3's ``lower_bound=`` call works instead of raising
    # TypeError. Both branches checked numerically against upstream's
    # formulas on NPU (with and without bias); no bailing e2e exists
    # yet, so the coverage is unit-level, not model-level. The
    # unbounded softplus branch keeps a pre-existing compile
    # limit: for D>256 (BD>=512) it exceeds NPU UB and fails MLIR
    # compilation on A3, before and after this change. D=257 is
    # the smallest failing width and the base commit fails the
    # same way. Nothing in code forbids that combination:
    # bailing_moe_v3 passes ``lower_bound=None`` whenever
    # ``kda_safe_gate`` is false, and the config default is
    # false. Released checkpoints keep it away in practice --
    # Ling-3.0-flash, -flash-base, -tiny-base-30T, and 3.1-flash
    # all set head_dim=128 with kda_safe_gate=true. Supporting
    # the unbounded branch above D=256 needs a kernel fix, not
    # a wrapper or config change; it stays a separate follow-up
    # because this change keeps kernel bodies byte-identical
    # to base. The bounded branch compiles through D=512;
    # D=1024 (BD=1024) is its own limit. The
    # other
    # two bailing calls are safe: ``safe_gate``/``lower_bound`` vanish
    # into upstream's own ``**kwargs`` on GPU (upstream never reads
    # them) and the NPU impls swallow them the same way;
    # fused_recurrent_kda goes further and implements ``lower_bound``
    # (an NPU extension with its own default), a superset there, not
    # a gap.
    "vllm.third_party.flash_linear_attention.ops.kda.fused_kda_gate": fused_kda_gate,
    "vllm.third_party.flash_linear_attention.ops.kda.fused_recurrent_kda": (  # noqa: E501
        fused_recurrent_kda
    ),
}


# functools.cache keeps the registration one-shot: vLLM invokes the
# platform hook from every WorkerWrapperBase.init_worker, one process
# may create several workers (in-process TP), and the e2e conftest
# registers directly before the in-process engine starts -- so both
# entry points must stay idempotent. Re-registering would double-wrap
# kernels, re-run the identity sweep on a possibly polluted module set,
# and corrupt the serve smoke signals. Forked workers inherit the
# populated cache and stay no-ops, matching the previous latch.
@functools.cache
def register_triton_kernels() -> None:
    """Register all NPU Triton kernel overrides with the vLLM dispatcher."""
    # Fail fast: an ImportError here means the installed vLLM predates the
    # kernel dispatcher (vllm-project/vllm#43048) and this plugin cannot
    # install its kernel overrides.
    from vllm.triton_utils.dispatcher import register_kernels

    overrides = TRITON_KERNEL_OVERRIDES
    if not vllm_version_is("0.34.0"):
        overrides = {
            **overrides,
            # Triton-Ascend loads bool as i8; the upstream mask requires i1.
            "vllm.models.hy_v4.common.dfly_inputs._build_dfly_reuse_indices_kernel": build_dfly_reuse_indices_kernel,
        }
    register_kernels(overrides)
    logger.info(
        "Registered %d NPU Triton kernel overrides",
        len(overrides),
    )


@functools.cache
def register_shared_kernel_overrides() -> None:
    """Register the shared overrides on 310P, which skips the full table."""
    from vllm.triton_utils.dispatcher import register_kernels

    register_kernels(_SHARED_KERNEL_OVERRIDES)


def kernels_registered() -> bool:
    """Whether the override table has been registered in this process.

    Distinguishes "not registered yet" from the cached no-op state for
    callers that must not trigger a registration themselves: spawned
    engine workers import the e2e conftest only after the platform hook
    in WorkerWrapperBase.init_worker already registered the table, so
    the conftest skips its pre-registration snapshot instead of
    rebuilding it from the post-swap sites.
    """
    # currsize is 1 once the cached helper has completed a call, 0 before.
    return register_triton_kernels.cache_info().currsize > 0
