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
"""Unit tests for the NPU Triton kernel override registration table.

Deliberately plain pytest functions (no ``TestBase``): importing this module
must not trigger ``adapt_patch`` so the table is validated in isolation.
"""

import importlib
import inspect
from typing import Any
from unittest.mock import MagicMock

import pytest
import torch

import vllm_ascend.worker.v2.sample.apply_top_k_top_p as topk_topp_impl_module
from vllm_ascend.triton_kernel_overrides import (
    TRITON_KERNEL_OVERRIDES,
    register_triton_kernels,
)
from vllm_ascend.utils import vllm_version_is

# The retired patch/worker/patch_triton.py carried 34 assignments; two
# were dead code, and the dispatcher's identity sweep collapsed the
# rest into 23 registrations. The five flash_linear_attention entries
# absorb the FLA and KDA swaps that the retired patch gained from
# upstream syncs, and the thinking_budget entry absorbs the
# device-function swap that used to be a manual lane (device functions
# register as raw kernels -- swapped in directly, never wrapped).
# MRV2 suffix decoding adds four launch adapters.
# XPress adds two host wrappers.
EXPECTED_OVERRIDE_COUNT = 29

# The sampler entry each lane must override. v0.36.0 gates the inner Triton
# kernel on device support (CUDA/ROCm only), so the target is the outer
# function the worker and speculative verification call on both lanes.
TOP_K_TOP_P_TARGET = (
    "vllm.v1.sample.ops.topk_topp_sampler.apply_top_k_top_p"
    if vllm_version_is("0.36.0")
    else "vllm.v1.worker.gpu.sample.topk_topp_sampler.apply_top_k_top_p"
)


def _resolve(key: str):
    """Resolve one table key the way the dispatcher does it.

    Returns (host, attr, defining_module). The last dotted segment is the
    attribute name; a module part ending in an uppercase name is a class
    mount (module + class), otherwise the whole part is the module.
    """
    module_part, attr = key.rsplit(".", 1)
    parts = module_part.split(".")
    if parts[-1][:1].isupper():
        module = importlib.import_module(".".join(parts[:-1]))
        return getattr(module, parts[-1]), attr, ".".join(parts[:-1])
    return importlib.import_module(module_part), attr, module_part


@pytest.mark.parametrize("key", sorted(TRITON_KERNEL_OVERRIDES))
def test_key_targets_the_definition_module(key):
    """Every key must point at the kernel's defining module.

    A pure re-export copy resolves to the same object and happens to sweep
    correctly, but a copy that wraps or rebinds does not: registration
    succeeds with no warning while the real kernel keeps running upstream.
    ``__module__`` is the machine-checkable definition site, so the rule
    holds for every key.
    """
    host, attr, defining_module = _resolve(key)
    original = getattr(host, attr)
    # Unwrap classmethod/bound-method shells so __module__ is comparable.
    func = getattr(original, "__func__", original)
    assert func.__module__ == defining_module, (
        f"{key!r} targets a copy site; the kernel is defined in "
        f"{func.__module__!r}. Point the key at the defining module."
    )


@pytest.mark.parametrize("key", sorted(TRITON_KERNEL_OVERRIDES))
def test_impl_is_callable(key):
    assert callable(TRITON_KERNEL_OVERRIDES[key])


def test_table_covers_the_retired_patch():
    assert len(TRITON_KERNEL_OVERRIDES) == EXPECTED_OVERRIDE_COUNT


def test_xpress_overrides_target_both_wrappers():
    kernels = pytest.importorskip("vllm.v1.worker.gpu.spec_decode.xpress.kernels")
    from vllm_ascend.ops.triton.spec_decode.fused_add_argmax_to_blk import fused_add_argmax_to_blk
    from vllm_ascend.ops.triton.spec_decode.xpress_latent_pass import xpress_latent_pass

    for wrapper in (xpress_latent_pass, fused_add_argmax_to_blk):
        assert TRITON_KERNEL_OVERRIDES[f"{kernels.__name__}.{wrapper.__name__}"] is wrapper


def test_register_triton_kernels_hands_over_the_whole_table(monkeypatch):
    import vllm.triton_utils.dispatcher as dispatcher

    import vllm_ascend.triton_kernel_overrides as overrides

    register = MagicMock()
    monkeypatch.setattr(dispatcher, "register_kernels", register)
    # Reset the cached registration: the helper may already have run in
    # this session, and the test must observe the handover itself.
    overrides.register_triton_kernels.cache_clear()
    try:
        register_triton_kernels()
        expected = TRITON_KERNEL_OVERRIDES
        if not vllm_version_is("0.34.0"):
            expected = {
                **expected,
                "vllm.models.hy_v4.common.dfly_inputs._build_dfly_reuse_indices_kernel": (
                    overrides.build_dfly_reuse_indices_kernel
                ),
            }
        register.assert_called_once_with(expected)
        assert expected[TOP_K_TOP_P_TARGET] is topk_topp_impl_module.apply_top_k_top_p
    finally:
        overrides.register_triton_kernels.cache_clear()


def test_topk_topp_target_is_the_symbol_the_worker_calls():
    """The table must name the outer sampler the worker actually calls.

    Patching the inner Triton kernel on v0.36.0 leaves the override
    unreachable on Ascend: the outer entry checks device support first and
    falls back to the sorting path. The dispatcher only rebinds references
    to the exact object it is given, so a target the worker never calls
    would silently keep the slow fallback.
    """
    import vllm.v1.worker.gpu.sample.states as worker_states

    from vllm_ascend.triton_kernel_overrides import _TOP_K_TOP_P_TARGET

    assert _TOP_K_TOP_P_TARGET == TOP_K_TOP_P_TARGET
    module_name, _, attr = TOP_K_TOP_P_TARGET.rpartition(".")
    target = getattr(importlib.import_module(module_name), attr)
    assert target is worker_states.apply_top_k_top_p


def test_registered_topk_topp_override_dispatches_from_sampling_states(monkeypatch):
    """Call the sampler the way the worker does after registration.

    ``SamplingStates.apply_top_k_top_p`` is the path that runs for top-p
    requests (and for target logits before speculative verification). With
    the override unreachable, this call lands in the sorting fallback and
    the fused NPU operator is never invoked.
    """
    import vllm.triton_utils.dispatcher as dispatcher
    import vllm.v1.worker.gpu.sample.states as worker_states

    calls = []

    def fake_npu_top_k_top_p(logits, k=None, p=None):
        calls.append((logits, k, p))
        return logits

    monkeypatch.setattr(topk_topp_impl_module, "_USE_NPU_TOP_K_TOP_P", True)
    monkeypatch.setattr(topk_topp_impl_module.torch_npu, "npu_top_k_top_p", fake_npu_top_k_top_p)

    module_name, _, attr = TOP_K_TOP_P_TARGET.rpartition(".")
    host = importlib.import_module(module_name)
    original = getattr(host, attr)
    dispatcher.register_kernels({TOP_K_TOP_P_TARGET: TRITON_KERNEL_OVERRIDES[TOP_K_TOP_P_TARGET]})
    replacement = getattr(host, attr)
    try:
        logits = torch.randn(2, 8)
        k = torch.tensor([2, 2])
        p = torch.full((2,), 0.9, dtype=logits.dtype)
        assert worker_states.apply_top_k_top_p(logits, k, p) is logits
        assert len(calls) == 1
        assert calls[0][1] is k and calls[0][2] is p
    finally:
        # Undo the dispatcher's defining-attribute swap and the identity
        # sweep over every module that imported the symbol.
        setattr(host, attr, original)
        dispatcher._rebind_impls([(replacement, original)])
        dispatcher._registry.pop(TOP_K_TOP_P_TARGET, None)


def _original_from_logits(dummy):
    return dummy


class Mount:
    """Class-mount fixture for the no-implicit-cls tripwire below.

    Must start uppercase: the dispatcher treats an uppercase-leading
    segment in a key's module part as a class name, so an underscore
    prefix would be misparsed as a submodule path and fail to import.
    """

    # Type-checkers only: the tripwire below installs a KernelOverride
    # here at runtime, and a bare annotation declares the shape without
    # creating a runtime attribute.
    from_logits: Any


def test_class_mount_receives_no_implicit_cls():
    """Fallback tripwire for the one class-mount override.

    KernelOverride is not a descriptor, so a class-mount override must not
    receive an implicit cls/class argument at call time. The wrapper is
    constructed directly rather than via register_kernels: the tripwire
    targets call-time binding semantics, while register_kernels' identity
    sweep is environment-sensitive (llvmlite's ffi.lib answers "__dict__"
    lookups with a non-dict wrapper, crashing the sweep whenever
    numba/llvmlite is loaded in the session). If this ever fails against
    the CI vLLM, keep ``SamplingMaskTensors.from_logits`` as the only
    manual assignment and migrate the remaining entries only.
    """
    from vllm.triton_utils.dispatcher import KernelOverride

    received = []

    def impl(*args):
        received.append(args)
        return args

    Mount.from_logits = KernelOverride(_original_from_logits, impl)
    Mount.from_logits(42)
    # Exactly the explicit argument: no implicit class/host argument.
    assert received == [(42,)]


def test_fla_ops_reexport_is_identity_sweepable():
    """The multi-hop FLA re-export must stay identity-sweepable.

    chunk_gated_delta_rule is the only multi-hop chain in the table: the
    ops package re-exports it from ops/chunk.py and the GDN layers
    from-import the package copy. The dispatcher's sweep rebinds holders
    by matching the original object's identity, so the package copy must
    be the very object the key's defining attribute holds; if upstream
    ever wraps or rebinds the package copy, the sweep silently misses it
    and the GDN layers keep the upstream kernel.

    Unregistered sessions (this suite) pin the sweepable precondition;
    registered sessions (the e2e conftest) additionally check the
    installed wrapper delegates to the NPU implementation. Invoking
    register_kernels here would repeat the environment-sensitive sweep
    that the class-mount test above avoids.
    """
    import vllm.third_party.flash_linear_attention.ops as fla_ops
    import vllm.third_party.flash_linear_attention.ops.chunk as chunk_mod
    from vllm.triton_utils.dispatcher import KernelOverride

    from vllm_ascend.ops.triton.fla.chunk import chunk_gated_delta_rule

    shared = chunk_mod.chunk_gated_delta_rule
    assert fla_ops.chunk_gated_delta_rule is shared
    if isinstance(shared, KernelOverride):
        assert shared.func is chunk_gated_delta_rule


_FLA_CHUNK_KEY = "vllm.third_party.flash_linear_attention.ops.chunk.chunk_gated_delta_rule"


def test_gdn_wrapper_checkpoint_params_mirror_and_refuse_loudly():
    """The pin-65ada0c40 checkpoint names mirror the original's contract.

    The original's public wrapper grew checkpoint_state and checkpoint_offsets
    for in-place per-chunk state export, so the impl must carry the names
    verbatim for the signature mirror. The plain-call export itself is not
    wired on NPU: a real request must fail loudly instead of silently
    dropping states, and the co-presence rule matches the original's own
    misuse error.
    """
    q = torch.zeros(1, 8, 2, 16, dtype=torch.bfloat16)
    k = torch.zeros(1, 8, 2, 16, dtype=torch.bfloat16)
    v = torch.zeros(1, 8, 2, 16, dtype=torch.bfloat16)
    g = torch.zeros(1, 8, 2, dtype=torch.bfloat16)
    beta = torch.ones(1, 8, 2, dtype=torch.bfloat16)
    buf = torch.zeros(1, 2, 16, 16, dtype=torch.float32)

    impl = TRITON_KERNEL_OVERRIDES[_FLA_CHUNK_KEY]
    with pytest.raises(ValueError, match="go together"):
        impl(q, k, v, g, beta, checkpoint_state=buf)
    with pytest.raises(NotImplementedError, match="checkpoint_state"):
        impl(
            q,
            k,
            v,
            g,
            beta,
            checkpoint_state=buf,
            checkpoint_offsets=torch.zeros(1, dtype=torch.int32),
        )


def _kernel_arg_names(kernel):
    """The dispatcher's own extraction, mirrored for the contract test."""
    names = getattr(kernel, "arg_names", None)
    if names is None:
        fn = getattr(kernel, "func", kernel)
        names = tuple(inspect.signature(fn).parameters)
    return tuple(names)


def _explicit_arg_names(kernel):
    """The extraction minus the ``**kwargs`` catch-all.

    The catch-all's own name is never a caller-side keyword, and the
    open names behind it cannot be enumerated statically; the impl
    covers those with its own ``**kwargs`` or by absorbing the known
    ones explicitly. A plain function yields its signature, so the
    VAR_KEYWORD kind filters any catch-all name; a registered
    override or Triton kernel only exposes plain names, so the
    conventional "kwargs" is skipped there.
    """
    if getattr(kernel, "arg_names", None) is None:
        fn = getattr(kernel, "func", kernel)
        params = inspect.signature(fn).parameters
        return tuple(n for n, p in params.items() if p.kind is not inspect.Parameter.VAR_KEYWORD)
    return tuple(n for n in kernel.arg_names if n != "kwargs")


@pytest.mark.parametrize("key", sorted(TRITON_KERNEL_OVERRIDES))
def test_impl_signature_mirrors_the_original(key):
    """The impl's parameter names and order must mirror the original's.

    The dispatcher forwards plain calls verbatim, so the impl's
    signature is a caller-facing contract, absolute with no exempted
    entries. Three checks, in order:

    1. Name coverage: every explicit parameter name of the original
       exists on the impl. Guards a rename or a drop: a keyword call
       that worked against the original raises TypeError here, or
       vanishes silently into an impl-side ``**kwargs``.
    2. Relative order: parameters common to both sides keep the
       original's order. Guards insertions and swaps: a keyword-only
       ``[grid]`` relaunch binds arguments by slot, so shifted values
       land in the wrong parameters.
    3. Impl-only optionality: an impl parameter the original lacks
       must carry a default. Guards required extras: upstream call
       sites never pass them and would fail.

    Triton-kernel impls expose names only (no default metadata), so
    check 3 covers plain callables. An impl-side ``**kwargs`` may
    absorb caller-only extras the original's own ``**kwargs`` also
    accepts; it must not paper over a missing original name.
    """
    host, attr, _ = _resolve(key)
    original_names = _explicit_arg_names(getattr(host, attr))
    impl = TRITON_KERNEL_OVERRIDES[key]
    impl_params = None
    if hasattr(impl, "arg_names"):
        # A Triton kernel has no **kwargs; every name is explicit.
        impl_explicit = _kernel_arg_names(impl)
    else:
        impl_params = inspect.signature(impl).parameters
        impl_explicit = tuple(n for n, p in impl_params.items() if p.kind is not inspect.Parameter.VAR_KEYWORD)
    # Check 1, name coverage: no original parameter may be renamed or
    # dropped on the impl.
    missing = [n for n in original_names if n not in impl_explicit]
    assert not missing, (
        f"{key!r}: impl lacks the original parameters {missing}; verbatim "
        "call sites pass them by name and an impl-side **kwargs would "
        "swallow them silently."
    )
    # Check 2, relative order: common parameters keep the original's
    # order so slot-bound [grid] relaunches land values correctly.
    common_original = [n for n in original_names if n in impl_explicit]
    common_impl = [n for n in impl_explicit if n in original_names]
    assert common_original == common_impl, (
        f"{key!r}: common parameters changed relative order "
        f"(original: {common_original}, impl: {common_impl}); a "
        "keyword-only [grid] relaunch would bind them to wrong slots."
    )
    # Check 3, impl-only optionality: an impl-only parameter must carry
    # a default; upstream call sites never pass it.
    if impl_params is not None:
        extra_required = [
            n
            for n, p in impl_params.items()
            if p.kind is not inspect.Parameter.VAR_KEYWORD
            and n not in original_names
            and p.default is inspect.Parameter.empty
        ]
        assert not extra_required, (
            f"{key!r}: impl-only parameters {extra_required} lack defaults; upstream call sites would fail on them."
        )


# ---- vllm.v1.worker.gpu.structured_outputs._apply_grammar_bitmask_kernel ----
_GRAMMAR_BITMASK_KEY = "vllm.v1.worker.gpu.structured_outputs._apply_grammar_bitmask_kernel"


@pytest.mark.parametrize("pass_block_size", [False, True])
def test_apply_grammar_bitmask_override_dispatcher_call_shape(pass_block_size, monkeypatch):
    """Verify KernelOverride forwards MRV2 positional + keyword launches cleanly.

    Upstream vLLM may omit ``BLOCK_SIZE`` when injecting it via
    ``@triton.heuristics``, which ``KernelOverride`` bypasses. The adapter must
    default ``BLOCK_SIZE`` to ``8192``, keep explicit values, skip empty grids,
    and avoid passing a ``NUM_PROGRAMS`` constexpr into the Triton kernel.
    """
    from vllm.triton_utils.dispatcher import KernelOverride

    import vllm_ascend.ops.triton.apply_grammar_bitmask as grammar_mod

    launches: list[tuple[tuple[int, ...], tuple[Any, ...], dict[str, Any]]] = []

    class _FakeKernel:
        arg_names = grammar_mod._apply_grammar_bitmask_kernel_impl.arg_names

        def __getitem__(self, grid):
            def _launch(*args, **kwargs):
                launches.append((grid, args, kwargs))
                return None

            return _launch

    monkeypatch.setattr(grammar_mod, "init_device_properties_triton", lambda: None)
    monkeypatch.setattr(grammar_mod, "get_vectorcore_num", lambda: 48)
    monkeypatch.setattr(grammar_mod._APPLY_GRAMMAR_BITMASK_KERNEL, "kernel", _FakeKernel())

    host, attr, _ = _resolve(_GRAMMAR_BITMASK_KEY)
    override = KernelOverride(getattr(host, attr), TRITON_KERNEL_OVERRIDES[_GRAMMAR_BITMASK_KEY])

    vocab_size = 151936
    bitmask_words = (vocab_size + 31) // 32
    logits = torch.zeros((4, vocab_size), dtype=torch.bfloat16)
    logits_indices = torch.arange(2, dtype=torch.int32)
    cu_num_logits = torch.tensor([0, 2, 4], dtype=torch.int32)
    bitmask = torch.full((2, bitmask_words), -1, dtype=torch.int32)

    grid = lambda meta: (bitmask.shape[0], (vocab_size + meta["BLOCK_SIZE"] - 1) // meta["BLOCK_SIZE"])
    kwargs: dict[str, Any] = {"MASK_STRIDE": 4}
    if pass_block_size:
        kwargs["BLOCK_SIZE"] = 4096

    result = override[grid](
        logits,
        logits.stride(0),
        logits_indices,
        cu_num_logits,
        bitmask,
        bitmask.stride(0),
        vocab_size,
        **kwargs,
    )
    assert result is None
    assert len(launches) == 1
    launch_grid, launch_args, launch_kwargs = launches[0]
    expected_block = 4096 if pass_block_size else 8192
    expected_blocks = (vocab_size + expected_block - 1) // expected_block
    expected_tasks = 2 * expected_blocks
    assert launch_args == ()
    assert launch_grid == (min(48, expected_tasks),)
    assert launch_kwargs["total_tasks"] == expected_tasks
    assert "NUM_PROGRAMS" not in launch_kwargs
    assert launch_kwargs["NUM_VOCAB_BLOCKS"] == expected_blocks
    assert launch_kwargs["MASK_STRIDE"] == 4
    assert launch_kwargs["BLOCK_SIZE"] == expected_block
    assert launch_kwargs["multibuffer"] is False

    # Empty bitmask must be a no-op (no coreDim=0 launch or device init on NPU).
    def _fail_init():
        raise AssertionError("init must not run for empty bitmask")

    monkeypatch.setattr(grammar_mod, "init_device_properties_triton", _fail_init)
    empty_bitmask = torch.empty((0, bitmask_words), dtype=torch.int32)
    assert (
        override[grid](
            logits,
            logits.stride(0),
            logits_indices[:0],
            cu_num_logits,
            empty_bitmask,
            empty_bitmask.stride(0),
            vocab_size,
            **kwargs,
        )
        is None
    )
    assert len(launches) == 1

    # Keep the default BLOCK_SIZE aligned with upstream's heuristic when present.
    orig_kernel = getattr(host, attr)
    heuristics = getattr(orig_kernel, "values", None)
    if isinstance(heuristics, dict) and "BLOCK_SIZE" in heuristics:
        default_block = inspect.signature(grammar_mod.apply_grammar_bitmask_npu).parameters["BLOCK_SIZE"].default
        assert heuristics["BLOCK_SIZE"]({}) == default_block
