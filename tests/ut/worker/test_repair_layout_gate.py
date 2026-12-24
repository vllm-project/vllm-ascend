# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

"""NPUModelRunner._check_repair_kv_layout_capability gates the repair policy.

Under kv_load_failure_policy='repair' the gate runs fail-closed checks at
engine init. On a vLLM build carrying the repair view-binding contract the
bound views decide: this runner's own _repair_view_binding (the per-K/V token
axis of the resolved layout's family, and the block size) is validated against
the fence layer's actual views through the SAME executor API the repair-time
fence uses. That admits the head-major (LBHNC/HND) and token-major (LBNHC/NHD)
layouts alike, and refuses a layout without a per-K/V convention or views that
contradict the binding. Where no binding contract exists (a vLLM build whose
repair executor predates it, or that carries none at all) the explicit
head-major-only refusal stays. A repair stack exposing NEITHER API is a LOUD
warning, never a silent pass -- a missing helper must never turn into
successful admission.

The layout is read from the CacheConfig and compared by its canonical name, so
the legacy NHD/HND aliases behave exactly like LBNHC/LBHNC; only a config whose
layout is not resolved yet falls back to VLLM_KV_CACHE_LAYOUT.

The gate locates the layer through the repair executor's
find_repair_fence_layer (imported from vllm.v1.worker.gpu.repair_executor
behind the same ImportError guard), which accepts the model zoo's
decoder-stack names (model.layers, transformer.encoder.layers,
transformer.h, transformer.blocks, and the language_model multimodal
wrappers) instead of assuming model.model.layers, and refuses clearly when
no decoder layer with the fence's self_attn.attn seam exists.

Stock vLLM CI images carry no repair executor, so the executor module is
injected as a fake exposing the binding-contract API (and, for the
no-contract tests, only the old shape-based derivation). The fake mirrors the
real contract's 4D token-axis rule; the real shape AND stride contract, real
config parsing and the repair dispatch are exercised against the linked vLLM
repair stack by test_repair_feature_on_core_stack.py.
"""

import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch
from vllm.config.cache import CacheConfig

from vllm_ascend.worker.v2.model_runner import NPUModelRunner

_BLOCK_SIZE = 128
_NUM_BLOCKS = 6
# Kept apart from the block size, so a view of the wrong layout family can
# never satisfy the binding's token-axis rule by coincidence.
_KV_HEADS = 4
_HEAD_DIM = 8
_REPAIR_EXECUTOR = "vllm.v1.worker.gpu.repair_executor"
# Canonical names and their legacy vLLM aliases, by layout family.
_HEAD_MAJOR_LAYOUTS = ("LBHNC", "HND")
_TOKEN_MAJOR_LAYOUTS = ("LBNHC", "NHD")
# The container walk mirrors vllm.v1.worker.gpu.repair_executor
# (find_repair_fence_layer); see _mirror_find_repair_fence_layer below.
_CONTAINERS = (
    ("model", "layers"),
    ("transformer", "encoder", "layers"),
    ("transformer", "h"),
    ("transformer", "blocks"),
    ("language_model", "model", "layers"),
    ("language_model", "transformer", "encoder", "layers"),
    ("layers",),
)


class _FakeAttn:
    """The fence seam plus a bound per-K/V view pair (flat form)."""

    def __init__(self):
        self.kv_cache = [
            torch.zeros(4, _BLOCK_SIZE),
            torch.zeros(4, _BLOCK_SIZE),
        ]


class _FakeDecoderLayer:
    """Carries the repair fence's cache seam: self_attn.attn."""

    def __init__(self, attn=None):
        self.self_attn = SimpleNamespace(attn=attn if attn is not None else _FakeAttn())


def _per_kv_views(token_axis):
    """Per-K/V views of one layout family, K and V sliced from a [2, ...]
    stack the way the Ascend backend binds them: head-major
    [num_blocks, num_kv_heads, block_size, head_dim] (token axis 2) or
    token-major [num_blocks, block_size, num_kv_heads, head_dim] (token axis 1)."""
    inner = [_KV_HEADS, _BLOCK_SIZE, _HEAD_DIM] if token_axis == 2 else [_BLOCK_SIZE, _KV_HEADS, _HEAD_DIM]
    stack = torch.zeros(2, _NUM_BLOCKS, *inner)
    return [stack[0], stack[1]]


def _stack(layers):
    return SimpleNamespace(layers=layers)


def _model(token_axis):
    """A model whose fence layer binds per-K/V views of one layout family."""
    return SimpleNamespace(model=_stack([_FakeDecoderLayer(SimpleNamespace(kv_cache=_per_kv_views(token_axis)))]))


def _make_runner(
    model=None, policy="repair", block_size=_BLOCK_SIZE, kv_cache_layout="LBNHC", cudagraph_mode=None
) -> NPUModelRunner:
    runner = object.__new__(NPUModelRunner)
    kv = None if policy is None else SimpleNamespace(kv_load_failure_policy=policy)
    config = {
        "kv_transfer_config": kv,
        "cache_config": SimpleNamespace(block_size=block_size, kv_cache_layout=kv_cache_layout),
    }
    if cudagraph_mode is not None:
        config["compilation_config"] = SimpleNamespace(cudagraph_mode=cudagraph_mode)
    runner.vllm_config = SimpleNamespace(**config)
    # _repair_view_binding reads the runner's resolved kv cache config
    # (the gate runs at the end of initialize_kv_cache).
    runner.kv_cache_config = SimpleNamespace(kv_cache_groups=[SimpleNamespace(block_size=block_size)])
    if model is None:
        model = SimpleNamespace(model=_stack([_FakeDecoderLayer()]))
    runner.model = model
    return runner


def _pin_env_layout(monkeypatch, layout):
    """Pin vllm.envs' VLLM_KV_CACHE_LAYOUT for the rest of the test (None: unset).

    vllm.envs serves the variable lazily through the module's __getattr__,
    which another test of the full suite may have replaced with a plain module
    attribute (tests/ut/attention/test_minimax_fa3.py). Pinning the module
    attribute itself covers both, and monkeypatch restores whichever was there.
    """
    from vllm import envs as envs_vllm

    monkeypatch.setattr(envs_vllm, "VLLM_KV_CACHE_LAYOUT", layout, raising=False)


def _mirror_find_repair_fence_layer(model):
    """Mirrors Core's find_repair_fence_layer for stock vLLM CI images,
    which carry no repair executor to import: same containers in the same
    order, same self_attn.attn seam check, same return shapes."""
    for path in _CONTAINERS:
        node = model
        for attr in path:
            node = getattr(node, attr, None)
            if node is None:
                break
        if not node:
            continue
        for layer in node:
            if getattr(getattr(layer, "self_attn", None), "attn", None) is not None:
                return layer, ".".join(path)
    return None, _CONTAINERS


def _core_fence_resolver():
    """The resolver the gate imports in production: the real Core function
    when the repair stack is installed (the hm vLLM builds the gate
    targets), and the mirror above on stock vLLM images."""
    try:
        from vllm.v1.worker.gpu.repair_executor import (  # type: ignore[import-not-found]
            find_repair_fence_layer,
        )
    except ImportError:
        return _mirror_find_repair_fence_layer
    return find_repair_fence_layer


def _binding(block_size=_BLOCK_SIZE, token_axis=2, layout_name="LBHNC"):
    return SimpleNamespace(
        kind="per_kv",
        block_size=block_size,
        token_axis=token_axis,
        blocks_axis=0,
        layout_name=layout_name,
    )


def _inject_repair_executor(monkeypatch, derived=None, geometry_raises=None):
    """The binding-contract executor module (the API the gate prefers).

    With `derived`/`geometry_raises` the module ALSO exposes the legacy
    shape-based derivation (see _inject_legacy_repair_executor for a vLLM
    base without the binding contract).
    """
    module = ModuleType("repair_executor")
    module.find_repair_fence_layer = _core_fence_resolver()  # type: ignore[attr-defined]
    module.per_kv_repair_binding = (  # type: ignore[attr-defined]
        lambda block_size, token_axis, layout_name=None: _binding(block_size, token_axis, layout_name)
    )

    def _views(layer):
        cache = layer.self_attn.attn.kv_cache
        return list(cache) if isinstance(cache, (list, tuple)) else [cache]

    module._repair_cache_views = _views  # type: ignore[attr-defined]

    def _geometry(binding, views):
        # Mirror the real contract's headline refusals: the binding's block
        # size must be available, and a 4D view must carry it on the bound
        # token axis. (The real contract verifies the strides as well.)
        if binding.block_size is None or binding.block_size <= 0:
            raise ValueError("binding's block size is not available")
        if geometry_raises is not None:
            raise geometry_raises
        for view in views:
            if view.dim() == 4 and view.shape[binding.token_axis] != binding.block_size:
                raise ValueError(
                    f"the bound per-K/V 4D view shape {tuple(view.shape)} does not carry the binding's "
                    f"block size {binding.block_size} on the bound token axis (dim {binding.token_axis})"
                )
        return SimpleNamespace(
            block_size=binding.block_size,
            token_axis=binding.token_axis,
            is_core_shared=False,
        )

    module._repair_geometry_from_binding = _geometry  # type: ignore[attr-defined]
    module._verify_repair_layer_geometry = lambda layer, geo, binding: None  # type: ignore[attr-defined]
    if geometry_raises is not None:

        def _legacy_block_size(layer):
            raise geometry_raises

        module._repair_block_size = _legacy_block_size  # type: ignore[attr-defined]
    elif derived is not None:
        module._repair_block_size = lambda layer: derived  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, _REPAIR_EXECUTOR, module)
    return module


def _inject_legacy_repair_executor(monkeypatch, derived):
    """A vLLM base without the binding contract: the module keeps only the old
    shape-based derivation (delete the binding-contract attrs to force the
    reverse pair)."""
    module = _inject_repair_executor(monkeypatch, derived=derived)
    for name in (
        "_repair_cache_views",
        "_repair_geometry_from_binding",
        "_verify_repair_layer_geometry",
        "per_kv_repair_binding",
    ):
        delattr(module, name)
    return module


def test_gate_skipped_without_kv_transfer_config(monkeypatch):
    """A missing kv_transfer_config cannot select the repair policy."""
    _inject_repair_executor(monkeypatch)
    _make_runner(policy=None)._check_repair_kv_layout_capability()


def test_gate_skipped_for_fail_and_recompute(monkeypatch):
    """'fail' and 'recompute' keep booting without consulting the fence."""
    _inject_repair_executor(monkeypatch, geometry_raises=AssertionError("must not be consulted"))
    for policy in ("fail", "recompute"):
        _make_runner(policy=policy)._check_repair_kv_layout_capability()


@pytest.mark.parametrize("kv_cache_layout", _TOKEN_MAJOR_LAYOUTS)
def test_gate_admits_token_major_layout_through_binding_contract(monkeypatch, kv_cache_layout):
    """The token-major (LBNHC, alias NHD) layout is admitted when the binding
    contract accepts the layer's token-major views; the binding handed to the
    contract declares the canonical layout and its dim-1 token axis."""
    module = _inject_repair_executor(monkeypatch)
    geometry_from_binding = module._repair_geometry_from_binding
    seen = []

    def recording_geometry(binding, views):
        seen.append(binding)
        return geometry_from_binding(binding, views)

    module._repair_geometry_from_binding = recording_geometry
    runner = _make_runner(model=_model(token_axis=1), kv_cache_layout=kv_cache_layout)

    runner._check_repair_kv_layout_capability()

    expected = _binding(_BLOCK_SIZE, 1, "LBNHC")
    assert seen == [expected]
    assert NPUModelRunner._repair_view_binding(runner) == expected


@pytest.mark.parametrize("kv_cache_layout", _HEAD_MAJOR_LAYOUTS)
def test_gate_refuses_head_major_layout_before_views(monkeypatch, kv_cache_layout):
    """Base release: head-major LBHNC/HND is refused at init without
    consulting buffer geometry, because the head-major attention read (#22649)
    and its FULL-graph guard (#23065) are not integrated. Valid geometry alone
    must never be treated as proof of a valid attention path."""
    _inject_repair_executor(monkeypatch, geometry_raises=AssertionError("geometry must not be consulted"))
    runner = _make_runner(model=_model(token_axis=2), kv_cache_layout=kv_cache_layout)

    with pytest.raises(RuntimeError, match="head-major KV cache layout") as excinfo:
        runner._check_repair_kv_layout_capability()

    message = str(excinfo.value)
    assert "#22649" in message and "#23065" in message
    assert "geometry must not be consulted" not in message
    with pytest.raises(ValueError, match="head-major KV cache layout"):
        NPUModelRunner._repair_view_binding(runner)


def test_gate_passes_on_token_major_binding_contract(monkeypatch):
    """The per-K/V binding contract validates the token-major views against
    the fence layer's views: the gate passes for the base-release layout."""
    _inject_repair_executor(monkeypatch)
    _make_runner(model=_model(token_axis=1))._check_repair_kv_layout_capability()


@pytest.mark.parametrize("kv_cache_layout", _TOKEN_MAJOR_LAYOUTS)
def test_gate_refuses_binding_view_contradiction(monkeypatch, kv_cache_layout):
    """A fence layer whose bound views contradict the token-major binding
    fails the init gate with the same guidance as the repair-time fence."""
    _inject_repair_executor(
        monkeypatch,
        geometry_raises=ValueError("the views contradict the per-K/V binding contract"),
    )
    with pytest.raises(RuntimeError, match="supports the token-major") as excinfo:
        _make_runner(model=_model(token_axis=1), kv_cache_layout=kv_cache_layout)._check_repair_kv_layout_capability()
    assert "views contradict the per-K/V binding contract" in str(excinfo.value)
    assert "VLLM_KV_CACHE_LAYOUT=NHD or LBNHC" in str(excinfo.value)


@pytest.mark.parametrize("bound_layout", _TOKEN_MAJOR_LAYOUTS)
def test_gate_refuses_views_of_the_other_layout_family(monkeypatch, bound_layout):
    """The runner declares the token-major family, the fence layer bound
    head-major views: the shape on the bound token axis contradicts the
    binding and the init gate refuses."""
    _inject_repair_executor(monkeypatch)
    bound_axis = 1
    runner = _make_runner(model=_model(token_axis=2), kv_cache_layout=bound_layout)

    with pytest.raises(RuntimeError, match="repair-fence compatible") as excinfo:
        runner._check_repair_kv_layout_capability()

    assert f"block size {_BLOCK_SIZE} on the bound token axis (dim {bound_axis})" in str(excinfo.value)


@pytest.mark.parametrize("kv_cache_layout", _TOKEN_MAJOR_LAYOUTS)
def test_gate_refuses_token_major_views_with_another_block_size(monkeypatch, kv_cache_layout):
    """Token-major views whose token axis carries another block size than
    the KV cache spec contradict the binding and are refused."""
    _inject_repair_executor(monkeypatch)
    stack = torch.zeros(2, _NUM_BLOCKS, 64, _KV_HEADS, _HEAD_DIM)
    model = SimpleNamespace(model=_stack([_FakeDecoderLayer(SimpleNamespace(kv_cache=[stack[0], stack[1]]))]))

    with pytest.raises(RuntimeError, match="repair-fence compatible") as excinfo:
        _make_runner(model=model, kv_cache_layout=kv_cache_layout)._check_repair_kv_layout_capability()
    assert f"block size {_BLOCK_SIZE} on the bound token axis (dim 1)" in str(excinfo.value)


@pytest.mark.parametrize("kv_cache_layout", ["BLHNC", "LHBNC", "BLNHC", "BHLNC"])
def test_gate_refuses_layouts_without_a_per_kv_view_convention(monkeypatch, kv_cache_layout):
    """Only the head-major LBHNC/HND and token-major LBNHC/NHD families have
    a per-K/V view convention here. Any other layout has no truthful binding,
    so the gate refuses it before any view is consulted."""
    _inject_repair_executor(monkeypatch, geometry_raises=AssertionError("the views must not be consulted"))
    runner = _make_runner(model=_model(token_axis=1), kv_cache_layout=kv_cache_layout)

    with pytest.raises(RuntimeError, match="no per-K/V") as excinfo:
        runner._check_repair_kv_layout_capability()

    assert f"the KV cache layout '{kv_cache_layout}' has no per-K/V" in str(excinfo.value)
    assert "must not be consulted" not in str(excinfo.value)


def test_gate_names_the_blhnc_refusal_as_a_validation_restriction(monkeypatch):
    """BLHNC is refused because its storage family depends on the attention
    backend, not because repair under it was shown to fail: the message says so
    and makes no crash claim."""
    _inject_repair_executor(monkeypatch, geometry_raises=AssertionError("the views must not be consulted"))
    runner = _make_runner(model=_model(token_axis=1), kv_cache_layout="BLHNC")

    with pytest.raises(RuntimeError, match="no per-K/V") as excinfo:
        runner._check_repair_kv_layout_capability()

    message = str(excinfo.value)
    assert "the KV cache layout 'BLHNC' has no per-K/V view convention on Ascend" in message
    assert "its storage family depends on the attention backend" in message
    assert "This is a validation restriction, not a demonstrated repair failure" in message
    for crash_claim in ("507011", "561002", "EZ0037", "crash"):
        assert crash_claim not in message

    # The explanation is BLHNC's own: another name without a convention gets the plain refusal.
    other = _make_runner(model=_model(token_axis=1), kv_cache_layout="BHLNC")
    with pytest.raises(RuntimeError, match="no per-K/V") as excinfo:
        other._check_repair_kv_layout_capability()
    assert "the KV cache layout 'BHLNC' has no per-K/V repair view convention on Ascend; only the token-major" in str(
        excinfo.value
    )
    assert "validation restriction" not in str(excinfo.value)


def test_gate_refuses_an_unresolved_layout(monkeypatch):
    """Neither the CacheConfig nor the environment names a layout: there is
    no binding to verify, so the gate refuses instead of guessing."""
    _inject_repair_executor(monkeypatch)
    _pin_env_layout(monkeypatch, None)

    with pytest.raises(RuntimeError, match="unresolved KV cache layout") as excinfo:
        _make_runner(model=_model(token_axis=1), kv_cache_layout=None)._check_repair_kv_layout_capability()
    assert "no per-K/V repair view convention on Ascend" in str(excinfo.value)


@pytest.mark.parametrize(
    "env_layout,token_axis,canonical",
    [
        ("NHD", 1, "LBNHC"),
        ("LBNHC", 1, "LBNHC"),
    ],
)
def test_gate_admits_unresolved_layout_from_the_env_request(monkeypatch, env_layout, token_axis, canonical):
    """Pre-resolution (direct worker construction) the token-major gate
    falls back to the VLLM_KV_CACHE_LAYOUT request and canonicalizes it: the
    alias and the canonical name bind the same views the same way."""
    _inject_repair_executor(monkeypatch)
    _pin_env_layout(monkeypatch, env_layout)
    runner = _make_runner(model=_model(token_axis=token_axis), kv_cache_layout=None)

    runner._check_repair_kv_layout_capability()

    assert NPUModelRunner._repair_view_binding(runner) == _binding(_BLOCK_SIZE, token_axis, canonical)


@pytest.mark.parametrize("env_layout", _HEAD_MAJOR_LAYOUTS)
def test_gate_refuses_head_major_layout_from_the_env_request(monkeypatch, env_layout):
    _inject_repair_executor(monkeypatch, geometry_raises=AssertionError("geometry must not be consulted"))
    _pin_env_layout(monkeypatch, env_layout)
    with pytest.raises(RuntimeError, match="head-major KV cache layout"):
        _make_runner(model=_model(token_axis=2), kv_cache_layout=None)._check_repair_kv_layout_capability()


def test_gate_reads_the_canonical_layout_through_the_cache_config(monkeypatch):
    """With a real CacheConfig the layout and its canonical name come from
    Core's own accessor: an NHD request recorded on the config binds the
    token-major convention under the canonical LBNHC name."""
    _inject_repair_executor(monkeypatch)
    _pin_env_layout(monkeypatch, "HND")  # a stale environment request must not win
    cache_config = CacheConfig(block_size=_BLOCK_SIZE)
    cache_config.kv_cache_layout = "NHD"
    runner = _make_runner(model=_model(token_axis=1))
    runner.vllm_config.cache_config = cache_config

    runner._check_repair_kv_layout_capability()

    assert NPUModelRunner._repair_view_binding(runner) == _binding(_BLOCK_SIZE, 1, "LBNHC")


def test_gate_refuses_when_repair_executor_absent(monkeypatch):
    """A repair policy without the linked Core repair stack must fail closed
    at init, never silently skip the layout/binding verification."""
    monkeypatch.setitem(sys.modules, _REPAIR_EXECUTOR, None)
    with pytest.raises(RuntimeError, match="repair view-binding contract"):
        _make_runner(model=_model(token_axis=1))._check_repair_kv_layout_capability()


@pytest.mark.parametrize("kv_cache_layout,env_layout", [("LBNHC", None), ("NHD", None), (None, "LBNHC"), (None, "NHD")])
def test_gate_refuses_token_major_when_repair_executor_absent(monkeypatch, kv_cache_layout, env_layout):
    """Without the linked repair executor/binding contract nothing can
    validate a token-major binding, so the repair policy fails closed."""
    monkeypatch.setitem(sys.modules, _REPAIR_EXECUTOR, None)
    _pin_env_layout(monkeypatch, env_layout)

    with pytest.raises(RuntimeError, match="repair view-binding contract"):
        _make_runner(model=_model(token_axis=1), kv_cache_layout=kv_cache_layout)._check_repair_kv_layout_capability()


def test_gate_without_binding_contract_refuses_legacy_derivation(monkeypatch):
    """A Core build without the repair view-binding contract cannot verify
    token-major views; the repair policy fails closed rather than falling
    back to a shape-only legacy derivation."""
    module = _inject_legacy_repair_executor(monkeypatch, derived=_BLOCK_SIZE)
    module._repair_block_size = lambda layer: pytest.fail("legacy derivation must not be consulted")  # type: ignore[attr-defined]
    with pytest.raises(RuntimeError, match="repair view-binding contract"):
        _make_runner(model=_model(token_axis=1))._check_repair_kv_layout_capability()


@pytest.mark.parametrize("kv_cache_layout,env_layout", [("LBNHC", None), ("NHD", None), (None, "LBNHC"), (None, "NHD")])
def test_gate_without_binding_contract_refuses_token_major_layout(monkeypatch, kv_cache_layout, env_layout):
    """A repair executor that predates the binding contract can neither
    validate a token-major binding here nor fence it at repair time, so the
    repair policy fails closed by canonical name and alias, from the
    CacheConfig and from the environment request."""
    module = _inject_legacy_repair_executor(monkeypatch, derived=_BLOCK_SIZE)
    module._repair_block_size = lambda layer: pytest.fail("legacy derivation must not be consulted")  # type: ignore[attr-defined]
    _pin_env_layout(monkeypatch, env_layout)

    with pytest.raises(RuntimeError, match="repair view-binding contract"):
        _make_runner(model=_model(token_axis=1), kv_cache_layout=kv_cache_layout)._check_repair_kv_layout_capability()


def test_gate_refuses_when_neither_api_exists(monkeypatch):
    """A repair executor with neither the binding contract nor the legacy
    derivation must fail closed, never silently pass the check."""
    module = ModuleType("repair_executor")
    module.find_repair_fence_layer = _core_fence_resolver()  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, _REPAIR_EXECUTOR, module)
    with pytest.raises(RuntimeError, match="repair view-binding contract"):
        _make_runner(model=_model(token_axis=1))._check_repair_kv_layout_capability()


def test_gate_admits_qualified_cudagraph_modes(monkeypatch):
    from vllm.config.compilation import CUDAGraphMode

    _inject_repair_executor(monkeypatch)
    for mode in (CUDAGraphMode.NONE, CUDAGraphMode.FULL):
        _make_runner(
            model=_model(token_axis=1), kv_cache_layout="LBNHC", cudagraph_mode=mode
        )._check_repair_kv_layout_capability()


@pytest.mark.parametrize("mode_name", ["PIECEWISE", "FULL_DECODE_ONLY", "FULL_AND_PIECEWISE"])
def test_gate_refuses_unqualified_cudagraph_modes(monkeypatch, mode_name):
    from vllm.config.compilation import CUDAGraphMode

    mode = getattr(CUDAGraphMode, mode_name, None)
    if mode is None:
        pytest.skip(f"CUDAGraphMode.{mode_name} is absent from this Core build")
    _inject_repair_executor(monkeypatch, geometry_raises=AssertionError("views must not be consulted"))
    with pytest.raises(RuntimeError, match="cudagraph_mode="):
        _make_runner(
            model=_model(token_axis=1), kv_cache_layout="LBNHC", cudagraph_mode=mode
        )._check_repair_kv_layout_capability()


@pytest.mark.parametrize(
    "model,expected_path",
    [
        (SimpleNamespace(model=_stack([_FakeDecoderLayer()])), "model.layers"),
        (
            SimpleNamespace(transformer=SimpleNamespace(encoder=_stack([_FakeDecoderLayer()]))),
            "transformer.encoder.layers",
        ),
        (
            SimpleNamespace(transformer=SimpleNamespace(h=[_FakeDecoderLayer()])),
            "transformer.h",
        ),
        (
            SimpleNamespace(transformer=SimpleNamespace(blocks=[_FakeDecoderLayer()])),
            "transformer.blocks",
        ),
        (
            SimpleNamespace(language_model=SimpleNamespace(model=_stack([_FakeDecoderLayer()]))),
            "language_model.model.layers",
        ),
    ],
)
def test_discovery_accepts_the_model_zoo_container_names(monkeypatch, model, expected_path):
    """The fence layer is found across decoder-stack naming conventions."""
    _inject_repair_executor(monkeypatch, geometry_raises=ValueError("boom"))
    with pytest.raises(RuntimeError) as excinfo:
        _make_runner(model=model)._check_repair_kv_layout_capability()
    assert expected_path in str(excinfo.value)


def test_discovery_skips_stacks_without_the_fence_seam(monkeypatch):
    """Entries without the self_attn.attn seam are never chosen, in any stack."""
    _inject_repair_executor(monkeypatch)
    model = SimpleNamespace(
        transformer=SimpleNamespace(h=[SimpleNamespace(self_attn=SimpleNamespace(attn=None))]),
        model=_stack([_FakeDecoderLayer()]),
    )
    _make_runner(model=model)._check_repair_kv_layout_capability()


@pytest.mark.parametrize("kv_cache_layout", _TOKEN_MAJOR_LAYOUTS)
def test_discovery_refuses_when_no_decoder_layer_exists(monkeypatch, kv_cache_layout):
    """No seam anywhere: a clear, actionable refusal - never a wrong block size."""
    _inject_repair_executor(monkeypatch)
    with pytest.raises(RuntimeError, match="self_attn") as excinfo:
        _make_runner(
            model=SimpleNamespace(transformer=SimpleNamespace(encoder=_stack([]))), kv_cache_layout=kv_cache_layout
        )._check_repair_kv_layout_capability()
    assert "unsupported" in str(excinfo.value)
    assert "'fail' or 'recompute'" in str(excinfo.value)


def test_gate_head_major_refusal_precedes_layer_discovery(monkeypatch):
    """Scope refusal happens before the model is searched for a fence layer;
    a head-major request with no decoder layer still names the unsupported
    layout rather than a missing seam."""
    _inject_repair_executor(monkeypatch, geometry_raises=AssertionError("must not be consulted"))
    runner = _make_runner(
        model=SimpleNamespace(transformer=SimpleNamespace(encoder=_stack([]))),
        kv_cache_layout="HND",
    )
    with pytest.raises(RuntimeError, match="head-major KV cache layout") as excinfo:
        runner._check_repair_kv_layout_capability()
    assert "self_attn" not in str(excinfo.value)


def test_gate_refuses_head_major_even_without_binding_contract(monkeypatch):
    """The head-major refusal is policy-level and does not depend on the
    Core binding helper being present."""
    _inject_legacy_repair_executor(monkeypatch, derived=_BLOCK_SIZE)
    runner = _make_runner(model=_model(token_axis=2), kv_cache_layout="LBHNC")
    with pytest.raises(RuntimeError, match="head-major KV cache layout"):
        runner._check_repair_kv_layout_capability()


def test_gate_refuses_unqualified_graph_mode_before_view_validation(monkeypatch):
    """An unqualified cudagraph mode is refused before a view binding is
    consulted, so an unsupported graph path cannot pass on geometry."""
    from vllm.config.compilation import CUDAGraphMode

    mode = getattr(CUDAGraphMode, "PIECEWISE", None)
    if mode is None:
        pytest.skip("CUDAGraphMode.PIECEWISE is absent from this Core build")
    _inject_repair_executor(monkeypatch, geometry_raises=AssertionError("must not be consulted"))
    runner = _make_runner(model=_model(token_axis=1), kv_cache_layout="LBNHC", cudagraph_mode=mode)
    with pytest.raises(RuntimeError, match="cudagraph_mode="):
        runner._check_repair_kv_layout_capability()
