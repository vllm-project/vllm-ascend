# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

"""kv_load_failure_policy='repair' against the linked vLLM repair stack.

test_repair_layout_gate.py injects a stand-in repair-executor module,
because the pinned vLLM commits (the verified main pin and the release
tag) carry no repair executor. A stand-in can only check the guard logic.
This module runs only when the vLLM on sys.path carries the real stack
(vllm-project/vllm#68377 and its prerequisites) and proves what the
stand-in cannot: a supported repair configuration -- the head-major
(LBHNC/HND) or the token-major (LBNHC/NHD) KV cache layout -- survives real
config parsing and the Ascend platform validation, passes this runner's
init-time gate through the real Core resolver and geometry contract, and a
repair-only step is dispatched to the real executor with the binding this
runner supplies; views that contradict the binding by shape or by strides
are refused by the real contract. On a vLLM without the stack every test here
is skipped.
"""

import inspect
import logging
import os
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest
import torch
from vllm.config.kv_transfer import KVTransferConfig
from vllm.engine.arg_utils import EngineArgs
from vllm.forward_context import get_forward_context, set_forward_context
from vllm.v1.attention.backends.cpu_attn import CPUAttentionMetadata
from vllm.v1.core.sched.output import CachedRequestData, SchedulerOutput
from vllm.v1.worker.gpu.model_runner import GPUModelRunner

from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.ascend_store_connector import AscendStoreConnector
from vllm_ascend.worker.v2.model_runner import NPUModelRunner

_REPAIR_EXECUTOR = pytest.importorskip(
    "vllm.v1.worker.gpu.repair_executor",
    reason="the linked vLLM carries no repair executor stack (vllm-project/vllm#68377)",
)


@pytest.fixture(autouse=True)
def _no_dangling_ascend_file_handlers():
    """Drop Ascend file handlers whose directory no longer exists.

    An earlier test of the full suite (tests/ut/test_logger.py) leaves its
    RotatingAscendFileHandler on the vllm_ascend logger after the
    TemporaryDirectory is gone. Real config parsing logs through that handler
    and fails on the missing file, and the log level it raises then exposes
    later tests to the same handler. Such a handler can never write again, so
    it is removed, not restored.
    """
    for name in ("vllm", "vllm_ascend"):
        logger = logging.getLogger(name)
        for handler in list(logger.handlers):
            if isinstance(handler, logging.FileHandler) and not os.path.isdir(os.path.dirname(handler.baseFilename)):
                logger.removeHandler(handler)


# The supported Ascend repair configuration for the base release: the repair
# policy on the token-major KV cache family (LBNHC, alias NHD), a 128-token
# block, and no scheduling mode that forks Scheduler.schedule(). Head-major
# LBHNC/HND is refused at init because the head-major attention read (#22649)
# and its FULL-graph guard (#23065) are not integrated.
_MODEL = "facebook/opt-125m"
_LAYOUT_ENV = "LBNHC"
_REPAIRED_LAYOUTS = {
    "NHD": ("LBNHC", 1),
    "LBNHC": ("LBNHC", 1),
}
_HEAD_MAJOR_LAYOUTS = ("HND", "LBHNC")
_TOKEN_AXES = {canonical: axis for canonical, axis in _REPAIRED_LAYOUTS.values()}
_BLOCK_SIZE = 128
_NUM_BLOCKS = 6
_NUM_LAYERS = 4
_LAYER_END = 2
# The authorized window: token offsets 16..79 of block 2. Rows 0..15 and
# 80..127 of the same block are unauthorized neighbors.
SPAN = (16, 80)
_WRITE_BLOCK = 2
_REQUEST_ID = "req-a"


@pytest.fixture
def pin_kv_layout():
    """Pin vllm.envs' VLLM_KV_CACHE_LAYOUT for the rest of the test (None: no layout).

    vllm.envs serves the variable lazily through the module's __getattr__.
    Another test of the full suite sets it with monkeypatch.setattr
    (tests/ut/attention/test_minimax_fa3.py), which leaves it behind as a
    plain module attribute; from then on the environment variable is never
    read again. So the layout under test is pinned on the module itself and
    taken away afterwards unless an earlier test had pinned it."""
    from vllm import envs as envs_vllm

    pinned_before = "VLLM_KV_CACHE_LAYOUT" in vars(envs_vllm)
    previous = vars(envs_vllm).get("VLLM_KV_CACHE_LAYOUT")

    def pin(layout):
        envs_vllm.VLLM_KV_CACHE_LAYOUT = layout

    yield pin
    if pinned_before:
        envs_vllm.VLLM_KV_CACHE_LAYOUT = previous
    else:
        vars(envs_vllm).pop("VLLM_KV_CACHE_LAYOUT", None)


def _adopt_kv_layout_like_engine_core(vllm_config):
    """The KV cache layout step the engine core runs before worker init:
    the worker reports the layouts its attention backends support, the
    engine resolves one for the model and records it on the cache config."""
    from vllm.distributed.kv_transfer.kv_connector.utils import get_current_attn_backends
    from vllm.v1.attention.backends.utils import get_supported_kv_cache_layouts, resolve_kv_cache_layout

    backends = get_current_attn_backends(vllm_config)
    worker_support = [[layout.name for layout in get_supported_kv_cache_layouts(backends)]]
    layout = resolve_kv_cache_layout(vllm_config, worker_support)
    assert vllm_config.cache_config.kv_cache_layout == layout.name


def _parse_repair_config(pin_kv_layout, layout, additional_config=None):
    """Real EngineArgs -> VllmConfig parsing of a repair configuration.

    With vllm_ascend installed, create_engine_config() resolves the NPU
    platform and runs NPUPlatform.check_and_update_config itself, so the
    Ascend validation of the policy is the production path. The KV cache
    layout is then adopted the way the engine core adopts it.
    """
    pin_kv_layout(layout)
    engine_args = EngineArgs(
        model=_MODEL,
        block_size=_BLOCK_SIZE,
        enforce_eager=True,
        additional_config=additional_config or {},
        kv_transfer_config=KVTransferConfig(
            kv_connector="AscendStoreConnector",
            kv_role="kv_both",
            kv_load_failure_policy="repair",
        ),
    )
    vllm_config = engine_args.create_engine_config()
    _adopt_kv_layout_like_engine_core(vllm_config)
    return vllm_config


class _HeadMajorLayer:
    """A decoder layer binding this runner's per-K/V head-major views
    [num_blocks, num_kv_heads, block_size, head_dim]. On replay it writes
    its span through the forward-context metadata: the seam the repair
    fence validates. Every write adds 1.0, so the cache shows exactly how
    often each row was replayed."""

    def __init__(self, layer_name, kv_heads, head_dim, block_size):
        shape = (_NUM_BLOCKS, kv_heads, block_size, head_dim)
        attn = SimpleNamespace(kv_cache=[torch.zeros(shape), torch.zeros(shape)], layer_name=layer_name)
        self.self_attn = SimpleNamespace(attn=attn)

    def __call__(self, positions, hidden_states, residual):
        slots = get_forward_context().attn_metadata[self.self_attn.attn.layer_name].slot_mapping.long()
        for cache in self.self_attn.attn.kv_cache:
            cache[slots // cache.shape[2], :, slots % cache.shape[2], :] += 1.0
        return hidden_states + 1.0, residual


class _TokenMajorLayer:
    """A decoder layer binding this runner's per-K/V token-major views
    [num_blocks, block_size, num_kv_heads, head_dim] (the LBNHC layout; its
    legacy alias NHD resolves to it), K and V sliced from the
    [2, num_blocks, ...] allocation the Ascend backend binds for it. On
    replay it writes its span like _HeadMajorLayer does."""

    def __init__(self, layer_name, kv_heads, head_dim, block_size):
        stack = torch.zeros(2, _NUM_BLOCKS, block_size, kv_heads, head_dim)
        attn = SimpleNamespace(kv_cache=[stack[0], stack[1]], layer_name=layer_name)
        self.self_attn = SimpleNamespace(attn=attn)

    def __call__(self, positions, hidden_states, residual):
        slots = get_forward_context().attn_metadata[self.self_attn.attn.layer_name].slot_mapping.long()
        for cache in self.self_attn.attn.kv_cache:
            cache[slots // cache.shape[1], slots % cache.shape[1], :, :] += 1.0
        return hidden_states + 1.0, residual


class _Stack:
    def __init__(self, layers):
        self.layers = layers

    def embed_input_ids(self, input_ids):
        return torch.zeros(input_ids.shape[0], 8)


def _model_for(vllm_config, block_size=None, token_axis=None):
    """A model whose layers bind per-K/V views sized like the parsed
    configuration (the model's own KV heads and head size), for the layout
    family the configuration resolved to unless `token_axis` names another
    (2: head-major LBHNC/HND views, 1: token-major LBNHC/NHD views)."""
    block_size = vllm_config.cache_config.block_size if block_size is None else block_size
    kv_heads = vllm_config.model_config.get_num_kv_heads(vllm_config.parallel_config)
    head_dim = vllm_config.model_config.get_head_size()
    if token_axis is None:
        token_axis = _TOKEN_AXES[vllm_config.cache_config.kv_cache_layout]
    layer_cls = _HeadMajorLayer if token_axis == 2 else _TokenMajorLayer
    layers = [layer_cls(f"model.layers.{i}", kv_heads, head_dim, block_size) for i in range(_NUM_LAYERS)]
    return SimpleNamespace(model=_Stack(layers))


def _runner(vllm_config, model):
    """The runner state the gate and the binding read at the end of
    initialize_kv_cache; the methods under test are the real ones. The
    KV cache configuration is a real one: a KVCacheGroupSpec of the
    pinned vLLM carries no block_size of its own, only its KV spec does."""
    from vllm.v1.kv_cache_interface import FullAttentionSpec, KVCacheConfig, KVCacheGroupSpec

    runner = NPUModelRunner.__new__(NPUModelRunner)
    runner.vllm_config = vllm_config
    spec = FullAttentionSpec(
        block_size=vllm_config.cache_config.block_size,
        num_kv_heads=vllm_config.model_config.get_num_kv_heads(vllm_config.parallel_config),
        head_size=vllm_config.model_config.get_head_size(),
        dtype=vllm_config.model_config.dtype,
    )
    runner.kv_cache_config = KVCacheConfig(
        num_blocks=_NUM_BLOCKS,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroupSpec(
                layer_names=[layer.self_attn.attn.layer_name for layer in model.model.layers],
                kv_cache_spec=spec,
            )
        ],
    )
    runner.model = model
    return runner


def _cpu_meta(block_rows, slot_mapping):
    """A real CPUAttentionMetadata with a padded 2D block table (the
    production constructor; the per-request row is block_table[row])."""
    width = max(len(row) for row in block_rows)
    table = torch.zeros(len(block_rows), width, dtype=torch.int32)
    for i, row in enumerate(block_rows):
        table[i, : len(row)] = row
    num_reqs = len(block_rows)
    return CPUAttentionMetadata(
        num_actual_tokens=slot_mapping.shape[0],
        max_query_len=slot_mapping.shape[0],
        query_start_loc=torch.arange(num_reqs + 1, dtype=torch.int32),
        max_seq_len=slot_mapping.shape[0],
        seq_lens=torch.full((num_reqs,), slot_mapping.shape[0], dtype=torch.int32),
        block_table=table,
        slot_mapping=slot_mapping,
        scheduler_metadata=None,
    )


def _dispatch_repair_step(runner, binding):
    """One repair-only step exactly as GPUModelRunner.execute_model
    dispatches it: the model, the scheduler output, the runner's inputs
    and batch order, and a view binding."""
    from vllm.v1.core.sched.output import RepairWork

    model = runner.model
    work = RepairWork(
        request_id=_REQUEST_ID,
        repair_span=SPAN,
        layer_end=_LAYER_END,
        restored_extent=512,
        plan_id=1,
        epoch=7,
        expected_write_block_ids=(_WRITE_BLOCK,),
    )
    slots = torch.arange(_WRITE_BLOCK * _BLOCK_SIZE + SPAN[0], _WRITE_BLOCK * _BLOCK_SIZE + SPAN[1], dtype=torch.int64)
    positions = torch.arange(SPAN[0], SPAN[1], dtype=torch.int64)
    tokens = {_REQUEST_ID: SPAN[1] - SPAN[0]}
    scheduler_output = SchedulerOutput(
        repair_works={_REQUEST_ID: work},
        scheduled_new_reqs=[],
        scheduled_cached_reqs=CachedRequestData.make_empty(),
        num_scheduled_tokens=tokens,
        total_num_scheduled_tokens=sum(tokens.values()),
        scheduled_spec_decode_tokens={},
        scheduled_encoder_inputs={},
        finished_req_ids=set(),
        free_encoder_mm_hashes=[],
    )
    meta = _cpu_meta([torch.tensor([_WRITE_BLOCK])], slots)
    attn_metadata = {layer.self_attn.attn.layer_name: meta for layer in model.model.layers}
    with set_forward_context(attn_metadata, runner.vllm_config):
        return _REPAIR_EXECUTOR.execute_repair_only(
            model,
            scheduler_output,
            positions.clone(),
            positions,
            [_REQUEST_ID],
            view_binding=binding,
        )


def _span_written(model, token_axis=2):
    """Per layer, how many span rows K and V hold, and whether anything
    outside the authorized rows was touched (token_axis: the view dim that
    indexes within-block tokens, 2 for head-major and 1 for token-major
    views)."""
    per_layer = []
    for layer in model.model.layers:
        caches = layer.self_attn.attn.kv_cache
        span: list[Any] = [slice(None)] * caches[0].dim()
        span[0], span[token_axis] = _WRITE_BLOCK, slice(SPAN[0], SPAN[1])
        in_span = [cache[tuple(span)].sum().item() for cache in caches]
        total = [cache.sum().item() for cache in caches]
        per_layer.append((in_span, total))
    return per_layer


# ---------------------------------------------------------------------------
# 1. Config parsing: a supported repair configuration is admitted
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("layout,expected", list(_REPAIRED_LAYOUTS.items()))
def test_supported_repair_config_passes_real_config_parsing(monkeypatch, pin_kv_layout, layout, expected):
    vllm_config = _parse_repair_config(pin_kv_layout, layout)
    canonical, _ = expected

    # Real parsing: the Core policy literal accepts 'repair' and resolves
    # every supported request name, the legacy aliases included, to its
    # canonical layout; the Ascend platform validation inside
    # create_engine_config() admitted the policy.
    assert vllm_config.kv_transfer_config.kv_load_failure_policy == "repair"
    assert vllm_config.cache_config.kv_cache_layout == canonical
    assert vllm_config.cache_config.block_size == _BLOCK_SIZE


@pytest.mark.parametrize("layout", _HEAD_MAJOR_LAYOUTS)
def test_head_major_repair_config_is_refused_at_engine_init(monkeypatch, pin_kv_layout, layout):
    """Base release: canonical/alias head-major requests are refused at engine
    configuration parsing, not admitted on geometry alone."""
    with pytest.raises(ValueError, match="head-major"):
        _parse_repair_config(pin_kv_layout, layout)


@pytest.mark.parametrize("layout", _HEAD_MAJOR_LAYOUTS)
def test_head_major_connector_selection_is_refused_at_worker_init(monkeypatch, pin_kv_layout, layout):
    """A connector selecting head-major after config parsing is still refused
    by the worker's init gate."""
    pin_kv_layout(None)
    with patch.object(AscendStoreConnector, "get_required_kvcache_layout", lambda vllm_config: layout):
        vllm_config = _parse_repair_config(pin_kv_layout, None)
    assert vllm_config.cache_config.kv_cache_layout == "LBHNC"
    runner = _runner(vllm_config, _model_for(vllm_config, token_axis=2))
    with pytest.raises(RuntimeError, match="head-major KV cache layout"):
        NPUModelRunner._check_repair_kv_layout_capability(runner)


@pytest.mark.parametrize("mode_name", ["PIECEWISE", "FULL_DECODE_ONLY", "FULL_AND_PIECEWISE"])
def test_unqualified_graph_mode_is_refused_at_worker_init(monkeypatch, pin_kv_layout, mode_name):
    from vllm.config.compilation import CUDAGraphMode

    mode = getattr(CUDAGraphMode, mode_name, None)
    if mode is None:
        pytest.skip(f"CUDAGraphMode.{mode_name} is absent from this Core build")
    vllm_config = _parse_repair_config(pin_kv_layout, _LAYOUT_ENV)
    vllm_config.compilation_config = SimpleNamespace(cudagraph_mode=mode)
    runner = _runner(vllm_config, _model_for(vllm_config))
    with pytest.raises(RuntimeError, match="cudagraph_mode="):
        NPUModelRunner._check_repair_kv_layout_capability(runner)


def test_repair_config_is_refused_for_a_forking_scheduler_mode(monkeypatch, pin_kv_layout):
    # A real additional_config: the recompute scheduler replaces
    # Scheduler.schedule() with a fork that never admits repair-only steps.
    with pytest.raises(
        ValueError, match="kv_load_failure_policy='repair' is not supported with recompute_scheduler_enable"
    ):
        _parse_repair_config(
            pin_kv_layout,
            _LAYOUT_ENV,
            additional_config={"scheduler_config": {"recompute_scheduler_enable": True}},
        )


# ---------------------------------------------------------------------------
# 2. Initialization: the runner's gate with the real Core stack
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("layout,expected", list(_REPAIRED_LAYOUTS.items()))
def test_init_gate_admits_supported_configuration_with_real_stack(monkeypatch, pin_kv_layout, layout, expected):
    vllm_config = _parse_repair_config(pin_kv_layout, layout)
    runner = _runner(vllm_config, _model_for(vllm_config))

    NPUModelRunner._check_repair_kv_layout_capability(runner)

    layer, layer_path = _REPAIR_EXECUTOR.find_repair_fence_layer(runner.model)
    assert layer is runner.model.model.layers[0]
    assert layer_path == "model.layers"
    # The binding handed to the executor is this runner's per-K/V
    # contract for the parsed block size: the canonical layout of the
    # request and its family's token axis.
    canonical, token_axis = expected
    assert NPUModelRunner._repair_view_binding(runner) == _REPAIR_EXECUTOR.per_kv_repair_binding(
        _BLOCK_SIZE, token_axis, canonical
    )


@pytest.mark.parametrize("layout", list(_REPAIRED_LAYOUTS))
def test_init_gate_refuses_views_of_the_other_layout_family_with_real_stack(monkeypatch, pin_kv_layout, layout):
    """The configuration resolves one layout family and the layers bound
    the other's views: the real contract finds the wrong size on the bound
    token axis and the init gate refuses, in both directions."""
    vllm_config = _parse_repair_config(pin_kv_layout, layout)
    _, bound_axis = _REPAIRED_LAYOUTS[layout]
    other_axis = 3 - bound_axis
    runner = _runner(vllm_config, _model_for(vllm_config, token_axis=other_axis))

    with pytest.raises(RuntimeError, match="repair-fence compatible") as excinfo:
        NPUModelRunner._check_repair_kv_layout_capability(runner)

    assert f"on the bound token axis (dim {bound_axis})" in str(excinfo.value)


def test_init_gate_refuses_head_major_views_under_the_default_token_major_layout(monkeypatch, pin_kv_layout):
    vllm_config = _parse_repair_config(pin_kv_layout, None)
    # Without an explicit choice the engine resolves the token-major layout.
    assert vllm_config.cache_config.kv_cache_layout == "LBNHC"
    runner = _runner(vllm_config, _model_for(vllm_config, token_axis=2))

    with pytest.raises(RuntimeError, match="repair-fence compatible") as excinfo:
        NPUModelRunner._check_repair_kv_layout_capability(runner)

    assert "on the bound token axis (dim 1)" in str(excinfo.value)


@pytest.mark.parametrize("layout", ["NHD", "LBNHC"])
def test_init_gate_refuses_token_major_views_with_head_major_strides(monkeypatch, pin_kv_layout, layout):
    """Views with the token-major SHAPE cut from a head-major allocation:
    the bound token axis carries the block size, but the strides are not a
    per-K/V plane's. The real contract refuses by strides, not shape."""
    vllm_config = _parse_repair_config(pin_kv_layout, layout)
    model = _model_for(vllm_config, token_axis=2)
    for layer in model.model.layers:
        layer.self_attn.attn.kv_cache = [cache.transpose(1, 2) for cache in layer.self_attn.attn.kv_cache]
    assert model.model.layers[0].self_attn.attn.kv_cache[0].shape[1] == _BLOCK_SIZE
    runner = _runner(vllm_config, model)

    with pytest.raises(RuntimeError, match="repair-fence compatible") as excinfo:
        NPUModelRunner._check_repair_kv_layout_capability(runner)

    assert "strides" in str(excinfo.value)
    assert "are not consistent with a per-K/V plane" in str(excinfo.value)


@pytest.mark.parametrize("layout", list(_REPAIRED_LAYOUTS))
def test_init_gate_refuses_contradicting_layer_geometry_with_real_stack(monkeypatch, pin_kv_layout, layout):
    vllm_config = _parse_repair_config(pin_kv_layout, layout)
    # The layers bound 64-token blocks while the parsed configuration says 128.
    runner = _runner(vllm_config, _model_for(vllm_config, block_size=64))

    with pytest.raises(RuntimeError, match="repair-fence compatible"):
        NPUModelRunner._check_repair_kv_layout_capability(runner)


def test_init_gate_refuses_layout_without_per_kv_convention_with_real_stack(monkeypatch, pin_kv_layout):
    """BLHNC resolves like any other layout, but this runner has no per-K/V
    view convention for it: the binding itself refuses before a view is
    consulted, whichever views the layers bound."""
    vllm_config = _parse_repair_config(pin_kv_layout, "BLHNC")
    assert vllm_config.cache_config.kv_cache_layout == "BLHNC"
    for token_axis in (1, 2):
        runner = _runner(vllm_config, _model_for(vllm_config, token_axis=token_axis))

        with pytest.raises(RuntimeError, match="repair-fence compatible") as excinfo:
            NPUModelRunner._check_repair_kv_layout_capability(runner)

        assert "the KV cache layout 'BLHNC' has no per-K/V view convention" in str(excinfo.value)


def test_init_gate_names_the_blhnc_refusal_as_a_validation_restriction_with_real_stack(monkeypatch, pin_kv_layout):
    """With the real contract the BLHNC refusal is worded as what it is: a
    validation restriction (a storage family that depends on the attention
    backend), not a demonstrated repair failure."""
    vllm_config = _parse_repair_config(pin_kv_layout, "BLHNC")
    runner = _runner(vllm_config, _model_for(vllm_config, token_axis=1))

    with pytest.raises(RuntimeError, match="repair-fence compatible") as excinfo:
        NPUModelRunner._check_repair_kv_layout_capability(runner)

    message = str(excinfo.value)
    assert "This is a validation restriction, not a demonstrated repair failure" in message
    assert "507011" not in message
    assert "561002" not in message


# The connector-requested spellings and the layout each one resolves to: the
# P2P Mooncake connector asks for HND (head-major), NHD is the token-major one.
_CONNECTOR_SELECTED = [("NHD", "LBNHC", 1)]


@pytest.mark.parametrize("views", ["matching", "contradicting"])
@pytest.mark.parametrize(
    "connector_layout,canonical,token_axis", _CONNECTOR_SELECTED, ids=["head-major", "token-major"]
)
def test_init_gate_judges_a_connector_selected_layout_like_an_explicit_one(
    monkeypatch, pin_kv_layout, connector_layout, canonical, token_axis, views
):
    """A KV connector can pick the layout after the configuration was built
    (the P2P Mooncake connector asks for HND). The engine core resolves that
    request to the canonical name before worker init, so the gate judges a
    connector-selected layout exactly like an explicit one: by the views the
    fence layer bound, against the binding of the resolved layout."""
    pin_kv_layout(None)
    # Patch only the answer the configured (real) connector class gives, so
    # config parsing, the engine core's resolution and the connector itself
    # stay real.
    with patch.object(AscendStoreConnector, "get_required_kvcache_layout", lambda vllm_config: connector_layout):
        vllm_config = _parse_repair_config(pin_kv_layout, None)
    # The name the connector asked for is recorded under its canonical name.
    assert vllm_config.cache_config.kv_cache_layout == canonical
    bound_axis = token_axis if views == "matching" else 3 - token_axis
    runner = _runner(vllm_config, _model_for(vllm_config, token_axis=bound_axis))

    if views == "matching":
        NPUModelRunner._check_repair_kv_layout_capability(runner)
        assert NPUModelRunner._repair_view_binding(runner) == _REPAIR_EXECUTOR.per_kv_repair_binding(
            _BLOCK_SIZE, token_axis, canonical
        )
    else:
        with pytest.raises(RuntimeError, match="repair-fence compatible") as excinfo:
            NPUModelRunner._check_repair_kv_layout_capability(runner)
        assert f"on the bound token axis (dim {token_axis})" in str(excinfo.value)


# ---------------------------------------------------------------------------
# 3. Dispatch: a repair-only step through the real executor
# ---------------------------------------------------------------------------


def test_repair_steps_reach_the_inherited_dispatch():
    """The repair-only branch lives in GPUModelRunner.execute_model and
    calls the executor with self._repair_view_binding(). NPUModelRunner
    wraps execute_model but defers every step to it and has no repair
    branch of its own; if either stops holding, the dispatch check below
    no longer describes production."""
    wrapper = inspect.getsource(NPUModelRunner.execute_model)
    assert "super().execute_model(" in wrapper
    assert "repair_works" not in wrapper
    assert "execute_repair_only" not in wrapper
    dispatch = inspect.getsource(GPUModelRunner.execute_model)
    assert "execute_repair_only(" in dispatch
    assert "view_binding=self._repair_view_binding()" in dispatch
    assert "_repair_view_binding" in NPUModelRunner.__dict__
    assert "_repair_view_binding" in GPUModelRunner.__dict__


@pytest.mark.parametrize("layout,expected", list(_REPAIRED_LAYOUTS.items()))
def test_repair_step_commits_with_the_runner_binding(monkeypatch, pin_kv_layout, layout, expected):
    vllm_config = _parse_repair_config(pin_kv_layout, layout)
    _, token_axis = expected
    runner = _runner(vllm_config, _model_for(vllm_config))

    (report,) = _dispatch_repair_step(runner, NPUModelRunner._repair_view_binding(runner))

    assert (report.request_id, report.plan_id, report.epoch, report.span) == (_REQUEST_ID, 1, 7, SPAN)
    assert report.executed_layers == _LAYER_END
    assert not report.aborted
    assert report.structural_check
    # Layers [0, layer_end) replayed exactly the authorized span once, in
    # K and V; the neighbors in the block and the untouched layers are intact.
    cache = runner.model.model.layers[0].self_attn.attn.kv_cache[0]
    span_rows = (SPAN[1] - SPAN[0]) * (cache.numel() // (_NUM_BLOCKS * _BLOCK_SIZE))
    for index, (in_span, total) in enumerate(_span_written(runner.model, token_axis)):
        if index < _LAYER_END:
            assert in_span == [span_rows, span_rows]
            assert total == [span_rows, span_rows]
        else:
            assert in_span == [0.0, 0.0]
            assert total == [0.0, 0.0]


@pytest.mark.parametrize("layout,expected", list(_REPAIRED_LAYOUTS.items()))
def test_repair_step_is_refused_with_a_core_binding_on_per_kv_views(monkeypatch, pin_kv_layout, layout, expected):
    """The base runner's core-logical binding contradicts the per-K/V
    views this runner binds: the real executor refuses before any layer
    runs, and both buffers stay intact."""
    vllm_config = _parse_repair_config(pin_kv_layout, layout)
    canonical, token_axis = expected
    runner = _runner(vllm_config, _model_for(vllm_config))

    (report,) = _dispatch_repair_step(runner, _REPAIR_EXECUTOR.core_logical_repair_binding(_BLOCK_SIZE, canonical))

    assert report.aborted
    assert report.executed_layers == 0
    assert not report.structural_check
    assert _span_written(runner.model, token_axis) == [([0.0, 0.0], [0.0, 0.0])] * _NUM_LAYERS
