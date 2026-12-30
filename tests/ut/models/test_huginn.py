# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from vllm_ascend.models import huginn
from vllm_ascend.models.huginn_config import HuginnConfig


def test_loopmax_vocab_merge_preserves_argmax_order():
    records = torch.zeros(3, 3, 8)
    # Two groups tie on the first row. The remaining rows contain NaNs.
    records[:, :, 0] = torch.tensor([[5.0, 7.0, -1.0], [5.0, 9.0, 2.0], [4.0, 11.0, 3.0]])
    records[:, :, 1] = torch.tensor([[4, 6, 8], [100, 102, 103], [200, 201, 202]])
    records[:, :, 2] = torch.tensor([[65536, 0, 65536], [65536, 101, 65536], [65536, 205, 204]])

    ids = huginn.loopmax_vocab_token_ids(records)

    torch.testing.assert_close(ids, torch.tensor([4, 0, 204]))


def test_truncated_latents_match_legacy_inverse_cdf():
    state = torch.empty(8, dtype=torch.bfloat16)
    actual = huginn._init_truncated_latents(state, 0.1, torch.Generator().manual_seed(0))

    # Use the same PyTorch RNG for the reference. Its BF16 stream can change
    # between releases, independently of the truncated normal transform.
    cdf_limit = 0.9973002039367398
    expected = torch.empty_like(state).uniform_(-cdf_limit, cdf_limit, generator=torch.Generator().manual_seed(0))
    expected.erfinv_().mul_(0.1 * 2.0**0.5).clamp_(-0.3, 0.3)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


class CachedAttention(nn.Module):
    """CPU causal attention with one history per effective layer."""

    def __init__(self, heads, dim, scale, *, prefix, **kwargs):
        super().__init__()
        self.prefix = prefix
        self.heads = heads
        self.dim = dim
        self.keys = self.values = torch.empty(heads, 0, dim)

    def forward(self, q, k, v):
        q, k, v = (x.view(-1, self.heads, self.dim).transpose(0, 1) for x in (q, k, v))
        start = self.keys.size(1)
        self.keys = torch.cat((self.keys, k), 1)
        self.values = torch.cat((self.values, v), 1)
        mask = torch.arange(self.keys.size(1)) <= start + torch.arange(q.size(1))[:, None]
        out = nn.functional.scaled_dot_product_attention(q, self.keys, self.values, attn_mask=mask)
        return out.transpose(0, 1).flatten(1)


@pytest.fixture
def config():
    hf = HuginnConfig(
        n_embd=16,
        n_heads=2,
        intermediate_size=32,
        vocab_size=64,
        block_size=16,
        mean_recurrence=3,
        n_layers_in_recurrent_block=2,
        huginn_init_scale=0,
    )
    return SimpleNamespace(
        model_config=SimpleNamespace(hf_config=hf),
        parallel_config=SimpleNamespace(tensor_parallel_size=1, pipeline_parallel_size=1),
        cache_config=SimpleNamespace(enable_prefix_caching=False),
        quant_config=None,
        speculative_config=None,
    )


@pytest.fixture
def model(config, monkeypatch):
    class Head(nn.Embedding):
        def tie_weights(self, embedding):
            self.weight = embedding.weight
            return self

    monkeypatch.setattr(huginn, "Attention", CachedAttention)
    monkeypatch.setattr(huginn, "VocabParallelEmbedding", nn.Embedding)
    monkeypatch.setattr(huginn, "ParallelLMHead", Head)
    monkeypatch.setattr(huginn, "LogitsProcessor", lambda size: None)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(11)
        return huginn.RavenForCausalLM(vllm_config=config)


@torch.inference_mode()
def test_chunked_prefill_and_decode(model):
    assert HuginnConfig().num_hidden_layers == 132
    assert len(model.transformer.core_block) == 2
    assert len({layer.prefix for layer in model.cache_layers}) == 10
    ids = torch.tensor([3, 5, 2, 7, 9])
    pos = torch.arange(len(ids))
    full = model(ids, pos)
    for layer in model.cache_layers:
        assert layer.keys.size(1) == len(ids)
        layer.keys = layer.values = layer.keys[:, :0]
    chunks = [model(ids[i:j], pos[i:j]) for i, j in [(0, 2), (2, 4), (4, 5)]]
    torch.testing.assert_close(torch.cat(chunks), full, atol=1e-5, rtol=1e-5)


@torch.inference_mode()
def test_loopmax_shallow_coda_leaves_full_depth_output_unchanged(model, config):
    hf = config.model_config.hf_config
    hf.n_layers_in_recurrent_block = 4
    hf.huginn_init_scale = 1
    hf.update({"mean_recurrence": 32, "huginn_latent_seed": 0})
    regular = huginn.RavenForCausalLM(vllm_config=config)
    config.speculative_config = SimpleNamespace(custom_method="loopmax")
    loopmax = huginn.RavenForCausalLM(vllm_config=config)
    loopmax.load_state_dict(regular.state_dict())
    ids = torch.tensor([3, 5, 2])
    positions = torch.arange(len(ids))
    torch.testing.assert_close(loopmax(ids, positions), regular(ids, positions), atol=0, rtol=0)
    assert loopmax.final_coda == regular.final_coda == 130
    assert loopmax.shallow_coda == 132
    assert len(loopmax.cache_layers) == len(regular.cache_layers) + 2
    for layer in loopmax.cache_layers:
        assert layer.keys.size(1) == len(ids)


@torch.inference_mode()
def test_proposal_rms_kernels_are_scoped_to_the_block_call(model, monkeypatch):
    block = model.transformer.core_block[0]
    hidden = model.embed_input_ids(torch.arange(16))
    cos, sin = model.rotation(torch.arange(16))
    calls = []

    def attention(q, k, v):
        return q

    def proposal_rms(x, weight, residual):
        calls.append(residual is not None)
        return torch.zeros_like(x)

    expected, _ = block(hidden, cos, sin, attention, None)
    monkeypatch.setattr(huginn, "dense_bf16", lambda *args: True)
    proposal, _ = block(hidden, cos, sin, attention, None, rms_ops=SimpleNamespace(rms=proposal_rms))
    after, _ = block(hidden, cos, sin, attention, None)
    assert calls == [False, True, False, True]
    assert not torch.equal(proposal, expected)
    torch.testing.assert_close(after, expected, atol=0, rtol=0)


def test_checkpoint_weights(model):
    assert model.lm_head.weight is model.transformer.wte.weight
    key = "transformer.core_block.0.attn.qk_bias"
    bias = torch.randn(2, 1, 2, 8)
    loaded = model.load_weights([(key, bias), ("freqs_cis", torch.empty(0)), ("lm_head.weight", torch.empty(0))])
    assert loaded == {key}
    torch.testing.assert_close(model.get_parameter(key), bias.squeeze(1))
    with pytest.raises(ValueError, match="shape"):
        model.load_weights([(key, bias[..., :4])])


def test_stochastic_prefix_caching(config):
    config.cache_config.enable_prefix_caching = True
    config.model_config.hf_config.huginn_init_scale = 1
    with pytest.raises(ValueError, match="no-enable-prefix-caching"):
        huginn.RavenForCausalLM(vllm_config=config)


@pytest.mark.parametrize("axis", ["tensor_parallel_size", "pipeline_parallel_size"])
def test_reject_parallelism(config, axis):
    setattr(config.parallel_config, axis, 2)
    with pytest.raises(ValueError, match="parallel sizes"):
        huginn.RavenForCausalLM(vllm_config=config)


def test_stochastic_initialization(model):
    ids = torch.tensor([1])
    pos = torch.tensor([0])
    model.init_std = 0.1
    first = model(ids, pos)
    for layer in model.cache_layers:
        layer.keys = layer.values = layer.keys[:, :0]
    assert not torch.equal(first, model(ids, pos))


def test_c220_dispatch():
    from vllm_ascend.models.huginn_c220 import _supported

    config = HuginnConfig()
    assert _supported(config, "Ascend910B3", torch.bfloat16)
    for chip in ("Ascend910B1", "Ascend910_9392", "Ascend950", "Ascend310P"):
        assert not _supported(config, chip, torch.bfloat16)
    assert not _supported(config, "Ascend910B3", torch.float16)
    assert not _supported(HuginnConfig(huginn_init_scale=0), "Ascend910B3", torch.bfloat16)
    config.head_dim = 128
    assert not _supported(config, "Ascend910B3", torch.bfloat16)


@pytest.mark.parametrize("offset", [None, 0, 1 << 43])
def test_unverified_cache_offset(monkeypatch, offset):
    from vllm_ascend.models import huginn_c220 as backend

    anchor = SimpleNamespace(device=SimpleNamespace(type="npu", index=0), dtype=torch.bfloat16)
    monkeypatch.setattr(backend, "_LIBRARY", SimpleNamespace(is_file=lambda: True))
    monkeypatch.setattr(torch, "npu", SimpleNamespace(get_device_name=lambda device: "Ascend910B3"), raising=False)
    monkeypatch.setattr(backend, "_cache_offset", lambda index: offset)
    monkeypatch.setattr(torch.ops, "load_library", lambda path: pytest.fail("must skip unverified kernels"))
    assert backend.load_kernels(HuginnConfig(), anchor) is None


def test_packed_adapter_halves():
    from vllm_ascend.models.huginn_c220 import pack_tiles

    weight = torch.arange(96 * 128).reshape(96, 128)
    halves = pack_tiles(weight, 48, 32).chunk(2)
    for packed, original in zip(halves, weight.chunk(2, dim=1)):
        assert packed.is_contiguous()
        for stage in range(2):
            for tile in range(2):
                row = packed[stage * 2 + tile]
                restored = row.reshape(2, 48, 16).transpose(0, 1).reshape(48, 32)
                expected = original[tile * 48 : (tile + 1) * 48, stage * 32 : (stage + 1) * 32]
                torch.testing.assert_close(restored, expected)


def test_packed_weight_reload(monkeypatch):
    from vllm_ascend.models import huginn_c220 as backend

    monkeypatch.setitem(backend._TILES, "adapter_half_fp32", (16, 16))
    model = nn.Module()
    model.transformer = nn.ModuleDict({"adapter": nn.Linear(64, 32, bias=False)})
    weight = model.transformer.adapter.weight
    backend.pack_weight(model, "transformer.adapter.weight", torch.ones_like(weight))
    first = model.transformer.adapter.packed
    backend.pack_weight(model, "transformer.adapter.weight", torch.zeros_like(weight))
    assert first is model.transformer.adapter.packed
    assert torch.count_nonzero(first) == 0
    assert "transformer.adapter.packed" not in model.state_dict()


@pytest.mark.parametrize("kind", ["gate_up", "mlp_down", "qkv", "attn_out", "adapter"])
def test_loopmax_projection_pack_and_reload(monkeypatch, kind, model):
    from vllm.model_executor.model_loader.weight_utils import finalize_model_weights

    from vllm_ascend.models import huginn_c220 as backend

    monkeypatch.setitem(backend._TILES, f"loopmax_{kind}", (16, 16))
    config = SimpleNamespace(
        hidden_size=32, intermediate_size=32, head_dim=16, num_attention_heads=2, num_key_value_heads=2, qk_bias=True
    )
    if kind == "adapter":
        block = model
        layer = nn.Linear(64, 32, bias=False)
        model.transformer.adapter = layer
    else:
        block = huginn.RavenAttention(config) if kind in ("qkv", "attn_out") else huginn.RavenMLP(config)
        layer = getattr(block, {"gate_up": "fc", "mlp_down": "proj", "qkv": "Wqkv", "attn_out": "proj"}[kind])
    setattr(block, f"loopmax_{kind}_ops", object())
    weight = torch.arange(layer.weight.numel(), dtype=torch.bfloat16).reshape_as(layer.weight)
    layer.weight.data = layer.weight.data.T.contiguous().T
    layer.weight.data.copy_(weight)
    finalize_model_weights(block)
    packed = layer.packed_loopmax
    torch.testing.assert_close(packed, backend.pack_tiles(weight, 16, 16))

    layer.weight.data.zero_()
    finalize_model_weights(block)
    assert layer.packed_loopmax is packed
    assert torch.count_nonzero(packed) == 0
    assert "packed_loopmax" not in layer.state_dict()


def test_missing_library(monkeypatch, tmp_path):
    from vllm_ascend.models import huginn_c220 as backend

    anchor = SimpleNamespace(device=SimpleNamespace(type="npu", index=0), dtype=torch.bfloat16)
    monkeypatch.setattr(backend, "_LIBRARY", tmp_path / "absent.so")
    assert backend.load_kernels(HuginnConfig(), anchor) is None


def test_loopmax_attention_output_accepts_contiguous_nchw(monkeypatch):
    import torch_npu

    from vllm_ascend.models import huginn_c220 as backend

    def tensor(fmt, contiguous=True):
        return SimpleNamespace(
            device=SimpleNamespace(type="npu"),
            dtype=torch.bfloat16,
            ndim=2,
            size=lambda dim: (16, 5280)[dim],
            is_contiguous=lambda: contiguous,
            fmt=fmt,
        )

    monkeypatch.setattr(torch_npu, "get_npu_format", lambda value: value.fmt)
    packed = tensor(backend._ND)
    marker = object()

    class Layer:
        packed_loopmax = packed

        def __call__(self, x):
            return x

    layer = Layer()
    ops = SimpleNamespace(loopmax_attn_out=lambda x, w: marker)
    nchw = tensor(backend._NCHW)
    assert backend.project(None, layer, nchw, "attn_out", loopmax_ops=ops) is marker
    assert backend.project(None, layer, nchw, "qkv", loopmax_ops=ops) is nchw
    strided = tensor(backend._NCHW, contiguous=False)
    assert backend.project(None, layer, strided, "attn_out", loopmax_ops=ops) is strided


def test_prefill_keeps_original_weights(monkeypatch):
    from vllm_ascend.models import huginn_c220 as backend

    layer = nn.Linear(32, 64, bias=False)
    layer.register_buffer("packed", torch.empty(8, 256))
    ops = SimpleNamespace(project=lambda *args: pytest.fail("single-row projection ran on prefill"))
    x = torch.randn(2, 32)
    torch.testing.assert_close(backend.project(ops, layer, x, "qkv"), layer(x))


def test_depth_overrides():
    config = HuginnConfig()
    config.update({"huginn_max_steps": 64})
    assert config.num_hidden_layers == 260
    assert config.request_steps(None) == 32
    assert config.request_steps(SimpleNamespace(extra_args={"num_steps": 64})) == 64
    config.update({"mean_recurrence": 8, "huginn_max_steps": None})
    assert config.num_hidden_layers == 36
    with pytest.raises(ValueError, match="mean_recurrence"):
        config.update({"huginn_max_steps": 7})


@pytest.mark.parametrize("depth", [True, 0, -1, 33, 2.5, "8", None])
def test_invalid_depth(depth):
    from vllm.exceptions import VLLMValidationError

    with pytest.raises(VLLMValidationError, match="num_steps"):
        HuginnConfig().request_steps(SimpleNamespace(extra_args={"num_steps": depth}))


@torch.inference_mode()
def test_short_recurrence_cache(model):
    ids = torch.tensor([3, 2, 7, 9])
    pos = torch.arange(4)
    full = model(ids, pos, num_steps=1)
    assert [layer.keys.size(1) for layer in model.cache_layers] == [4] * 4 + [0] * 4 + [4] * 2
    for layer in model.cache_layers:
        layer.keys = layer.values = layer.keys[:, :0]
    chunks = [model(ids[i:j], pos[i:j], num_steps=1) for i, j in [(0, 2), (2, 3), (3, 4)]]
    torch.testing.assert_close(torch.cat(chunks), full, atol=1e-5, rtol=1e-5)


@torch.inference_mode()
def test_mixed_recurrence(model, monkeypatch):
    # Treat each row as an independent one-token sequence.
    monkeypatch.setattr(CachedAttention, "forward", lambda self, q, k, v: v)
    ids = torch.tensor([2, 7, 6])
    pos = torch.zeros_like(ids)
    short = model(ids, pos, num_steps=1)
    default = model(ids, pos)
    assert not torch.allclose(short, default)
    mixed = model(ids, pos, num_steps=3, step_spans={1: [(0, 1), (2, 3)], 3: [(1, 2)]})
    torch.testing.assert_close(mixed, torch.stack([short[0], default[1], short[2]]))


@pytest.fixture
def runner_state(monkeypatch):
    from vllm_ascend.worker.v2.model_states.default import AscendModelState
    from vllm_ascend.worker.v2.model_states.huginn import HuginnModelState

    def init(state, *args):
        state.max_num_reqs = 2
        state.dtype = torch.float32

    monkeypatch.setattr(AscendModelState, "__init__", init)
    config = SimpleNamespace(model_config=SimpleNamespace(hf_config=HuginnConfig(n_embd=16)))
    return HuginnModelState(config, None, None, "cpu")


def test_request_depth_lifecycle(model, monkeypatch, runner_state):
    from vllm_ascend.worker.v2.model_states.default import AscendModelState

    state = runner_state
    assert isinstance(state, model.get_model_state_cls())
    monkeypatch.setattr(AscendModelState, "add_request", lambda *args: None)
    monkeypatch.setattr(AscendModelState, "remove_request", lambda *args: None)
    monkeypatch.setattr(AscendModelState, "prepare_inputs", lambda *args: {})
    params = SimpleNamespace(extra_args={"num_steps": 8})
    state.add_request(0, SimpleNamespace(req_id="short", sampling_params=params))
    assert state.batch_steps(["short", "normal"]) is None
    assert state.batch_steps(["normal"]) == 32
    assert state.batch_steps(["short"]) == 8
    batch = SimpleNamespace(req_ids=["normal", "short"], query_start_loc_np=[0, 1, 5])
    assert state.prepare_inputs(batch, None) == {"num_steps": 32, "step_spans": {32: [(0, 1)], 8: [(1, 5)]}}
    batch = SimpleNamespace(req_ids=["short"], query_start_loc_np=[0, 1])
    assert state.prepare_inputs(batch, None) == {"num_steps": 8}
    state.remove_request("short")
    assert state.prepare_inputs(batch, None) == {}


def test_depth_prefix_isolation(monkeypatch):
    from vllm.exceptions import VLLMValidationError
    from vllm.v1.engine.input_processor import InputProcessor

    from vllm_ascend.patch.platform.patch_huginn import install_huginn_validation

    def process(self, depth, salt, continuous=False):
        args = {"continuous_compute": continuous}
        if depth is not None:
            args["num_steps"] = depth
        return SimpleNamespace(sampling_params=SimpleNamespace(extra_args=args), cache_salt=salt)

    monkeypatch.setattr(InputProcessor, "process_inputs", process)
    install_huginn_validation.__wrapped__()
    processor = object.__new__(InputProcessor)
    processor.model_config = SimpleNamespace(hf_config=HuginnConfig())
    default = processor.process_inputs(None, "tenant").cache_salt
    assert default == processor.process_inputs(32, "tenant").cache_salt
    continuous = processor.process_inputs(32, "tenant", True)
    assert continuous.cache_salt != default
    assert continuous.sampling_params.skip_reading_prefix_cache
    assert default != processor.process_inputs(8, "tenant").cache_salt
    assert default != processor.process_inputs(32, "other").cache_salt
    processor.speculative_config = SimpleNamespace(custom_method="loopmax")
    with pytest.raises(VLLMValidationError, match="32 recurrence steps"):
        processor.process_inputs(8, "tenant")
    with pytest.raises(VLLMValidationError, match="continuous compute disabled"):
        processor.process_inputs(32, "tenant", True)
    assert processor.process_inputs(32, "tenant").cache_salt == default

    processor.model_config.hf_config = SimpleNamespace()
    assert processor.process_inputs(0, "tenant").cache_salt == "tenant"


def test_huginn_graph_steps():
    config = HuginnConfig()
    assert config.decode_graph_steps() == [32, 16, 8]
    config.update({"huginn_max_steps": 64})
    assert config.decode_graph_steps() == [64, 32, 16, 8]
    config.update({"huginn_graph_steps": [12, 12, 32, 48]})
    assert config.decode_graph_steps() == [48, 32, 12]
    config.update({"huginn_graph_steps": []})
    assert config.decode_graph_steps() == [32]


@pytest.mark.parametrize("depths", [8, "8", [True], [0], [33], [2.5]])
def test_invalid_graph_steps(depths):
    with pytest.raises(ValueError, match="huginn_graph_steps"):
        HuginnConfig(huginn_graph_steps=depths)


@pytest.mark.parametrize("profile_limit", [None, 2, 3])
def test_depth_graph_capture_and_dispatch(monkeypatch, profile_limit, runner_state):
    from vllm.config.compilation import CUDAGraphMode
    from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor

    from vllm_ascend.worker.v2.aclgraph_utils import ModelAclGraphManager
    from vllm_ascend.worker.v2.huginn_graph import HuginnGraphManager
    from vllm_ascend.worker.v2.model_states.default import AscendModelState

    full = CUDAGraphMode.FULL
    shapes = [BatchExecutionDescriptor(full, n, n, 1) for n in (2, 1)]
    state = runner_state
    state.overrides = {"short": 8, "other": 7}

    def init(manager):
        manager.vllm_config = SimpleNamespace(model_config=SimpleNamespace(hf_config=state.config))
        manager.model_runner = SimpleNamespace(model_state=state)
        manager.cudagraph_mode = CUDAGraphMode.FULL_DECODE_ONLY
        manager._capture_descs = {full: shapes}
        manager._max_full_descs_to_capture = profile_limit
        manager.graphs = {}

    def capture(manager, model, model_state):
        for desc in manager._capture_descs[full]:
            inputs = model_state.prepare_dummy_inputs(desc.num_reqs, desc.num_tokens)
            assert desc.steps == inputs["num_steps"]
            manager.graphs[desc] = object()

    monkeypatch.setattr(AscendModelState, "prepare_dummy_inputs", lambda *args: {})
    monkeypatch.setattr(ModelAclGraphManager, "__init__", init)
    monkeypatch.setattr(ModelAclGraphManager, "capture", capture)
    monkeypatch.setattr(ModelAclGraphManager, "dispatch", lambda *args: shapes[0])
    manager = HuginnGraphManager()
    manager.capture(None, state)
    assert state.capture_steps is None
    assert len(manager._capture_descs[full]) == 6
    assert len(manager.graphs) == (profile_limit or 6)
    for ids in [["short"], ["other"], ["short", "normal"], ["normal"]]:
        manager.select_batch(ids)
        desc = manager.dispatch(len(ids), len(ids), 1, 0)
        if ids == ["normal"]:
            assert desc.steps == 32
        elif ids == ["short"] and profile_limit is None:
            assert desc.steps == 8
        else:
            assert desc.cg_mode == CUDAGraphMode.NONE
            assert desc.num_tokens == len(ids)

    def fail(*args):
        raise RuntimeError("capture failed")

    monkeypatch.setattr(ModelAclGraphManager, "capture", fail)
    with pytest.raises(RuntimeError, match="capture failed"):
        manager.capture(None, state)
    assert state.capture_steps is None
    assert len(manager._capture_descs[full]) == 6

    # A full prefill graph may be wider than the decode latent buffer.
    manager.variants.clear()
    state.prompts["continuous"] = 20
    manager.select_batch(["continuous"])
    assert manager.dispatch(1, 2, None, 0).cg_mode == CUDAGraphMode.NONE
    manager.select_batch(["normal"])
    assert manager.dispatch(1, 2, None, 0) == shapes[0]


@pytest.mark.parametrize("width, partial_sizes", [(32, (2, 16)), (64, (2, 16, 32, 61))])
def test_short_greedy_loopmax_proposals_reuse_the_wide_target_graph(monkeypatch, width, partial_sizes):
    from vllm.config.compilation import CUDAGraphMode
    from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor

    from vllm_ascend.worker.v2 import huginn_graph
    from vllm_ascend.worker.v2.aclgraph_utils import ModelAclGraphManager

    full = CUDAGraphMode.FULL
    original = BatchExecutionDescriptor(full, width, 1, max_query_len=width)

    def init(manager):
        manager.vllm_config = SimpleNamespace(
            model_config=SimpleNamespace(hf_config=HuginnConfig()),
            scheduler_config=SimpleNamespace(max_num_batched_tokens=width),
            speculative_config=SimpleNamespace(
                custom_method="loopmax", draft_sample_method="greedy", num_speculative_tokens=width - 1
            ),
        )
        manager.cudagraph_mode = CUDAGraphMode.FULL_DECODE_ONLY
        manager._capture_descs = {full: [original]}
        manager.graphs = {}

    monkeypatch.setattr(huginn_graph, "use_batch_invariant_verification", lambda: True)
    monkeypatch.setattr(ModelAclGraphManager, "__init__", init)
    monkeypatch.setattr(
        ModelAclGraphManager,
        "dispatch",
        lambda _, n, tokens, *args: original
        if tokens == width
        else BatchExecutionDescriptor(CUDAGraphMode.NONE, tokens, n),
    )
    manager = huginn_graph.HuginnGraphManager()
    (wide,) = manager._capture_descs[full]
    manager.graphs = {wide: object()}
    for count in (*partial_sizes, width):
        assert manager.dispatch(1, count, count, 0, max_query_len=count) == wide
    assert manager.dispatch(1, 16, None, 0).cg_mode == CUDAGraphMode.NONE
    manager.graphs.clear()
    eager = manager.dispatch(1, 16, 16, 0, max_query_len=16)
    assert eager.cg_mode == CUDAGraphMode.NONE
    assert eager.num_tokens == (width if width > 32 else 16)


def test_mixed_loopmax_proposals_reuse_the_smallest_fitting_target_graph(monkeypatch):
    from vllm.config.compilation import CUDAGraphMode
    from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor

    from vllm_ascend.worker.v2 import huginn_graph
    from vllm_ascend.worker.v2.aclgraph_utils import ModelAclGraphManager

    full = CUDAGraphMode.FULL
    width = 32
    shapes = [
        BatchExecutionDescriptor(full, n * width, n, uniform_token_count=width, max_query_len=width)
        for n in (16, 4, 2, 1)
    ]

    def init(manager):
        manager.vllm_config = SimpleNamespace(
            model_config=SimpleNamespace(hf_config=HuginnConfig()),
            scheduler_config=SimpleNamespace(max_num_seqs=16),
            speculative_config=SimpleNamespace(custom_method="loopmax", num_speculative_tokens=width - 1),
        )
        manager.cudagraph_mode = CUDAGraphMode.FULL_DECODE_ONLY
        manager._capture_descs = {full: shapes}
        manager.graphs = {}

    monkeypatch.setattr(huginn_graph, "use_batch_invariant_verification", lambda: True)
    monkeypatch.setattr(ModelAclGraphManager, "__init__", init)
    monkeypatch.setattr(
        ModelAclGraphManager,
        "dispatch",
        lambda _, n, tokens, *args: BatchExecutionDescriptor(CUDAGraphMode.NONE, tokens, n),
    )
    manager = huginn_graph.HuginnGraphManager()
    variants = {desc.num_reqs: desc for desc in manager._capture_descs[full]}
    manager.graphs = dict.fromkeys(variants.values(), object())

    for requests, tokens, max_query, capacity in [(2, 32, 16, 1), (2, 48, 32, 2), (3, 33, 16, 2), (16, 256, 16, 16)]:
        assert manager.dispatch(requests, tokens, None, 0, max_query_len=max_query) == variants[capacity]
    for requests, tokens, query_bound in [(2, 2, 1), (2, 48, None), (2, 70, 35), (17, 34, 2)]:
        assert manager.dispatch(requests, tokens, None, 0, max_query_len=query_bound).cg_mode == CUDAGraphMode.NONE

    del manager.graphs[variants[2]]
    assert manager.dispatch(2, 48, None, 0, max_query_len=32) == variants[4]
    manager.serial_loopmax = True
    assert manager.dispatch(2, 48, None, 0, max_query_len=32).cg_mode == CUDAGraphMode.NONE


def test_huginn_prefill_capture_uses_default_depth_and_preserves_decode_variants(monkeypatch, runner_state):
    from vllm.config.compilation import CUDAGraphMode
    from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor

    from vllm_ascend.worker.v2.aclgraph_utils import ModelAclGraphManager
    from vllm_ascend.worker.v2.huginn_graph import HuginnGraphManager

    full, piecewise = CUDAGraphMode.FULL, CUDAGraphMode.PIECEWISE
    decode = BatchExecutionDescriptor(full, 1, 1, uniform_token_count=1)
    prefill = BatchExecutionDescriptor(piecewise, 512, None)
    state = runner_state
    captures = []

    def init(manager):
        manager.vllm_config = SimpleNamespace(model_config=SimpleNamespace(hf_config=state.config))
        manager.cudagraph_mode = CUDAGraphMode.FULL_AND_PIECEWISE
        manager._capture_descs = {full: [decode], piecewise: [prefill]}
        manager._max_full_descs_to_capture = None
        manager.graphs = {}
        manager.model_runner = SimpleNamespace(model_state=state)

    def capture(manager, model, model_state):
        captures.append((model_state.capture_steps, manager._capture_descs.copy()))
        manager.graphs.update(dict.fromkeys(manager._capture_descs.get(full, ()), object()))

    monkeypatch.setattr(ModelAclGraphManager, "__init__", init)
    monkeypatch.setattr(ModelAclGraphManager, "capture", capture)
    monkeypatch.setattr(
        ModelAclGraphManager,
        "dispatch",
        lambda _, n, tokens, uniform, *args: prefill if uniform is None else decode,
    )
    manager = HuginnGraphManager()
    manager.capture(None, state)
    assert captures[0][0] == state.config.mean_recurrence
    assert captures[0][1][piecewise] == [prefill]
    assert all(piecewise not in descs for _, descs in captures[1:])
    assert state.capture_steps is None
    assert manager._capture_descs[piecewise] == [prefill]
    assert manager.dispatch(1, 512, None, 0) == prefill
    assert manager.dispatch(1, 500, None, 0).cg_mode == CUDAGraphMode.NONE
    state.overrides["short"] = 8
    manager.select_batch(["short"])
    assert manager.dispatch(1, 512, None, 0).cg_mode == CUDAGraphMode.NONE
    assert manager.dispatch(1, 1, 1, 0, max_query_len=1).steps == 8


@pytest.mark.parametrize("full_prefill", [False, True])
def test_loopmax_prefill_graph_preserves_compact_decode_dispatch(monkeypatch, full_prefill):
    from vllm.config.compilation import CUDAGraphMode
    from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor

    from vllm_ascend.worker.v2 import huginn_graph
    from vllm_ascend.worker.v2.aclgraph_utils import ModelAclGraphManager

    full, piecewise = CUDAGraphMode.FULL, CUDAGraphMode.PIECEWISE
    decode = BatchExecutionDescriptor(full, 32, 1, uniform_token_count=32)
    prefill_shape = BatchExecutionDescriptor(full if full_prefill else piecewise, 512, 16 if full_prefill else None)
    prefill = prefill_shape
    state = SimpleNamespace(capture_steps=None)
    captures = []

    def init(manager):
        manager.vllm_config = SimpleNamespace(
            model_config=SimpleNamespace(hf_config=HuginnConfig()),
            scheduler_config=SimpleNamespace(max_num_seqs=16),
            speculative_config=SimpleNamespace(custom_method="loopmax", num_speculative_tokens=31),
        )
        manager.cudagraph_mode = full if full_prefill else CUDAGraphMode.FULL_AND_PIECEWISE
        manager._capture_descs = {full: [prefill, decode]} if full_prefill else {full: [decode], piecewise: [prefill]}
        manager._max_full_descs_to_capture = None
        manager.graphs = {}

    def capture(manager, model, model_state):
        captures.append((model_state.capture_steps, manager._capture_descs.copy()))
        manager.graphs.update(dict.fromkeys(manager._capture_descs.get(full, ()), object()))

    monkeypatch.setattr(huginn_graph, "use_batch_invariant_verification", lambda: True)
    monkeypatch.setattr(ModelAclGraphManager, "__init__", init)
    monkeypatch.setattr(ModelAclGraphManager, "capture", capture)
    monkeypatch.setattr(ModelAclGraphManager, "dispatch", lambda *args: prefill_shape)
    manager = huginn_graph.HuginnGraphManager()
    manager.capture(None, state)
    wide = manager.variants[32, decode]
    if full_prefill:
        prefill = manager.variants[32, prefill]
        assert captures == [(32, {full: [prefill, wide]})]
    else:
        assert captures == [(32, {full: [wide], piecewise: [prefill]})]
    assert state.capture_steps is None
    assert manager.dispatch(2, 32, None, 0, max_query_len=16) == wide
    assert manager.dispatch(1, 500, None, 0) == prefill
    assert manager.dispatch(1, 32, None, 0).cg_mode == CUDAGraphMode.NONE
    assert manager.dispatch(1, 270, None, 0).cg_mode == CUDAGraphMode.NONE
    assert manager.dispatch(2, 2, 1, 0, max_query_len=1).cg_mode == CUDAGraphMode.NONE

    manager.batch_has_continuous = True
    assert manager.dispatch(1, 500, None, 0).cg_mode == CUDAGraphMode.NONE
    manager.batch_has_continuous = False
    manager.batch_steps = 8
    assert manager.dispatch(1, 500, None, 0).cg_mode == CUDAGraphMode.NONE


@pytest.mark.parametrize("flag", [2, -1, 0.5, "true", None])
def test_invalid_continuous_compute(flag):
    from vllm.exceptions import VLLMValidationError

    with pytest.raises(VLLMValidationError, match="continuous_compute"):
        HuginnConfig.continuous_compute(SimpleNamespace(extra_args={"continuous_compute": flag}))


@torch.inference_mode()
def test_continuous_pre_coda_state(model):
    buffer = torch.full((2, 16), 7.0)
    mask = torch.tensor([[False], [True]])
    before = []
    model.transformer.adapter.register_forward_pre_hook(lambda _, args: before.append(args[0].clone()))
    coda = []
    model.transformer.coda[0].register_forward_pre_hook(lambda _, args: coda.append(args[0].clone()))
    model(torch.tensor([1, 2]), torch.arange(2), latent_buffer=buffer, latent_mask=mask)
    assert torch.equal(before[0][0, :16], torch.zeros(16))
    assert torch.equal(before[0][1, :16], torch.full((16,), 7.0))
    torch.testing.assert_close(buffer, coda[0])


def test_continuous_chunks_reorder_and_cleanup(runner_state, monkeypatch):
    from vllm_ascend.worker.v2.model_states.default import AscendModelState

    state = runner_state
    monkeypatch.setattr(AscendModelState, "add_request", lambda *args: None)
    monkeypatch.setattr(AscendModelState, "remove_request", lambda *args: None)
    monkeypatch.setattr(AscendModelState, "prepare_inputs", lambda *args: {})
    params = SimpleNamespace(extra_args={"continuous_compute": True})
    for i, name in enumerate(["a", "b"]):
        state.add_request(i, SimpleNamespace(req_id=name, prompt_len=4, sampling_params=params))

    def prepare(ids, offsets, computed):
        batch = SimpleNamespace(
            req_ids=ids,
            query_start_loc_np=offsets,
            num_computed_prefill_tokens_np=computed,
            num_tokens_after_padding=offsets[-1],
        )
        return state.prepare_inputs(batch, None)

    assert prepare(["a"], [0, 2], [0]) == {}
    state.finish_execution(failed=False)
    inputs = prepare(["a", "b"], [0, 2, 6], [2, 0])
    assert not inputs["latent_mask"].any()
    buffer = inputs["latent_buffer"]
    buffer[1].fill_(3)
    buffer[5].fill_(7)
    state.finish_execution(failed=False)
    buffer.zero_()
    inputs = prepare(["b", "a"], [0, 1, 2], [4, 4])
    assert inputs["latent_mask"].all()
    assert inputs["latent_buffer"][:, 0].tolist() == [7, 3]
    inputs["latent_buffer"].zero_()
    state.finish_execution(failed=True)
    state.remove_request("a")
    inputs = prepare(["regular", "b"], [0, 1, 2], [3, 4])
    assert inputs["latent_mask"].flatten().tolist() == [False, True]
    assert inputs["latent_buffer"][1, 0] == 7
    state.finish_execution(failed=False)
    state.remove_request("b")
    assert not state.latents
    assert prepare(["regular"], [0, 1], [3]) == {}
    assert not state.mask.any()


def test_continuous_replay_boundaries(monkeypatch):
    from vllm.v1.core.sched.scheduler import Scheduler

    from vllm_ascend.patch.platform.patch_huginn import install_replay_limit

    hook = "_clip_prefill_chunk_end" if hasattr(Scheduler, "_clip_prefill_chunk_end") else "_reserve_prefill_lookahead"
    monkeypatch.setattr(Scheduler, hook, lambda self, req, done, count: count)
    install_replay_limit.__wrapped__()
    config = SimpleNamespace(model_config=SimpleNamespace(hf_config=HuginnConfig()))
    scheduler = SimpleNamespace(vllm_config=config)
    params = SimpleNamespace(extra_args={"continuous_compute": True})
    request = SimpleNamespace(sampling_params=params, num_prompt_tokens=8)
    limit = getattr(Scheduler, hook)
    assert limit(scheduler, request, 0, 0) == 0
    assert limit(scheduler, request, 0, 3) == 3
    assert limit(scheduler, request, 3, 12) == 5
    assert limit(scheduler, request, 8, 7) == 1
    assert limit(scheduler, request, 9, 6) == 1
    params.extra_args.clear()
    assert limit(scheduler, request, 3, 12) == 12
    params.extra_args["continuous_compute"] = True
    config.model_config.hf_config = SimpleNamespace()
    assert limit(scheduler, request, 3, 12) == 12
