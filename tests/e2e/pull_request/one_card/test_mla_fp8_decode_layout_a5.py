# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A5 MLA prefill and output-to-V-projection regressions without model weights.

Run on Ascend 950 with the same torch_npu/CANN bundle as the serving test::

    pytest -sv tests/e2e/pull_request/one_card/test_mla_fp8_decode_layout_a5.py

These tests cover the backend and its updatable attention graph, rather than
claiming full-model Eagle3 generation or FULL-graph dispatch coverage.
The projection benchmark reports device time against the correct explicit-copy
implementation; it does not measure generation throughput.
"""

from statistics import median
from types import SimpleNamespace

import pytest
import torch
import torch_npu

from vllm_ascend.attention import mla_v1
from vllm_ascend.attention.attention_v1 import AscendAttentionState
from vllm_ascend.attention.flashmla import FLASHMLA_BAND_MASK_MODE, FlashMLAConfig, FlashMLAImpl
from vllm_ascend.attention.mla_v1 import AscendMLAImpl, DecodeMLAPreprocessResult
from vllm_ascend.attention.utils import get_flashmla_ops
from vllm_ascend.compilation.updatable_graph import ContextSource, UpdatableGraph
from vllm_ascend.device.device_config import check_ascend_device_type, is_950
from vllm_ascend.models.kimi_k3 import kimi_k3_dspark as dspark

NUM_HEADS = 16
LATENT_DIM = 512
ROPE_DIM = 64
VALUE_DIM = 128
BLOCK_SIZE = 128
TOKEN_COUNTS = (1, 2, 4, 8, 16, 32)
FP8_MAX_QUERY_TOKENS_PER_SEQ = 16
# Keep speculative query lengths valid, including the 32-token case, and
# leave room for different per-sequence lengths inside one cache block.
INITIAL_KV_LEN = 47
UPDATED_KV_LEN = 79
PROJECTION_WARMUP_ITERS = 5
PROJECTION_BENCHMARK_ITERS = 50
PROJECTION_BENCHMARK_REPEATS = 5


@pytest.fixture(scope="module", autouse=True)
def require_a5():
    if not torch.npu.is_available():
        pytest.skip("FP8 MLA decode layout requires Ascend 950")
    check_ascend_device_type()
    if not is_950():
        pytest.skip("FP8 MLA decode layout requires Ascend 950")


@torch.inference_mode()
def test_bf16_flashmla_band_at_model_limit_a5():
    if get_flashmla_ops() is None:
        pytest.skip("FlashMLA operators are unavailable")
    window, kv_len, heads = 1024, 1028, 12
    adapter = FlashMLAImpl.load(FlashMLAConfig(heads, 1.0, mask_mode=FLASHMLA_BAND_MASK_MODE, sliding_window=window))
    query = torch.zeros((8, heads, LATENT_DIM + ROPE_DIM), device="npu", dtype=torch.bfloat16)
    # Mark both ends of the window. Zero queries give each visible KV equal weight.
    markers = torch.tensor([0, 1, 2, 3, 1024, 1025, 1026, 1027])
    pages = (kv_len + BLOCK_SIZE - 1) // BLOCK_SIZE
    host_cache = torch.zeros((pages, BLOCK_SIZE, 1, LATENT_DIM + ROPE_DIM), dtype=torch.bfloat16)
    host_cache[markers // BLOCK_SIZE, markers % BLOCK_SIZE, 0, torch.arange(len(markers))] = window
    # Hybrid cache groups can leave padding between consecutive 128-token pages.
    cache = torch.empty((pages, BLOCK_SIZE + 16, 1, LATENT_DIM + ROPE_DIM), device="npu", dtype=query.dtype)
    cache = cache[:, :BLOCK_SIZE]
    cache.copy_(host_cache)
    block_table = torch.arange(pages, dtype=torch.int32, device="npu").unsqueeze(0)
    kv = torch.tensor([kv_len], dtype=torch.int32, device="npu")
    cu = torch.tensor([0, 8], dtype=torch.int32, device="npu")
    used = torch.tensor([8], dtype=torch.int32, device="npu")
    mask = torch.triu(torch.ones(2048, 2048, dtype=torch.int8, device="npu"), diagonal=1)
    schedule = adapter.build_metadata(kv, cu, used)

    def attention():
        return adapter.attention(
            query,
            cache,
            block_table=block_table,
            cache_seqlens=kv,
            cu_seqlens_q=cu,
            metadata=schedule,
            seqused_q=used,
            attn_mask=mask,
        )[0]

    def assert_markers(output, valid):
        # For a short first window, include the change in the softmax denominator.
        positions = torch.arange(kv_len - valid, kv_len).unsqueeze(1)
        left = (positions - window + 1).clamp_min(0)
        visible = (left <= markers) & (markers <= positions)
        expected = visible.float() * (window / (positions - left + 1))
        actual = output[:, :valid, : len(markers)].float().cpu()
        torch.testing.assert_close(actual, expected.expand(heads, -1, -1), atol=0.01, rtol=0)

    assert_markers(attention(), 8)
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        output = attention()
    # Replay the same physical Q shape with a shortened valid prefix.
    used.fill_(4)
    schedule.copy_(adapter.build_metadata(kv, cu, used))
    graph.replay()
    assert_markers(output, 4)


def _inputs(num_tokens, fp8, seed):
    generator = torch.Generator(device="cpu").manual_seed(seed)
    dtype = torch.float8_e4m3fn if fp8 else torch.bfloat16

    def tensor(shape, tensor_dtype):
        return (torch.randn(shape, generator=generator) * 0.5).to(tensor_dtype).npu()

    return DecodeMLAPreprocessResult(
        ql_nope=tensor((num_tokens, NUM_HEADS, LATENT_DIM), dtype),
        q_pe=tensor((num_tokens, NUM_HEADS, ROPE_DIM), torch.bfloat16),
        k_nope=tensor((num_tokens, BLOCK_SIZE, 1, LATENT_DIM), dtype),
        k_pe=tensor((num_tokens, BLOCK_SIZE, 1, ROPE_DIM), torch.bfloat16),
        dequant_scale_q_nope=torch.ones(num_tokens, NUM_HEADS, device="npu") if fp8 else None,
    )


def _case(monkeypatch, num_tokens, speculative, fp8):
    # Bypass model construction only. FIA, _forward_decode, both V projection
    # helpers and graph_task_update remain the production implementations.
    impl = AscendMLAImpl.__new__(AscendMLAImpl)
    impl.num_heads = impl.num_heads_padded = NUM_HEADS
    impl.num_kv_heads = 1
    impl.head_padding = 0
    impl.kv_lora_rank = LATENT_DIM
    impl.qk_rope_head_dim = ROPE_DIM
    impl.v_head_dim = VALUE_DIM
    impl.scale = (LATENT_DIM + ROPE_DIM) ** -0.5
    impl.sliding_window = None
    impl.support_fp8_attention = True
    impl.fa_quant_layer = fp8
    impl.fak_descale_float = torch.ones(1, device="npu")
    impl.layer_name = "attn"
    query_tokens_per_seq = num_tokens if speculative else 1
    if speculative and fp8:
        # The tested CANN 9.2 FP8 path supports at most 16 queries per sequence.
        query_tokens_per_seq = min(query_tokens_per_seq, FP8_MAX_QUERY_TOKENS_PER_SEQ)
    num_seqs = num_tokens // query_tokens_per_seq
    impl.speculative_config = (
        SimpleNamespace(
            use_eagle=lambda: True,
            uses_target_hidden_states=True,
            num_speculative_tokens=query_tokens_per_seq - 1,
        )
        if speculative
        else None
    )
    generator = torch.Generator(device="cpu").manual_seed(19)
    impl.W_UV = (torch.randn(NUM_HEADS, LATENT_DIM, VALUE_DIM, generator=generator) / LATENT_DIM**0.5).bfloat16().npu()

    metadata = SimpleNamespace(
        attn_state=AscendAttentionState.SpecDecoding if speculative else AscendAttentionState.DecodeOnly,
        causal=True,
        decode=SimpleNamespace(
            block_table=torch.arange(num_seqs, dtype=torch.int32, device="npu").view(num_seqs, 1),
            seq_lens_list=[INITIAL_KV_LEN + i for i in range(num_seqs)],
            actual_seq_lengths_q=[query_tokens_per_seq * (i + 1) for i in range(num_seqs)] if speculative else None,
            attn_mask=(
                torch.triu(torch.ones(2048, 2048, dtype=torch.bool, device="npu"), diagonal=1) if speculative else None
            ),
        ),
    )
    extra_context = SimpleNamespace(capturing=False, is_draft_model=False, is_draft_model_prefill=False)
    monkeypatch.setattr(mla_v1, "_EXTRA_CTX", extra_context)
    return impl, metadata, extra_context


def _reference(impl, inputs, metadata, speculative):
    """Native FIA with independent FP32 CPU and explicit-copy projections.

    TND_NTD is deliberately never a reference: the affected FP8 bundle can
    report an NTD shape while retaining token-major flattened values.
    """
    num_tokens = inputs.ql_nope.shape[0]
    if speculative:
        query = inputs.ql_nope
        query_rope = inputs.q_pe
        layout = "TND"
        query_scale = inputs.dequant_scale_q_nope
    else:
        query = inputs.ql_nope.view(num_tokens, NUM_HEADS, 1, LATENT_DIM)
        query_rope = inputs.q_pe.view(num_tokens, NUM_HEADS, 1, ROPE_DIM)
        layout = "BNSD"
        query_scale = inputs.dequant_scale_q_nope.view(num_tokens, NUM_HEADS, 1) if impl.fa_quant_layer else None
    quant_args = {}
    if impl.fa_quant_layer:
        quant_args = dict(
            query_quant_mode=3,
            key_quant_mode=0,
            value_quant_mode=0,
            dequant_scale_query=query_scale,
            dequant_scale_key=impl.fak_descale_float,
            dequant_scale_value=impl.fak_descale_float,
        )
    key = inputs.k_nope.view(-1, 1, BLOCK_SIZE, LATENT_DIM)
    key_rope = inputs.k_pe.view(-1, 1, BLOCK_SIZE, ROPE_DIM)
    token_major, _ = torch_npu.npu_fused_infer_attention_score_v2(
        query,
        key,
        key,
        query_rope=query_rope,
        key_rope=key_rope,
        num_query_heads=NUM_HEADS,
        num_key_value_heads=1,
        input_layout=layout,
        sparse_mode=3 if speculative else 0,
        atten_mask=metadata.decode.attn_mask,
        softmax_scale=impl.scale,
        block_table=metadata.decode.block_table,
        block_size=BLOCK_SIZE,
        actual_seq_qlen=metadata.decode.actual_seq_lengths_q,
        actual_seq_kvlen=metadata.decode.seq_lens_list,
        **quant_args,
    )
    token_major = token_major.reshape(num_tokens, NUM_HEADS, LATENT_DIM)
    return _cpu_projection_reference(impl, token_major), _explicit_copy_projection(impl, token_major)


def _cpu_projection_reference(impl, token_major):
    projected = torch.einsum("thl,hlv->thv", token_major.float().cpu(), impl.W_UV.float().cpu())
    return projected.reshape(token_major.shape[0], NUM_HEADS * VALUE_DIM).bfloat16()


def _explicit_copy_projection(impl, token_major):
    # This is the correct unfused layout normalization, not the original
    # head-major view of token-major data that caused this regression.
    return impl._v_up_proj(token_major.transpose(0, 1).contiguous())


def _assert_output(actual, expected):
    # Both NPU projection variants return BF16. Compare numerically rather
    # than requiring bitwise identity across different accumulation paths.
    torch.testing.assert_close(actual.cpu(), expected, rtol=2e-2, atol=3e-3)


@pytest.mark.e2e_coverage(
    arch="", feature="fia_comparison", parallel="", deploy="", hardware="A5", quantization="", graph_mode="eager"
)
@pytest.mark.parametrize("num_tokens", TOKEN_COUNTS)
@pytest.mark.parametrize("speculative", [False, True], ids=["ordinary", "speculative"])
@pytest.mark.parametrize("fp8", [True, False], ids=["fp8", "bf16_control"])
@torch.inference_mode()
def test_mla_decode_output_to_v_projection_a5(monkeypatch, num_tokens, speculative, fp8):
    impl, metadata, _ = _case(monkeypatch, num_tokens, speculative, fp8)
    inputs = _inputs(num_tokens, fp8, seed=41)
    expected, explicit_copy = _reference(impl, inputs, metadata, speculative)
    actual = impl._forward_decode(inputs, BLOCK_SIZE, metadata)
    _assert_output(actual, expected)
    _assert_output(explicit_copy, expected)
    _assert_output(actual, explicit_copy.cpu())


@pytest.mark.e2e_coverage(
    arch="", feature="fia_comparison", parallel="", deploy="", hardware="A5", quantization="", graph_mode="eager"
)
@torch.inference_mode()
def test_mla_swa_left_boundary(monkeypatch):
    window = 32
    impl, metadata, _ = _case(monkeypatch, num_tokens=2, speculative=True, fp8=False)
    impl.sliding_window = window
    metadata.decode.seq_lens_list = [window + 1]
    inputs = _inputs(2, fp8=False, seed=41)
    # With zero queries, the marker at KV position 0 contributes 1 at
    # query position window - 1 and falls outside the next query's window.
    inputs.ql_nope.zero_()
    inputs.q_pe.zero_()
    inputs.k_nope.zero_()
    inputs.k_nope[0, 0, 0, 0] = window
    impl.W_UV.zero_()
    impl.W_UV[:, 0, 0] = 1

    output = impl._forward_decode(inputs, BLOCK_SIZE, metadata)
    torch.testing.assert_close(output[:, 0].float().cpu(), torch.tensor([1.0, 0.0]))


@pytest.mark.e2e_coverage(
    arch="", feature="fia_comparison", parallel="", deploy="", hardware="A5", quantization="", graph_mode="full_graph"
)
@pytest.mark.parametrize("num_tokens", TOKEN_COUNTS)
@pytest.mark.parametrize("speculative", [False, True], ids=["ordinary", "speculative"])
@pytest.mark.parametrize("fp8", [True, False], ids=["fp8", "bf16_control"])
@torch.inference_mode()
def test_mla_decode_graph_replay_changed_inputs_a5(monkeypatch, num_tokens, speculative, fp8):
    impl, metadata, extra_context = _case(monkeypatch, num_tokens, speculative, fp8)
    inputs = _inputs(num_tokens, fp8, seed=41)
    expected, explicit_copy = _reference(impl, inputs, metadata, speculative)
    for _ in range(2):
        impl._forward_decode(inputs, BLOCK_SIZE, metadata)
    torch.npu.synchronize()

    graph = UpdatableGraph()
    extra_context.capturing = True
    try:
        with torch.npu.graph(graph):
            actual = impl._forward_decode(inputs, BLOCK_SIZE, metadata)
    finally:
        extra_context.capturing = False
    assert len(graph.tasks) == 1
    saved_layout = graph.tasks[0].kwargs["input_layout"]
    if speculative:
        expected_layout = "TND" if fp8 else "TND_NTD"
    else:
        expected_layout = "BNSD" if fp8 else "BNSD_NBSD"
    assert saved_layout == expected_layout
    update_stream = torch.npu.Stream()
    # The captured FIA task waits for its ExternalEvent on the first replay too.
    resolved_tasks = graph.resolve_tasks(ContextSource({impl.layer_name: metadata}))
    graph.update(update_stream, resolved_tasks)
    torch.npu.current_stream().wait_stream(update_stream)
    graph.replay()
    _assert_output(actual, expected)
    _assert_output(explicit_copy, expected)
    _assert_output(actual, explicit_copy.cpu())

    for update_index, seed in enumerate((73, 109)):
        fresh = _inputs(num_tokens, fp8, seed)
        for persistent, replacement in zip(inputs, fresh):
            if persistent is not None:
                persistent.copy_(replacement)
        # Changing CPU sequence-length arguments also exercises the production
        # FIA task update, rather than only replaying in-place tensor copies.
        metadata.decode.seq_lens_list = [
            UPDATED_KV_LEN + update_index + i for i in range(len(metadata.decode.seq_lens_list))
        ]
        changed_expected, changed_copy = _reference(impl, inputs, metadata, speculative)
        assert not torch.allclose(changed_expected.float(), expected.float(), rtol=1e-3, atol=1e-3)
        torch.npu.synchronize()
        resolved_tasks = graph.resolve_tasks(ContextSource({impl.layer_name: metadata}))
        graph.update(update_stream, resolved_tasks)
        torch.npu.current_stream().wait_stream(update_stream)
        graph.replay()
        _assert_output(actual, changed_expected)
        _assert_output(changed_copy, changed_expected)
        _assert_output(actual, changed_copy.cpu())
        expected = changed_expected


def _projection_time_us(project):
    for _ in range(PROJECTION_WARMUP_ITERS):
        project()
    torch.npu.synchronize()
    timings = []
    for _ in range(PROJECTION_BENCHMARK_REPEATS):
        start = torch.npu.Event(enable_timing=True)
        end = torch.npu.Event(enable_timing=True)
        start.record()
        for _ in range(PROJECTION_BENCHMARK_ITERS):
            project()
        end.record()
        end.synchronize()
        timings.append(start.elapsed_time(end) * 1000 / PROJECTION_BENCHMARK_ITERS)
    return median(timings)


@pytest.mark.e2e_coverage(
    arch="", feature="fia_comparison", parallel="", deploy="", hardware="A5", quantization="", graph_mode="eager"
)
@pytest.mark.parametrize("num_tokens", TOKEN_COUNTS[1:])
@torch.inference_mode()
def test_mla_fp8_v_projection_fusion_a5(monkeypatch, record_property, num_tokens):
    impl, _, _ = _case(monkeypatch, num_tokens, speculative=False, fp8=True)
    generator = torch.Generator(device="cpu").manual_seed(151)
    token_major = torch.randn(num_tokens, NUM_HEADS, LATENT_DIM, generator=generator).bfloat16().npu()
    expected = _cpu_projection_reference(impl, token_major)
    fused = impl._v_up_proj_batch_major(token_major)
    explicit_copy = _explicit_copy_projection(impl, token_major)
    _assert_output(fused, expected)
    _assert_output(explicit_copy, expected)
    _assert_output(fused, explicit_copy.cpu())

    # Measure only the projection, including the baseline's standalone copy.
    # Record the ratio for regression comparisons on the same NPU/CANN bundle;
    # a fixed cross-device latency threshold would make this test unstable.
    fused_us = _projection_time_us(lambda: impl._v_up_proj_batch_major(token_major))
    copy_us = _projection_time_us(lambda: _explicit_copy_projection(impl, token_major))
    assert fused_us > 0 and copy_us > 0
    record_property("fused_projection_us", fused_us)
    record_property("explicit_copy_projection_us", copy_us)
    record_property("projection_speedup", copy_us / fused_us)
    record_property("fused_projection_tokens_per_second", num_tokens * 1e6 / fused_us)
    print(
        f"tokens={num_tokens}: fused={fused_us:.2f} us, "
        f"explicit_copy={copy_us:.2f} us, speedup={copy_us / fused_us:.3f}"
    )


@pytest.mark.e2e_coverage(
    arch="", feature="chunked_prefill", parallel="", deploy="", hardware="A5", quantization="", graph_mode="eager"
)
@torch.inference_mode()
def test_quant_flashmla_prefill_reads_fp8_history_across_pages(monkeypatch):
    device = "npu:0"
    heads, latent_dim, rope_dim, head_dim = 8, 512, 64, 128
    width = latent_dim + rope_dim
    block_size = 128
    generator = torch.Generator().manual_seed(0)
    fp8 = (torch.randn(3, block_size, 1, width, generator=generator) * 0.25).to(torch.float8_e4m3fn)
    # Transfer the stored bytes to the device, including the token-fused strides.
    fused = fp8.view(torch.int8).to(device).view(fp8.dtype)
    cache = fused[..., :latent_dim], fused[..., latent_dim:]
    table = torch.tensor([[2, 0]], device=device, dtype=torch.int32)
    lengths = torch.tensor([4], device=device, dtype=torch.int32)
    starts = torch.tensor([126], device=device, dtype=torch.int32)
    metadata = SimpleNamespace(
        prefill=SimpleNamespace(
            chunked_context=SimpleNamespace(seq_tot=[4], starts=[starts], chunk_actual_seq_lengths_kv_list=[[4]]),
            actual_seq_lengths_q=[2],
        )
    )

    def project(latent):
        return (latent[:, : 2 * head_dim].repeat(1, heads),)

    impl = SimpleNamespace(
        num_heads=heads,
        head_padding=0,
        qk_nope_head_dim=head_dim,
        qk_rope_head_dim=rope_dim,
        v_head_dim=head_dim,
        scale=1.0 / (head_dim + rope_dim) ** 0.5,
        use_quant_flashmla=True,
        fa_quant_layer=True,
        support_fp8_attention=True,
        fak_descale_float=torch.tensor([0.5], device=device),
        get_context_block_table=lambda _: table,
        get_context_seq_len_npu=lambda *_: lengths,
        _reorg_kvcache=lambda k, v, **_: (k, v),
        kv_b_proj=project,
    )
    impl._load_context_chunk = AscendMLAImpl._load_context_chunk.__get__(impl)
    q_nope = torch.randn(2, heads, head_dim, generator=generator).bfloat16().to(device)
    q_pe = torch.randn(2, heads, rope_dim, generator=generator).bfloat16().to(device)
    prefix = torch.zeros_like(q_nope)
    prefix_lse = torch.zeros(heads, 2, dtype=torch.float32, device=device)

    def prefill():
        output, _ = AscendMLAImpl._compute_prefill_context(
            impl, q_nope, q_pe, cache, rope_dim, metadata, prefix, prefix_lse
        )
        return output.cpu()

    actual = prefill()
    raw = fp8.view(torch.int8)
    expected_rows = torch.cat((raw[2, 126:, 0], raw[0, :2, 0])).to(device)
    monkeypatch.setattr(mla_v1, "load_mla_cache_context_rows", lambda *_: expected_rows)
    torch.testing.assert_close(actual, prefill(), rtol=0, atol=0)


@torch.inference_mode()
def test_dspark_captured_history_kv_after_single_layer_refit(monkeypatch, request):
    prior = torch_npu._C._npu_getOption("ALLOW_INTERNAL_FORMAT")
    request.addfinalizer(lambda: setattr(torch.npu.config, "allow_internal_format", prior in (b"enable", "enable")))
    torch.npu.config.allow_internal_format = True
    tokens, hidden, q_rank = 4, 64, 16
    generator = torch.Generator().manual_seed(7)
    context = torch.randn(tokens, hidden, generator=generator).bfloat16().npu()
    slots = torch.arange(tokens, device="npu")
    cos = context.new_ones((tokens, 1, 1, ROPE_DIM))
    sin = torch.zeros_like(cos)
    monkeypatch.setattr(dspark, "get_cos_and_sin_mla", lambda _: (cos, sin))
    monkeypatch.setattr(dspark, "align_draft_weights", lambda *_: None)

    model = dspark.AscendK3DSparkModel.__new__(dspark.AscendK3DSparkModel)
    torch.nn.Module.__init__(model)
    model.layers = []
    model.context_proj = None
    cache_shape = (1, BLOCK_SIZE, 1, LATENT_DIM + ROPE_DIM)
    for _ in range(5):
        weight = torch.randn(q_rank + LATENT_DIM + ROPE_DIM, hidden, generator=generator).bfloat16().npu()
        proj = SimpleNamespace(weight=weight, quant_method=dspark.UnquantizedLinearMethod(), bias=None)
        cache = torch.zeros(cache_shape, device="npu", dtype=torch.int8).view(torch.float8_e4m3fn)
        impl = AscendMLAImpl.__new__(AscendMLAImpl)
        impl.dtype, impl.fa_quant_layer = cache.dtype, True
        impl.use_quant_flashmla = impl.use_mla_rope = True
        impl.use_pcp = False
        impl.num_kv_heads, impl.kv_lora_rank, impl.qk_rope_head_dim = 1, LATENT_DIM, ROPE_DIM
        impl.kv_a_layernorm = SimpleNamespace(weight=context.new_ones(LATENT_DIM), variance_epsilon=1e-6)
        impl._flashmla_writer_buffers = (
            cache.new_empty((*cache_shape[:-1], LATENT_DIM)),
            cache.new_empty((*cache_shape[:-1], ROPE_DIM)),
            slots,
        )
        impl._quant_flashmla_writer_scales = (
            cos.new_ones(ROPE_DIM, dtype=torch.float32),
            cos.new_ones(LATENT_DIM, dtype=torch.float32),
        )
        attn = SimpleNamespace(impl=impl, fused_qkv_a_proj=proj, q_lora_rank=q_rank, kv_cache=cache)
        model.layers.append(SimpleNamespace(self_attn=attn))

    owner = SimpleNamespace(model=model)
    dspark.AscendK3DSparkForCausalLM.post_process(owner, None)
    captured_address = model._ctx_kv_w_kn_nz.data_ptr()
    assert torch_npu.get_npu_format(model._ctx_kv_w_kn_nz) == dspark.ACL_FORMAT_FRACTAL_NZ
    model.precompute_and_store_context_kv(context, slots, slots)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        model.precompute_and_store_context_kv(context, slots, slots)
    graph.replay()
    before = [layer.self_attn.kv_cache.float().cpu() for layer in model.layers]

    # Negating the KV rows negates both RMS-normalized NoPE and rotated RoPE.
    changed_layer = 2
    model.layers[changed_layer].self_attn.fused_qkv_a_proj.weight[q_rank:].neg_()
    dspark.AscendK3DSparkForCausalLM.post_process(owner, None)
    assert model._ctx_kv_w_kn_nz.data_ptr() == captured_address
    for layer in model.layers:
        layer.self_attn.kv_cache.view(torch.int8).zero_()
    graph.replay()
    for idx, layer in enumerate(model.layers):
        assert before[idx].count_nonzero() > 0
        expected = -before[idx] if idx == changed_layer else before[idx]
        torch.testing.assert_close(layer.self_attn.kv_cache.float().cpu(), expected, rtol=0, atol=0)
