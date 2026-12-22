# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compare the A2 private pair79 table with the original INT8 and E8M0 tensors."""

import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from safetensors.torch import save_file

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.models.deepseek_v41.engram.npu import HostUvaBuffer
from vllm_ascend.models.deepseek_v41.engram.pair79 import ROW_BYTES, pair79_dictionary
from vllm_ascend.ops.triton import engram_pair79
from vllm_ascend.ops.triton.triton_utils import get_vectorcore_num, init_device_properties_triton
from vllm_ascend.utils import enable_custom_op

pytestmark = pytest.mark.skipif(get_ascend_device_type() != AscendDeviceType.A2, reason="Atlas A2 private UVA lookup")


def _reference(codes, scales):
    # Decode from the original INT8 and E8M0 tensors without using the pair79 dictionary.
    values = codes.float().view(-1, 8, 32) * torch.exp2(scales.float() - 127).unsqueeze(-1)
    return values.reshape(-1, 256).bfloat16()


@pytest.fixture
def pair79_config(tmp_path, monkeypatch):
    from vllm.config import CompilationMode, LoadConfig, set_current_vllm_config

    from vllm_ascend.ascend_config import AscendConfig, SparseKVOffloadConfig, normalize_engram_config
    from vllm_ascend.models.deepseek_v41 import model
    from vllm_ascend.models.deepseek_v41.engram import embedding

    hf = SimpleNamespace(
        num_hidden_layers=3,
        num_attention_heads=1,
        vocab_size=32,
        hc_mult=1,
        n_routed_experts=0,
        index_topk=1,
        compress_ratios=[0] * 3,
        kv_source_layer_ids=[],
        index_source_layer_ids=[],
        candidate_source_layer_id=0,
        candidate_topk_blocks=1,
        candidate_block_size=1,
        engram_layer_ids=[1],
        engram_num_embeddings=[9],
        engram_head_dim=256,
        engram_vocab_size=3,
        engram_max_ngram_size=2,
        engram_n_heads=2,
        engram_compressed_vocab_size=32,
        engram_pad_token_id=0,
    )
    vc = SimpleNamespace(
        model_config=SimpleNamespace(hf_config=hf, model=str(tmp_path), head_dtype=None),
        additional_config={
            "engram_config": {"cpu_offload": True, "dp_shared_memory": False, "host_encoding": "pair79"}
        },
        engram_config=None,
        quant_config=None,
        speculative_config=None,
        cache_config=None,
        load_config=LoadConfig(safetensors_load_strategy="lazy"),
        parallel_config=SimpleNamespace(use_sequence_parallel_moe=False, use_ubatching=False, tensor_parallel_size=1),
        compilation_config=SimpleNamespace(max_cudagraph_capture_size=0, mode=CompilationMode.NONE),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=6),
        attention_config=SimpleNamespace(backend=None),
    )
    normalize_engram_config(vc)
    config = AscendConfig(sparse_kv_offload_config=SparseKVOffloadConfig(), **vc.additional_config)
    monkeypatch.setattr(model, "get_ascend_config", lambda: config)

    # Isolate one decoder block from attention, MoE and tokenizer initialization.
    block = torch.nn.Module()
    block.engram = torch.nn.Module()
    block.mlp = torch.nn.Identity()
    block.self_attn = SimpleNamespace(dsa_attn=SimpleNamespace(swa_cache_layer=None))
    layers = torch.nn.ModuleList([model.PPMissingLayer(), block, model.PPMissingLayer()])
    monkeypatch.setattr(model, "make_layers", lambda *args, **kwargs: (1, 2, layers))
    monkeypatch.setattr(model, "create_engram_hash_state", lambda *args, **kwargs: None)
    monkeypatch.setattr(model, "select_moe_comm_method", lambda *args: model.MoECommType.MC2)
    monkeypatch.setattr(model, "get_pp_group", lambda: SimpleNamespace(is_first_rank=False, is_last_rank=False))
    monkeypatch.setattr(model, "make_pp_cache_transport", lambda *args: None)
    for module in (model, embedding):
        monkeypatch.setattr(module, "get_tensor_model_parallel_rank", lambda: 0)
        monkeypatch.setattr(module, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(embedding, "get_tp_group", lambda: SimpleNamespace(cpu_group=None))
    monkeypatch.setattr(embedding, "in_the_same_node_as", lambda group: [True])
    with set_current_vllm_config(vc):
        yield vc


@pytest.mark.parametrize("omit_weight", [False, True])
def test_pair79_checkpoint_to_lookup(tmp_path, pair79_config, omit_weight):
    """Load the two shards through the V4.1 model and read the registered table on A2."""
    from vllm.model_executor.model_loader.weight_utils import finalize_model_weights, safetensors_weights_iterator

    from vllm_ascend.models.deepseek_v41 import model

    # Two prime-sized heads (3 + 5), with unused padding in the checkpoint.
    weight, scale = "layers.1.engram.embed.weight", "layers.1.engram.embed.scale"
    codes = (torch.arange(9 * 256).view(9, 256) % 31 - 15).to(torch.int8)
    bits = (torch.arange(9 * 8).view(9, 8) % 24 + 113).byte()
    files = {scale: "part-1.safetensors", weight: "part-2.safetensors"}
    save_file({scale: bits.view(torch.float8_e8m0fnu)}, tmp_path / files[scale])
    save_file({weight: codes}, tmp_path / files[weight])
    (tmp_path / "quant_model_weights.safetensors.index.json").write_text(json.dumps({"weight_map": files}))

    llm = model.AscendDeepseekV41LLMForCausalLM(vllm_config=pair79_config)
    table = llm.model.layers[1].engram.embed_tokens
    try:
        weights = safetensors_weights_iterator(
            [str(tmp_path / name) for key, name in files.items() if not omit_weight or key != weight],
            use_tqdm_on_load=False,
            safetensors_load_strategy=pair79_config.load_config.safetensors_load_strategy,
        )
        # Packing must overwrite the entire row, even on a reused host allocation.
        table.weight.fill_(0xA5)
        loaded = llm.load_weights(weights)
        if omit_weight:
            # The outer iterator may skip a table present in the quantized index.
            with pytest.raises(RuntimeError, match="layer 1 was not loaded"):
                finalize_model_weights(llm)
            return
        finalize_model_weights(llm)
        assert loaded == {"model.layers.1.engram.embed_tokens.weight"}
        assert table.weight.shape == (8, ROW_BYTES)
        ids = torch.tensor([[0, 3], [1, 4], [2, 5], [0, 6], [1, 7], [-1, 8]])
        expected = _reference(codes, bits)[ids]
        expected[-1].zero_()
        actual = table(ids.to("npu")).cpu()
        assert actual.dtype == torch.bfloat16
        torch.testing.assert_close(actual.view(torch.int16), expected.view(torch.int16))
    finally:
        table.close_host_offload()


@pytest.fixture(scope="module")
def pair79_table():
    assert enable_custom_op()
    device = torch.device("npu", torch.npu.current_device())
    # Rotate all 6,241 pairs through every position.
    alphabet = torch.tensor(
        [x for x in range(-120, 121) if x % (1 << max(0, abs(x).bit_length() - 4)) == 0], dtype=torch.int8
    )
    rows = 79**2
    pairs = (torch.arange(rows)[:, None] + torch.arange(128)) % rows
    codes = torch.stack((alphabet[pairs // 79], alphabet[pairs % 79]), dim=-1).flatten(1)
    scales = (torch.arange(rows * 8).reshape(rows, 8) % 24 + 113).byte()
    ref = _reference(codes, scales)
    host = HostUvaBuffer((rows, ROW_BYTES), torch.uint8, device, "_codes_uva", torch.nn.Module())
    try:
        torch.ops._C_ascend.engram_pair79_pack(codes, scales, host.tensor)
        yield host, pair79_dictionary(device), ref
    finally:
        host.close()


@pytest.mark.parametrize("dtype,first,start", [(torch.int32, 0, 0), (torch.int64, 21, 2**33)])
def test_pair79_host_lookup(pair79_table, dtype, first, start):
    host, lut, ref = pair79_table
    init_device_properties_triton()
    cores = get_vectorcore_num()
    heads = 3
    # Cross each dispatch transition with the TP8 head count. The 8,192-token
    # case covers every source row, including the final row of the mapping.
    transitions = (4 * cores, 18 * cores)
    boundaries = [(rows + heads - 1) // heads for rows in transitions]
    for tokens in (1, 25, cores // heads + 1, *(t + d for t in boundaries for d in (-1, 0, 1)), 8192):
        pad = 4 if tokens == 25 else heads
        local = torch.arange(tokens * heads).view(tokens, heads) % len(ref)
        expected = torch.full((tokens, pad, 256), -777, dtype=torch.bfloat16)
        expected[:, :heads] = ref[local]
        # A layer slice has 24 visible heads but a 48-element token stride.
        ids = torch.full((tokens, 2, 24), -1, dtype=dtype)
        fields = ids[:, 1, first : first + heads]
        fields.copy_(local + start)
        fields[0, 0], fields[-1, -1] = start - 1, start + len(ref)
        expected[0, 0].zero_()
        expected[-1, heads - 1].zero_()
        ids_npu = ids.to(lut.device)
        output = torch.full((tokens * pad, 256), -777, dtype=torch.bfloat16, device=lut.device)
        args = dict(
            head_start=first,
            local_heads=heads,
            pad_heads=pad,
            output=output,
            vocab_start=start,
            vocab_end=start + len(ref),
        )
        engram_pair79.lookup_pair79(host, lut, ids_npu[:, 1], **args)
        torch.testing.assert_close(output.cpu().view(torch.int16), expected.flatten(0, 1).view(torch.int16))
        if tokens in (25, 8192):
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph):
                engram_pair79.lookup_pair79(host, lut, ids_npu[:, 1], **args)
            ids_npu.copy_(ids.flip(0))
            graph.replay()
            torch.testing.assert_close(output.cpu().view(torch.int16), expected.flip(0).flatten(0, 1).view(torch.int16))


def test_pair79_reuses_compiled_variant(pair79_table, monkeypatch):
    """Cross scheduling and shard alignment boundaries with a fixed layout."""
    host, lut, ref = pair79_table
    init_device_properties_triton()
    cores = get_vectorcore_num()
    original = engram_pair79._lookup_pair79_kernel
    kernel = engram_pair79.triton.jit(original.fn, do_not_specialize=original.do_not_specialize)
    compile_spy = Mock(wraps=kernel._do_compile)
    monkeypatch.setattr(kernel, "_do_compile", compile_spy)
    monkeypatch.setattr(engram_pair79, "_lookup_pair79_kernel", kernel)

    for tokens, start in ((1, 0), (cores + 1, 1), (4 * cores, 15), (18 * cores, 16)):
        ids = torch.full((tokens, 1), start, dtype=torch.int32, device=lut.device)
        output = torch.empty((tokens, 256), dtype=torch.bfloat16, device=lut.device)
        engram_pair79.lookup_pair79(
            host,
            lut,
            ids,
            head_start=0,
            local_heads=1,
            pad_heads=1,
            output=output,
            vocab_start=start,
            vocab_end=start + len(ref),
        )
        torch.testing.assert_close(output.cpu().view(torch.int16), ref[0].expand(tokens, -1).view(torch.int16))
        assert compile_spy.call_count == 1, (tokens, start)


@pytest.mark.parametrize("code,exponent,error", [(17, 127, "alphabet"), (-1, 112, "E8M0"), (120, 137, "E8M0")])
def test_pair79_pack_rejects_unrepresentable_values(code, exponent, error):
    assert enable_custom_op()
    codes = torch.zeros((1, 256), dtype=torch.int8)
    scales = torch.full((1, 8), 127, dtype=torch.uint8)
    codes[0, -1] = code
    scales[0, -1] = exponent
    with pytest.raises(RuntimeError, match=error):
        torch.ops._C_ascend.engram_pair79_pack(codes, scales, torch.empty((1, ROW_BYTES), dtype=torch.uint8))
