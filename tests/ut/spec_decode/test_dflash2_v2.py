# mypy: disable-error-code="annotation-unchecked, arg-type, assignment, misc"
#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# Copyright 2023 The vLLM team.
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
"""Unit tests for the DFlash2 speculator."""

import sys
from contextlib import nullcontext
from dataclasses import make_dataclass
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch
from vllm.config.compilation import CompilationMode, CUDAGraphMode
from vllm.forward_context import is_forward_context_available, override_forward_context
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor
from vllm.v1.worker.gpu.input_batch import InputBuffers
from vllm.v1.worker.gpu.spec_decode.dflash.speculator import DFlashSpeculator
from vllm.v1.worker.gpu.spec_decode.lilicorr.speculator import LiLiCorrSpeculator
from vllm.v1.worker.utils import AttentionGroup

import vllm_ascend.worker.v2.pcp_manager as pcp_module
import vllm_ascend.worker.v2.spec_decode.dflash.speculator as dflash_module
from vllm_ascend.attention.attention_v1 import AscendAttentionBackend
from vllm_ascend.ops.vocab_parallel_embedding import VocabParallelMode
from vllm_ascend.utils import vllm_version_is
from vllm_ascend.worker.v2.spec_decode import init_speculator, pcp_utils
from vllm_ascend.worker.v2.spec_decode.dflash.speculator import (
    AscendDFlashSpeculator,
)
from vllm_ascend.worker.v2.spec_decode.dflash2.speculator import (
    AscendDFlash2Speculator,
    _selector_walk_kernel_ascend,
)
from vllm_ascend.worker.v2.spec_decode.lilicorr.speculator import AscendLiLiCorrSpeculator


def _loader_config(**fields):
    return make_dataclass("LoaderConfig", [(name, object) for name in fields])(**fields)


@pytest.mark.parametrize(
    ("a3_sinks", "expected"),
    [([True], (False, True)), ([False], (True, False)), ([True, False], (False, False))],
)
def test_mla_provider_requires_uniform_draft_groups(monkeypatch, a3_sinks, expected):
    from vllm_ascend.attention.mla_v1 import AscendMLABackend

    monkeypatch.setattr(AscendMLABackend, "get_impl_cls", staticmethod(lambda: object))
    groups = [
        AttentionGroup(
            AscendMLABackend,
            ["draft"],
            MagicMock(),
            0,
            metadata_builders=[SimpleNamespace(flashmla_state=object(), use_a3_mla_sink=sink)],
        )
        for sink in a3_sinks
    ]
    assert dflash_module.detect_draft_attn_architecture([groups]) == ("MLA", *expected)


@pytest.mark.parametrize(
    "target_model_type,device,fa3_installed,expected_backend",
    [
        ("glm_moe_dsa", "A5", False, "fa_v1.AscendFlashAttentionBackend"),
        ("glm5_next_text", "A5", False, "fa_v1.AscendFlashAttentionBackend"),
        ("qwen4_exp", "A5", False, "fa_v1.AscendFlashAttentionBackend"),
        # Exercise FA3 routing by architecture when the text config has no model type.
        (None, "A3", True, "flash_attention_v3.AscendFlashAttentionBackend"),
        ("qwen4_exp", "A3", False, "attention_v1.AscendAttentionBackend"),
    ],
)
@pytest.mark.parametrize("causal", [False, True])
def test_v2_loader_selects_flash_attn_and_restores_target_context(
    monkeypatch, causal, target_model_type, device, fa3_installed, expected_backend
):
    from vllm.compilation import backends
    from vllm.config import AttentionConfig, CacheConfig, set_current_vllm_config
    from vllm.v1.attention import selector as selector_module
    from vllm.v1.attention.selector import AttentionSelectorConfig
    from vllm.v1.worker.gpu.spec_decode.dflash import utils as loader

    from vllm_ascend import platform
    from vllm_ascend.attention import backend_selector
    from vllm_ascend.device.hardware import AscendDeviceType
    from vllm_ascend.device.hardware_profile import get_hardware_profile

    target_config = SimpleNamespace(
        runner_type="generate",
        dtype=torch.bfloat16,
        hf_text_config=SimpleNamespace(model_type=target_model_type),
        hf_config=SimpleNamespace(architectures=["Qwen4ExpForConditionalGeneration"] if device == "A3" else []),
    )
    draft_config = SimpleNamespace(
        architectures=["DFlash2DraftModel"],
        dtype=torch.bfloat16,
        hf_config=SimpleNamespace(num_hidden_layers=6, is_causal=causal),
    )
    spec = SimpleNamespace(
        method="dflash",
        target_model_config=target_config,
        draft_model_config=draft_config,
        enforce_eager=True,
        attention_backend=None,
        kv_cache_dtype="auto",
        apply_draft_eplb_overrides=lambda config: config,
    )
    # Keep the real loader's config cloning, causality and model-tag scopes.
    config = _loader_config(
        model_config=target_config,
        speculative_config=spec,
        attention_config=AttentionConfig(),
        cache_config=CacheConfig(cache_dtype="fp8"),
        load_config=object(),
        parallel_config=SimpleNamespace(pipeline_parallel_size=1, decode_context_parallel_size=1),
        quant_config=None,
    )
    draft_model = SimpleNamespace(model=object(), config=draft_config.hf_config)
    target_model = SimpleNamespace(model=object())
    monkeypatch.setattr(loader, "get_draft_load_config", lambda _: config.load_config)
    monkeypatch.setattr(
        "vllm.v1.worker.gpu.spec_decode.utils.get_pp_group",
        lambda: SimpleNamespace(world_size=1),
        raising=False,
    )
    monkeypatch.setattr(loader, "maybe_share_target_embed", lambda *_: None)
    monkeypatch.setattr(loader, "get_target_lm_head", lambda *_: None)
    profile = get_hardware_profile(AscendDeviceType[device])
    monkeypatch.setattr(backend_selector, "get_current_hardware_profile", lambda: profile)
    monkeypatch.setattr(
        backend_selector, "util", SimpleNamespace(find_spec=lambda _: object() if fa3_installed else None)
    )
    monkeypatch.setattr(backend_selector, "_validate_fa3_backend", lambda *_: False)
    monkeypatch.setattr("vllm.platforms.current_platform", platform.NPUPlatform)
    monkeypatch.setattr(selector_module, "resolve_obj_by_qualname", lambda path: path)
    select = selector_module._cached_get_attn_backend
    target_selector = AttentionSelectorConfig(
        head_size=128, block_size=128, dtype=torch.bfloat16, kv_cache_dtype="fp8", use_mla=True, use_sparse=True
    )
    initial_tag = backends.model_tag

    def get_model(*, vllm_config, model_config):
        assert model_config is draft_config
        assert vllm_config.model_config is target_config
        assert vllm_config.cache_config.cache_dtype == "auto"
        assert vllm_config.attention_config.use_non_causal is (not causal)
        assert backends.model_tag == "dflash_head"
        selector = target_selector._replace(
            use_mla=False, use_sparse=False, kv_cache_dtype="auto", use_non_causal=not causal
        )
        with set_current_vllm_config(vllm_config), patch.dict(sys.modules, {"flash_attn_npu_3": MagicMock()}):
            assert select(None, selector) == f"vllm_ascend.attention.{expected_backend}"
        return draft_model

    monkeypatch.setattr(loader, "get_model", get_model)
    speculator = AscendDFlash2Speculator.__new__(AscendDFlash2Speculator)
    speculator.vllm_config = config
    select.cache_clear()
    try:
        with set_current_vllm_config(config):
            assert select(None, target_selector) == "vllm_ascend.attention.sfa_v1.AscendSFABackend"
            assert speculator.load_draft_model(target_model, set()) is draft_model
            assert backends.model_tag == initial_tag
            assert select(None, target_selector) == "vllm_ascend.attention.sfa_v1.AscendSFABackend"
        assert config.model_config is target_config
        assert config.cache_config.cache_dtype == "fp8"
        assert not config.attention_config.use_non_causal
        assert select.cache_info().currsize == 2
    finally:
        select.cache_clear()


if vllm_version_is("0.35.0"):

    @pytest.mark.parametrize(
        "source,artifact_format,pp_size,use_mix",
        [
            (None, "sglang", 1, True),
            ("", "sglang", 1, True),
            ("hc_mix", None, 1, True),
            ("block_input", "sglang", 1, False),
            ("block_input", "sglang", 2, False),
            (None, "other", 1, False),
            ("hc_mean", "sglang", 1, False),
            (None, None, 1, False),
        ],
    )
    def test_qwen4_exp_legacy_dflash2_capture(monkeypatch, source, artifact_format, pp_size, use_mix):
        from vllm_ascend.models.qwen4_exp import model

        hf_config = SimpleNamespace()
        if source is not None:
            hf_config.aux_hidden_state = source
        if artifact_format is not None:
            hf_config.specforge_artifact = {"format": artifact_format}
        config = SimpleNamespace(
            parallel_config=SimpleNamespace(
                pipeline_parallel_size=pp_size, prefill_context_parallel_size=1, use_ubatching=False
            ),
            speculative_config=SimpleNamespace(
                method="dflash",
                draft_model_config=SimpleNamespace(architectures=["DFlash2DraftModel"], hf_config=hf_config),
            ),
        )
        base = model.AscendQwen4ExpModel.__mro__[1]

        class Attention(torch.nn.Module):
            def forward(self, *, hidden_states, **kwargs):
                return hidden_states

        def init_layers(self, **kwargs):
            torch.nn.Module.__init__(self)
            self.config = SimpleNamespace(num_hidden_layers=2)
            self.start_layer, self.end_layer = 0, 2
            self.use_hc_sequence_parallel = False
            self.layers = torch.nn.ModuleList([torch.nn.Module(), torch.nn.Module()])
            self.layers[0].linear_attn = Attention()
            self.layers[1].self_attn = Attention()

        def forward(self, input_ids, positions, **kwargs):
            first = self.layers[0].linear_attn(hidden_states=input_ids + 1)
            second = self.layers[1].self_attn(hidden_states=first + 2, positions=positions)
            return second + 4

        monkeypatch.setattr(base, "__init__", init_layers)
        monkeypatch.setattr(base, "forward", forward)
        monkeypatch.setattr(model, "get_pp_group", lambda: SimpleNamespace(is_first_rank=True, is_last_rank=True))
        if source == "block_input":
            with pytest.raises(ValueError, match="aux_hidden_state"):
                model.AscendQwen4ExpModel(vllm_config=config)
            return
        net = model.AscendQwen4ExpModel(vllm_config=config)
        net._set_aux_hidden_state_layers((0, 1, 2))
        x = torch.ones(1, 1)
        if not use_mix:
            mean = (x, [x])
            monkeypatch.setattr(net, "_forward_with_dflash2_aux", lambda *args, **kwargs: mean)
            assert net.forward(x, torch.arange(1)) is mean
            return
        net._set_aux_hidden_state_layers((0, 1, 2))
        sample, aux = net.forward(x, torch.arange(1))
        torch.testing.assert_close(aux, [x + 1, x + 3, sample])
        torch.testing.assert_close(sample, x + 7)
        net._set_aux_hidden_state_layers(())
        torch.testing.assert_close(net.forward(x, torch.arange(1)), sample)

    def test_qwen4_exp_incomplete_draft_config():
        from vllm_ascend.models.qwen4_exp import model

        assert model._dflash2_aux_source(SimpleNamespace()) is None
        draft = SimpleNamespace(architectures=["DFlash2DraftModel"])
        config = SimpleNamespace(
            speculative_config=SimpleNamespace(method="dflash", draft_model_config=draft),
            parallel_config=SimpleNamespace(pipeline_parallel_size=1),
        )
        assert model._dflash2_aux_source(config) == "hc_mean"
        draft.architectures = ["OtherDraft"]
        assert model._dflash2_aux_source(config) is None

    @pytest.mark.parametrize(
        "source,bounds,taps,counts,sp",
        [
            ("hc_mix", (0, 2, 4), (0, 2, 4), (1, 2), False),
            ("hc_mean", (0, 2, 4), (0, 2, 4), (2, 1), True),
            ("hc_mix", (0, 2, 4, 6), (1, 4), (1, 0, 1), True),
            ("hc_mean", (0, 2, 4, 6), (1, 3), (1, 1, 0), False),
            (None, (0, 20, 40), (20, 24, 28, 32, 36), (0, 5), False),
        ],
    )
    def test_qwen4_dflash2_pp_relay(monkeypatch, source, bounds, taps, counts, sp):
        import vllm.distributed.parallel_state as parallel_state
        from vllm.v1.worker.gpu.pp_utils import PPHandler
        from vllm.v1.worker.gpu.spec_decode.eagle.eagle3_utils import get_eagle3_aux_layers_from_config

        from vllm_ascend.models.qwen4_exp import model

        class Attention(torch.nn.Module):
            def forward(self, *, hidden_states):
                return hidden_states

        class Layer(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.self_attn = Attention()
                self.mlp_hyper_connection = SimpleNamespace(combine=lambda x, out, inj: x)

            def forward(self, hidden_states, **kwargs):
                local = hidden_states[:, :1] + 10
                y = self.self_attn(hidden_states=gather(local)[:3] if sp else local)
                return hidden_states + 1, y, None

        def init_layers(self, **kwargs):
            torch.nn.Module.__init__(self)
            self.config = SimpleNamespace(num_hidden_layers=bounds[-1], hc_count=2, hidden_size=1)
            self.start_layer, self.end_layer = start, end
            self.use_hc_sequence_parallel = sp
            self._mtp_hidden_buffer = None
            self.vocab_size = 8
            self.embed_tokens = torch.nn.Identity() if group.is_first_rank else model.PPMissingLayer()
            self.layers = torch.nn.ModuleList(
                Layer() if start <= i < end else model.PPMissingLayer() for i in range(bounds[-1])
            )
            self.hyper_connection_mixer = SimpleNamespace(
                combine_and_mix=lambda x, out, inj: (x, x[:, :1] + 100, None),
                mix=lambda x: (x, x[:, :1] + 100, None),
            )

        hf = SimpleNamespace(aux_hidden_state=source, specforge_artifact={"format": "sglang"})
        spec = SimpleNamespace(
            method="dflash", draft_model_config=SimpleNamespace(architectures=["DFlash2DraftModel"], hf_config=hf)
        )
        if source is None:
            hf.dflash_config = {"target_layer_ids": [19, 23, 27, 31, 35]}
            assert get_eagle3_aux_layers_from_config(spec) == taps
        config = SimpleNamespace(
            parallel_config=SimpleNamespace(
                pipeline_parallel_size=len(counts), prefill_context_parallel_size=1, use_ubatching=False
            ),
            speculative_config=spec,
        )
        monkeypatch.setattr(model.AscendQwen4ExpModel.__mro__[1], "__init__", init_layers)
        monkeypatch.setattr(parallel_state, "model_parallel_is_initialized", lambda: True)
        monkeypatch.setattr(model, "spec_decode_needs_target_embed", lambda _: group.is_last_rank)
        monkeypatch.setattr(model, "VocabParallelEmbedding", lambda *a, **kw: torch.nn.Identity())

        # Simulate two SP shards with a padded fourth token.
        def gather(local):
            return torch.cat((local, local), dim=0)

        if sp:
            for mod in (model, model.upstream_model):
                monkeypatch.setattr(mod, "sp_shard", lambda value: value[:2])
                monkeypatch.setattr(mod, "sp_all_gather", gather)
        x = torch.tensor([[1.0], [2.0], [1.0]])
        incoming = None
        for rank, (start, end) in enumerate(zip(bounds[:-1], bounds[1:])):
            group = SimpleNamespace(world_size=len(counts), is_first_rank=rank == 0, is_last_rank=end == bounds[-1])
            for mod in (model, model.upstream_model, parallel_state):
                monkeypatch.setattr(mod, "get_pp_group", lambda group=group: group)
            net = model.AscendQwen4ExpModel(vllm_config=config)
            assert net.supports_aux_hidden_states_over_pp
            net._set_aux_hidden_state_layers(taps)
            handler = object.__new__(PPHandler)
            handler.upstream_aux_keys, handler.local_aux_keys = net.aux_hidden_state_slot_keys()
            handler.num_aux_hidden_states = len(taps)
            assert len(handler.upstream_aux_keys) == sum(counts[:rank])
            result = net.forward(
                None, torch.arange(len(x)), intermediate_tensors=incoming, inputs_embeds=x if rank == 0 else None
            )
            if not group.is_last_rank:
                assert len(handler.local_aux_keys) == counts[rank]
                incoming = handler.relay_aux_hidden_states(incoming, result)
            else:
                assert isinstance(net.embed_tokens, torch.nn.Identity)
                sample, aux = handler.add_upstream_aux_hidden_states(incoming, result)
                expected = [x + i if source == "hc_mean" else x + i + 10 for i in taps]
                if source != "hc_mean" and taps[-1] == bounds[-1]:
                    expected[-1] = sample
                torch.testing.assert_close(aux, expected)
                torch.testing.assert_close(sample, x + bounds[-1] + 100)


if not vllm_version_is("0.35.0"):

    def test_qwen4_dflash2_pp_uses_native_capability(monkeypatch):
        from vllm_ascend.models.qwen4_exp import model

        base = model.AscendQwen4ExpModel.__mro__[1]

        def init_layers(self, **kwargs):
            torch.nn.Module.__init__(self)
            self.start_layer = self.end_layer = 0
            self.layers = torch.nn.ModuleList()

        monkeypatch.setattr(base, "__init__", init_layers)
        draft = SimpleNamespace(
            architectures=["DFlash2DraftModel"], hf_config=SimpleNamespace(specforge_artifact={"format": "sglang"})
        )
        config = SimpleNamespace(
            parallel_config=SimpleNamespace(
                pipeline_parallel_size=2, prefill_context_parallel_size=1, use_ubatching=False
            ),
            speculative_config=SimpleNamespace(method="dflash", draft_model_config=draft),
        )
        net = model.AscendQwen4ExpModel(vllm_config=config)
        assert not net._use_dflash2_hc_mix
        assert net.supports_aux_hidden_states_over_pp == base.supports_aux_hidden_states_over_pp

    @pytest.mark.parametrize(
        "source,layers,expected",
        [
            ("hc_mean", (0,), [1.0]),
            ("hc_mean", (1,), [7.0]),
            ("hc_mix", (1,), [15.0]),
            ("hc_mean", (0, 1, 2), [1.0, 7.0, 4.0]),
            ("hc_mix", (0, 1, 2), [11.0, 15.0, 13.0]),
        ],
    )
    def test_qwen4_exp_dflash2_aux_hidden_states(monkeypatch, source, layers, expected):
        from vllm_ascend.models.qwen4_exp import model

        group = SimpleNamespace(is_first_rank=True, is_last_rank=True)
        monkeypatch.setattr(model, "get_pp_group", lambda: group)
        monkeypatch.setattr(model.upstream_model, "get_pp_group", lambda: group)
        net = object.__new__(model.AscendQwen4ExpModel)
        torch.nn.Module.__init__(net)
        net.config = SimpleNamespace(hc_count=2, hidden_size=1, num_hidden_layers=2)
        net.use_hc_sequence_parallel = False
        net._mtp_hidden_buffer = None
        net.start_layer, net.end_layer = 0, 2

        # DeepStack adds 3 to both streams before the second layer.
        # Its mean is 7, while the mixed input is (2 + 3) + 10 = 15.
        streams = torch.tensor([[2.0, 6.0]])

        def decode(*, hidden_states, return_aux_hidden_state=False, **kwargs):
            result = (streams, torch.ones(1, 1), torch.ones(1, 1))
            return (*result, hidden_states[:, :1] + 10) if return_aux_hidden_state else result

        layer = MagicMock(side_effect=decode)
        layer.mlp_hyper_connection.combine.return_value = streams
        net.layers = [layer, layer]
        net.hyper_connection_mixer = MagicMock()
        net.hyper_connection_mixer.mix.return_value = (streams, torch.tensor([[13.0]]), None)
        net.hyper_connection_mixer.combine_and_mix.return_value = net.hyper_connection_mixer.mix.return_value
        net._aux_hidden_state_source = source
        net.aux_hidden_state_layers = layers
        result = net.forward(
            None,
            torch.arange(1),
            inputs_embeds=torch.ones(1, 1),
            deepstack_input_embeds={"deepstack_input_embeds_0": torch.tensor([[3.0]])},
        )
        assert isinstance(result, tuple)
        output, aux = result
        torch.testing.assert_close(output, torch.tensor([[13.0]]))
        assert isinstance(aux, list)
        torch.testing.assert_close(aux, [torch.tensor([[value]]) for value in expected])

    def test_dflash2_bf16_draft_shares_fp16_target_head(monkeypatch):
        from vllm.config import AttentionConfig
        from vllm.v1.worker.gpu.spec_decode.dflash import utils as loader

        target_config = SimpleNamespace(dtype=torch.float16)
        draft_config = SimpleNamespace(dtype=torch.bfloat16, hf_config=SimpleNamespace(num_hidden_layers=1))
        spec = SimpleNamespace(
            draft_model_config=draft_config,
            attention_backend=None,
            kv_cache_dtype=None,
            apply_draft_eplb_overrides=lambda config: config,
        )
        config = _loader_config(
            model_config=target_config,
            speculative_config=spec,
            attention_config=AttentionConfig(),
            cache_config=None,
            load_config=None,
        )
        target = torch.nn.Module()
        target.lm_head = torch.nn.Linear(2, 2, bias=False, dtype=torch.float16)
        draft = torch.nn.Module()
        draft.model = torch.nn.Module()
        draft.config = draft_config.hf_config

        def get_model(*, vllm_config, model_config):
            assert vllm_config.model_config is not target_config
            assert vllm_config.model_config.dtype == model_config.dtype == torch.bfloat16
            return draft

        monkeypatch.setattr(loader, "get_draft_load_config", lambda _: None)
        monkeypatch.setattr(loader, "get_model", get_model)
        speculator = AscendDFlash2Speculator.__new__(AscendDFlash2Speculator)
        speculator.vllm_config = config
        speculator.model = speculator.load_draft_model(target, set())
        assert config.model_config is target_config
        assert target_config.dtype == torch.float16
        assert draft.lm_head is target.lm_head

        # Only the shared head takes FP16. The selector still consumes BF16 draft states.
        speculator.num_speculative_steps = speculator.top_k = 1
        speculator.num_query_per_req = 2
        speculator.sample_indices = torch.tensor([1])
        speculator.input_buffers = SimpleNamespace(input_ids=torch.tensor([0, 1]))
        compute_candidates = MagicMock(return_value=(torch.tensor([[1]]), torch.ones(1, 1)))
        selector = MagicMock()
        draft.compute_candidates = compute_candidates
        draft.model.candidate_selector = selector
        hidden = torch.tensor([[0.0, 0.0], [1.0, 2.0]], dtype=torch.bfloat16)
        speculator._prepare_candidates(hidden, num_reqs=1)
        torch.testing.assert_close(compute_candidates.call_args.args[0], hidden[1:].half())
        torch.testing.assert_close(selector.call_args.args[2], hidden[1:].view(1, 1, 2))


@pytest.mark.parametrize("causal", [False, True])
def test_v2_flash_attn_uses_exact_lengths_after_rejection_and_reordering(monkeypatch, causal):
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor

    from vllm_ascend.attention.fa_v1 import (
        AscendFlashAttentionBackend,
        AscendFlashAttentionImpl,
        AscendFlashAttentionMetadataBuilder,
    )
    from vllm_ascend.core.kv_cache_compat import FullAttentionSpec, KVCacheGroupSpec

    num_query = 6
    layer_names = ["draft.layers.0", "draft.layers.1"]
    builder = AscendFlashAttentionMetadataBuilder.__new__(AscendFlashAttentionMetadataBuilder)
    builder.model_config = SimpleNamespace(runner_type="generate")
    builder.attn_mask_builder = SimpleNamespace(get_splitfuse_attn_mask=lambda: None)
    kv_spec = FullAttentionSpec(block_size=128, num_kv_heads=1, head_size=128, dtype=torch.bfloat16)
    group = AttentionGroup(
        backend=AscendFlashAttentionBackend,
        layer_names=layer_names,
        kv_cache_spec=kv_spec,
        kv_cache_group_id=0,
        metadata_builders=[builder],
    )
    speculator = AscendDFlash2Speculator.__new__(AscendDFlash2Speculator)
    speculator.arange_np = torch.arange(5, dtype=torch.int32).numpy()
    speculator.attn_architecture, speculator.use_flashmla, _ = dflash_module.detect_draft_attn_architecture([[group]])
    # vLLM main exposes max_model_len as a read-only view of vllm_config.
    speculator.vllm_config = SimpleNamespace(model_config=SimpleNamespace(max_model_len=1024))
    speculator.draft_max_seq_len = 1024
    speculator.dcp_size = 1
    speculator.input_buffers = SimpleNamespace(
        query_start_loc=torch.zeros(5, dtype=torch.int32),
        seq_lens=torch.zeros(4, dtype=torch.int32),
        positions=torch.zeros(4 * num_query, dtype=torch.int64),
    )
    speculator.draft_is_prefilling = torch.zeros(4, dtype=torch.bool)
    speculator.attn_groups = [[group]]
    speculator.kv_cache_config = KVCacheConfig(
        num_blocks=8,
        kv_cache_tensors=[],
        kv_cache_groups=[KVCacheGroupSpec(layer_names=layer_names, kv_cache_spec=kv_spec)],
    )
    speculator.block_tables = SimpleNamespace(
        input_block_tables=[torch.zeros(4, 8, dtype=torch.int32)],
        slot_mappings=torch.arange(4 * num_query, dtype=torch.int32).view(1, -1),
    )
    ops = SimpleNamespace(
        flash_attn_metadata=MagicMock(side_effect=lambda *_args, **_kwargs: torch.empty(16)),
        flash_attn=MagicMock(side_effect=lambda query, *_args, **_kwargs: (query, None)),
    )
    monkeypatch.setitem(sys.modules, "cann_ops_transformer.ops", ops)
    impl = AscendFlashAttentionImpl.__new__(AscendFlashAttentionImpl)
    impl.num_heads, impl.num_kv_heads, impl.head_size, impl.sliding_window = 8, 1, 128, None
    impl.vllm_config = SimpleNamespace(cache_config=SimpleNamespace(kv_cache_layout="LBHNC"))
    impl.sinks, impl.scale = None, 128**-0.5
    builder.num_heads, builder.num_kv_heads, builder.head_size = 8, 1, 128
    builder.sliding_window, builder.layout_kv = None, "PA_BNBD"
    builder.plan_buffer = None
    impl.key_cache = impl.value_cache = torch.empty(0)
    upper_bounds = torch.zeros(4, dtype=torch.int32)
    # Reuse buffer addresses while requests are reordered, rejected and removed.
    for step, (lengths, order, rejected, padded) in enumerate(
        [([100, 200], [0, 1], [0, 2], 3), ([210, 110], [1, 0], [3, 1], 2), ([220], [1], [4], 2)], start=1
    ):
        num_reqs = len(lengths)
        upper_bounds.zero_()
        upper_bounds[:num_reqs] = torch.tensor(lengths, dtype=torch.int32) + 20
        seq_lens = speculator.input_buffers.seq_lens
        seq_lens.zero_()
        exact_lengths = torch.tensor(lengths, dtype=torch.int32) - torch.tensor(rejected, dtype=torch.int32)
        seq_lens[:num_reqs].copy_(exact_lengths)
        boundaries = speculator.input_buffers.query_start_loc
        boundaries.fill_(num_reqs * num_query)
        boundaries[: num_reqs + 1].copy_(torch.arange(num_reqs + 1, dtype=torch.int32) * num_query)
        speculator.block_tables.input_block_tables[0][:num_reqs, 0] = torch.tensor(order, dtype=torch.int32)
        desc = BatchExecutionDescriptor(cg_mode=CUDAGraphMode.NONE, num_tokens=padded * num_query, num_reqs=padded)

        def forbid_host_lengths(*_args, **_kwargs):
            raise AssertionError("exact draft lengths must remain on device")

        with monkeypatch.context() as no_host:
            for operation in ("tolist", "item", "cpu"):
                no_host.setattr(torch.Tensor, operation, forbid_host_lengths)
            metadata_by_layer = speculator._build_uniform_attn_metadata(
                batch_desc=desc,
                num_reqs=num_reqs,
                num_query_per_req=num_query,
                seq_lens_cpu_upper_bound=upper_bounds,
                step=num_query,
                causal={0: causal},
            )
            metadata = metadata_by_layer[layer_names[0]]
            query = torch.zeros(padded * num_query, 8, 128, dtype=torch.bfloat16)
            output = torch.empty_like(query)
            for name in layer_names:
                assert metadata_by_layer[name] is metadata
                impl.forward_impl(query, None, None, None, metadata, output)
        assert metadata.num_actual_tokens == num_reqs * num_query
        assert metadata.causal is causal
        assert metadata.seq_lens_gpu.data_ptr() == seq_lens.data_ptr()
        assert ops.flash_attn_metadata.call_count == step
        assert ops.flash_attn.call_count == step * len(layer_names)
        attrs = ops.flash_attn_metadata.call_args.kwargs
        expected_lengths = torch.ones(padded, dtype=torch.int32)
        expected_lengths[:num_reqs] = exact_lengths
        torch.testing.assert_close(attrs["seqused_kv"], expected_lengths)
        torch.testing.assert_close(attrs["cu_seqlens_q"], boundaries[: padded + 1])
        torch.testing.assert_close(metadata.block_tables[:num_reqs, 0], torch.tensor(order, dtype=torch.int32))


def test_patch_swaps_upstream_selector_walk_kernel():
    import vllm.v1.worker.gpu.spec_decode.dflash2.speculator as upstream

    import vllm_ascend.patch.worker.patch_dflash_speculator  # noqa: F401

    assert upstream._selector_walk_kernel is _selector_walk_kernel_ascend


def test_registered_dflash2_model_resolves_dflash2_speculator_config_and_routes(monkeypatch, tmp_path):
    """Registered Ascend DFlash2 model resolves DFlash2SpeculatorConfig and routes to AscendDFlash2Speculator."""
    from vllm import ModelRegistry
    from vllm import envs as vllm_envs
    from vllm.config import SpeculativeConfig
    from vllm.model_executor.models import registry as registry_mod
    from vllm.v1.worker.gpu.spec_decode.dflash2.config import DFlash2SpeculatorConfig

    from vllm_ascend.feature_validation import _validate_speculative_watermarking
    from vllm_ascend.models import register_model
    from vllm_ascend.models.qwen3_dflash2 import DFlash2Qwen3ForCausalLM

    monkeypatch.setattr(ModelRegistry, "models", ModelRegistry.models.copy())
    monkeypatch.setenv("VLLM_CACHE_ROOT", str(tmp_path))
    monkeypatch.setattr(vllm_envs, "VLLM_CACHE_ROOT", str(tmp_path), raising=False)
    monkeypatch.setattr(registry_mod, "_run_in_subprocess", lambda fn: fn())
    if hasattr(registry_mod._try_load_model_cls, "cache_clear"):
        registry_mod._try_load_model_cls.cache_clear()

    register_model()

    model_config = SimpleNamespace(
        model="/test/DFlash2DraftModel",
        model_impl="vllm",
        convert_type="none",
        runner_type="generate",
        trust_remote_code=False,
        _get_transformers_backend_cls=lambda: "TransformersForCausalLM",
    )
    resolved_cls, resolved_arch = ModelRegistry.resolve_model_cls(["DFlash2DraftModel"], model_config)
    assert resolved_arch == "DFlash2DraftModel"
    assert resolved_cls is DFlash2Qwen3ForCausalLM

    model_info, inspected_arch = ModelRegistry.inspect_model_cls(["DFlash2DraftModel"], model_config)
    assert inspected_arch == "DFlash2DraftModel"

    assert model_info.speculator_config_class == "vllm.v1.worker.gpu.spec_decode.dflash2.config.DFlash2SpeculatorConfig"

    speculative = object.__new__(SpeculativeConfig)
    speculative.method = "dflash"
    speculative.custom_method = None
    speculative.enforce_eager = False
    speculative.draft_model_config = SimpleNamespace(
        speculator_config_class=model_info.speculator_config_class,
        architectures=["DFlash2DraftModel"],
    )
    assert type(speculative.speculator_config) is DFlash2SpeculatorConfig
    if vllm_version_is("0.35.0"):
        assert speculative.speculator_config.supports_watermarking is False
    else:
        assert speculative.speculator_config.supports_watermarking is True
    assert speculative.speculator_config.speculator_class == (
        "vllm.v1.worker.gpu.spec_decode.dflash2.speculator.DFlash2Speculator"
    )

    speculative.draft_sample_method = "probabilistic"
    speculative.prefill_context_kv_only = False
    cfg = SimpleNamespace(speculative_config=speculative, watermark_config=object())
    with pytest.raises(ValueError, match="Watermarking with probabilistic speculative decoding"):
        _validate_speculative_watermarking(cfg)

    cfg.watermark_config = None
    _validate_speculative_watermarking(cfg)
    with (
        patch("vllm_ascend.worker.v2.spec_decode.dflash2.speculator.AscendDFlash2Speculator") as d2,
        patch("vllm_ascend.worker.v2.spec_decode.dflash.speculator.AscendDFlashSpeculator") as d1,
    ):
        assert init_speculator(cfg, torch.device("cpu")) is d2.return_value
        d2.assert_called_once_with(cfg, torch.device("cpu"))
        d1.assert_not_called()


@pytest.mark.parametrize(
    "upstream_class,speculator_path",
    [
        (
            "vllm.v1.worker.gpu.spec_decode.dflash2.speculator.DFlash2Speculator",
            "dflash2.speculator.AscendDFlash2Speculator",
        ),
        (
            "vllm.v1.worker.gpu.spec_decode.lilicorr.speculator.LiLiCorrSpeculator",
            "lilicorr.speculator.AscendLiLiCorrSpeculator",
        ),
    ],
)
def test_eager_speculator_keeps_target_compilation_and_graph_config(upstream_class, speculator_path):
    config = SimpleNamespace(
        speculative_config=SimpleNamespace(
            method="dflash", enforce_eager=True, speculator_config=SimpleNamespace(speculator_class=upstream_class)
        ),
        compilation_config=SimpleNamespace(
            mode=CompilationMode.VLLM_COMPILE, cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY
        ),
    )
    with patch(f"vllm_ascend.worker.v2.spec_decode.{speculator_path}") as draft:
        init_speculator(config, torch.device("cpu"))
    draft_config = draft.call_args.args[0]
    assert draft_config is not config
    assert draft_config.compilation_config is not config.compilation_config
    assert draft_config.compilation_config.mode == CompilationMode.NONE
    assert config.compilation_config.mode == CompilationMode.VLLM_COMPILE
    assert config.compilation_config.cudagraph_mode == CUDAGraphMode.FULL_DECODE_ONLY


def test_lilicorr_initializes_shared_runtime_once(monkeypatch):
    calls = []
    config = SimpleNamespace(hidden_size=4, dflash_config={"lilicorr_candidate_topk": 8})

    def initialize(self, vllm_config, device):
        calls.append((vllm_config, device))
        self.draft_model_config = SimpleNamespace(hf_config=config)
        self.max_num_reqs = 2
        self.num_speculative_steps = 7
        self.dtype = torch.float32

    monkeypatch.setattr(AscendDFlashSpeculator, "__init__", initialize)
    runtime_config, device = object(), torch.device("cpu")
    with patch("vllm.v1.worker.gpu.spec_decode.dflash2.speculator.CandidateSampler") as sampler:
        speculator = AscendLiLiCorrSpeculator(runtime_config, device)

    assert calls == [(runtime_config, device)]
    sampler.assert_called_once_with(2, 7, 8, device)
    assert speculator.anchor_hidden.shape == (2, 4)
    assert speculator.anchor_valid.shape == (2,)
    assert speculator.anchor_hidden.dtype == torch.float32
    assert speculator.anchor_valid.dtype == torch.bool
    assert speculator._speculator_name == "LiLiCorr"
    assert speculator._lmhead_tp_sample_draft_supported is False


def test_lilicorr_uses_ascend_dflash_runtime_hooks():
    assert issubclass(AscendLiLiCorrSpeculator, AscendDFlash2Speculator)
    assert AscendLiLiCorrSpeculator._build_attn_metadata is AscendDFlashSpeculator._build_attn_metadata
    assert AscendLiLiCorrSpeculator.propose is AscendDFlashSpeculator.propose
    assert "init_cudagraph_manager" in AscendLiLiCorrSpeculator.__dict__
    assert AscendLiLiCorrSpeculator._generate_draft is LiLiCorrSpeculator._generate_draft
    assert AscendLiLiCorrSpeculator._score_candidates is LiLiCorrSpeculator._score_candidates


@pytest.mark.parametrize("context_only", [False, True])
def test_lilicorr_draft_loading_with_lora_embedding(monkeypatch, context_only):
    from vllm.config import AttentionConfig, LoadConfig
    from vllm.lora.layers.vocab_parallel_embedding import VocabParallelEmbeddingWithLoRA
    from vllm.model_executor.layers.vocab_parallel_embedding import VocabParallelEmbedding
    from vllm.v1.worker.gpu.spec_decode.dflash import utils as loader

    def embedding():
        layer = VocabParallelEmbedding.__new__(VocabParallelEmbedding)
        torch.nn.Module.__init__(layer)
        layer.weight = torch.nn.Parameter(torch.zeros(8, 4))
        layer.embedding_dim = 4
        layer.shard_indices = SimpleNamespace(num_added_elements=0)
        return layer

    base = embedding()
    target = torch.nn.Module()
    target.model = torch.nn.Module()
    target.model.embed_tokens = VocabParallelEmbeddingWithLoRA(base)
    target.lm_head = embedding()
    draft = torch.nn.Module()
    draft.model = torch.nn.Module()
    draft.model.embed_tokens = draft.lm_head = None
    draft.config = SimpleNamespace(hidden_size=4, has_own_lm_head=False)
    draft.has_own_embed_tokens = draft.has_own_lm_head = False
    draft.post_process = MagicMock()
    monkeypatch.setattr(loader, "get_model", lambda **kwargs: draft)
    spec = SimpleNamespace(
        draft_model_config=SimpleNamespace(
            dtype=base.weight.dtype, hf_config=SimpleNamespace(dflash_config={}, num_hidden_layers=1)
        ),
        attention_backend=None,
        draft_load_config=None,
        kv_cache_dtype=None,
        apply_draft_eplb_overrides=lambda cfg: cfg,
    )
    proposer = AscendLiLiCorrSpeculator.__new__(AscendLiLiCorrSpeculator)
    proposer.context_kv_only = context_only
    proposer.vllm_config = _loader_config(
        speculative_config=spec,
        attention_config=AttentionConfig(),
        cache_config=None,
        load_config=LoadConfig(),
        model_config=SimpleNamespace(dtype=base.weight.dtype),
    )
    if context_only:
        assert proposer.load_draft_model(target, set()) is draft
        assert draft.model.embed_tokens is base
        draft.post_process.assert_called_once_with(proposer.vllm_config)
    else:
        with pytest.raises(ValueError, match="target input embedding"):
            proposer.load_draft_model(target, set())


@pytest.mark.parametrize("embedding_mode", [None, *VocabParallelMode])
@pytest.mark.parametrize("head_mode", [None, *VocabParallelMode])
def test_lilicorr_validates_selected_vocabulary_layouts(monkeypatch, embedding_mode, head_mode):
    speculator = AscendLiLiCorrSpeculator.__new__(AscendLiLiCorrSpeculator)
    speculator.context_kv_only = False
    embedding = SimpleNamespace(parallel_mode=embedding_mode)
    model = SimpleNamespace(lm_head=SimpleNamespace(parallel_mode=head_mode))
    target, layers = object(), {"target.0"}

    def load(self, target_model, target_attn_layer_names):
        assert target_model is target and target_attn_layer_names is layers
        self.target_embeddings = embedding
        return model

    monkeypatch.setattr(LiLiCorrSpeculator, "load_draft_model", load)
    unsupported = (VocabParallelMode.FINE_GRAINED, VocabParallelMode.PCP_X_TP)
    if embedding_mode in unsupported or head_mode in unsupported:
        component = "target embedding" if embedding_mode in unsupported else "candidate LM head"
        with pytest.raises(NotImplementedError, match=component):
            speculator.load_draft_model(target, layers)
    else:
        assert speculator.load_draft_model(target, layers) is model
        assert speculator.target_embeddings is embedding


@pytest.mark.parametrize("context_only,enforce_eager", [(False, True), (True, False), (False, False)])
def test_lilicorr_requires_enforce_eager(context_only, enforce_eager):
    speculator = AscendLiLiCorrSpeculator.__new__(AscendLiLiCorrSpeculator)
    speculator.context_kv_only = context_only
    speculator.speculative_config = SimpleNamespace(enforce_eager=enforce_eager)
    with patch.object(AscendDFlashSpeculator, "init_cudagraph_manager") as init:
        if context_only or enforce_eager:
            speculator.init_cudagraph_manager(CUDAGraphMode.FULL_DECODE_ONLY)
            init.assert_called_once_with(CUDAGraphMode.NONE)
        else:
            with pytest.raises(NotImplementedError, match="graph mode"):
                speculator.init_cudagraph_manager(CUDAGraphMode.FULL_DECODE_ONLY)
            init.assert_not_called()


def test_selector_scores_without_forward_context():
    speculator = AscendDFlash2Speculator.__new__(AscendDFlash2Speculator)
    speculator.num_query_per_req = 3
    speculator.input_buffers = SimpleNamespace(input_ids=torch.arange(9))
    candidates = torch.zeros(2, 2, 2, dtype=torch.int64)
    unary = torch.zeros(2, 2, 2)
    hidden = torch.zeros(2, 2, 4)
    scores = torch.zeros(2, 2, 2, 2)

    def select(candidate_ids, unary_logits, hidden_states, anchor_token_ids):
        assert not is_forward_context_available()
        assert candidate_ids is candidates
        assert unary_logits is unary
        assert hidden_states is hidden
        torch.testing.assert_close(anchor_token_ids, torch.tensor([0, 3]))
        return scores

    selector = MagicMock(side_effect=select)
    speculator.model = SimpleNamespace(model=SimpleNamespace(candidate_selector=selector))
    with override_forward_context(None):
        assert speculator._score_candidates(candidates, unary, hidden) is scores
    selector.assert_called_once()


@pytest.mark.parametrize("num_reqs_padded", [2, 4])
def test_dflash_metadata_spans_padded_queries(monkeypatch, num_reqs_padded):
    speculator = AscendDFlashSpeculator.__new__(AscendDFlashSpeculator)
    speculator.attn_architecture = "GQA"
    speculator.use_flashmla = False
    speculator.attn_backends = {name: AscendAttentionBackend for name in ("draft.0", "draft.1")}
    speculator.input_batch = SimpleNamespace(num_reqs=2)
    speculator.num_query_per_req = 3
    speculator.arange_np = np.arange(2 * 3 + 1, dtype=np.int32)
    speculator._group_causal = {0: False}
    seq_lens = torch.tensor([10, 20])
    metadata = {
        name: SimpleNamespace(
            actual_seq_lengths_q=[3, 6],
            seq_lens_list=[10, 20] + [0] * (num_reqs_padded - 1),
            seq_lens=torch.tensor([10, 20] + [0] * (num_reqs_padded - 1), dtype=torch.int32),
            seq_lens_cpu=torch.tensor([10, 20] + [0] * (num_reqs_padded - 1), dtype=torch.int32),
            block_tables=torch.arange((num_reqs_padded + 1) * 2, dtype=torch.int32).reshape(-1, 2),
        )
        for name in ("draft.0", "draft.1")
    }
    build = MagicMock(return_value=metadata)
    monkeypatch.setattr(DFlashSpeculator, "_build_attn_metadata", build)

    assert (
        speculator._build_uniform_attn_metadata(
            batch_desc=BatchExecutionDescriptor(
                cg_mode=CUDAGraphMode.FULL, num_tokens=num_reqs_padded * 3, num_reqs=num_reqs_padded
            ),
            num_reqs=2,
            num_query_per_req=3,
            seq_lens_cpu_upper_bound=seq_lens,
            step=3,
            causal=speculator._group_causal,
        )
        is metadata
    )
    assert speculator.draft_graph_replay_metadata is metadata

    kwargs = build.call_args.kwargs
    assert kwargs["num_reqs"] == 2
    assert kwargs["seq_lens_cpu_upper_bound"] is seq_lens
    assert kwargs["causal"] is speculator._group_causal
    assert kwargs["batch_desc"].cg_mode == CUDAGraphMode.FULL
    assert kwargs["batch_desc"].num_tokens == num_reqs_padded * 3
    assert kwargs["batch_desc"].num_reqs == num_reqs_padded
    for layer in metadata.values():
        assert layer.actual_seq_lengths_q == list(range(3, num_reqs_padded * 3 + 1, 3))
        assert layer.seq_lens_list == [10, 20] + [0] * (num_reqs_padded - 2)
        torch.testing.assert_close(layer.seq_lens, torch.tensor(layer.seq_lens_list, dtype=torch.int32))
        torch.testing.assert_close(layer.seq_lens_cpu, layer.seq_lens)
        torch.testing.assert_close(
            layer.block_tables, torch.arange(num_reqs_padded * 2, dtype=torch.int32).reshape(-1, 2)
        )


@pytest.mark.parametrize("num_reqs_padded", [1, 4])
def test_dflash_dummy_metadata_fits_draft_graph(monkeypatch, num_reqs_padded):
    from vllm.v1.worker.gpu.spec_decode import speculator as upstream_speculator

    speculator = AscendDFlashSpeculator.__new__(AscendDFlashSpeculator)
    speculator.attn_backends = {"draft": AscendAttentionBackend}
    speculator.attn_architecture = "GQA"
    speculator.use_flashmla = False
    speculator.input_batch = SimpleNamespace(num_reqs=8)
    speculator.num_query_per_req = 8
    speculator._group_causal = {0: False}
    speculator.arange_np = torch.arange(9, dtype=torch.int32).numpy()
    speculator.vllm_config = SimpleNamespace(model_config=SimpleNamespace(max_model_len=1024))
    speculator.draft_max_seq_len = 1024
    speculator.dcp_size = 1
    speculator.input_buffers = SimpleNamespace(
        query_start_loc=torch.arange(9, dtype=torch.int32) * 8,
        seq_lens=torch.zeros(8, dtype=torch.int32),
        positions=torch.arange(64),
    )
    speculator.draft_is_prefilling = torch.zeros(8, dtype=torch.bool)
    speculator.block_tables = SimpleNamespace(
        input_block_tables=[torch.zeros(8, 1, dtype=torch.int32)],
        slot_mappings=torch.zeros(1, 64, dtype=torch.int32),
    )
    speculator.attn_groups = []
    speculator.kv_cache_config = object()
    metadata = {
        "draft": SimpleNamespace(
            actual_seq_lengths_q=[],
            seq_lens_list=[18] + [0] * (num_reqs_padded - 1),
            seq_lens=torch.tensor([18] + [0] * (num_reqs_padded - 1), dtype=torch.int32),
            seq_lens_cpu=torch.tensor([18] + [0] * (num_reqs_padded - 1), dtype=torch.int32),
            block_tables=torch.zeros(num_reqs_padded, 1, dtype=torch.int32),
        )
    }
    build = MagicMock(return_value=metadata)
    monkeypatch.setattr(upstream_speculator, "build_attn_metadata", build)
    monkeypatch.setattr(dflash_module, "build_attn_metadata_wrapper", nullcontext)

    assert (
        speculator._build_uniform_attn_metadata(
            batch_desc=BatchExecutionDescriptor(
                cg_mode=CUDAGraphMode.FULL, num_tokens=num_reqs_padded * 8, num_reqs=num_reqs_padded
            ),
            num_reqs=1,
            num_query_per_req=8,
            seq_lens_cpu_upper_bound=torch.full((8,), 10),
            step=8,
            causal=speculator._group_causal,
        )
        is metadata
    )
    assert speculator.draft_graph_replay_metadata is metadata

    kwargs = build.call_args.kwargs
    assert kwargs["query_start_loc_cpu"].tolist() == [0] + [8] * num_reqs_padded
    assert kwargs["seq_lens_cpu_upper_bound"].tolist() == [18] + [0] * (num_reqs_padded - 1)
    assert kwargs["num_tokens"] == num_reqs_padded * 8 and kwargs["num_reqs"] == num_reqs_padded
    assert metadata["draft"].actual_seq_lengths_q == list(range(8, num_reqs_padded * 8 + 1, 8))
    assert speculator.input_batch.num_reqs == 8


@pytest.mark.parametrize("dummy_run,skip_attn", [(False, False), (True, False), (True, True)])
@pytest.mark.parametrize("pcp_enabled", [False, True])
def test_dflash_profiling_does_not_reuse_target_dp_counts(monkeypatch, dummy_run, skip_attn, pcp_enabled):
    speculator = AscendDFlashSpeculator.__new__(AscendDFlashSpeculator)
    speculator.pcp_manager = object.__new__(pcp_module.AscendPCPManager) if pcp_enabled else None
    speculator.draft_logits = None
    speculator.input_buffers = InputBuffers(8, 8, torch.device("cpu"))
    monkeypatch.setattr(
        "vllm.v1.worker.gpu.pcp_manager.get_pcp_group", lambda: SimpleNamespace(broadcast=lambda tensor, src: tensor)
    )
    monkeypatch.setattr(pcp_utils, "get_pcp_group", lambda: SimpleNamespace(world_size=1))
    batch = SimpleNamespace(num_reqs=8, idx_mapping=torch.arange(8))
    sync_state = SimpleNamespace(num_reqs=1)
    result = torch.zeros(8, 1, dtype=torch.int64)
    speculator.draft_graph_replay_metadata = {"previous_batch": object()}
    received = []

    def propose(self, *args, **kwargs):
        assert args[0] is batch
        assert self.draft_graph_replay_metadata is None
        assert args[12:14] == (dummy_run, skip_attn)
        received.append(args[11])
        return result

    monkeypatch.setattr(DFlashSpeculator, "propose", propose)
    # vLLM #60754 renamed `dp_sync` -> `dp_sync_state` on main.
    dp_sync_kwarg = "dp_sync_state"
    assert (
        speculator.propose(
            batch,
            *[None] * 10,
            **{dp_sync_kwarg: sync_state},
            dummy_run=dummy_run,
            skip_attn_for_dummy_run=skip_attn,
            is_profile=dummy_run and skip_attn,
        )
        is result
    )
    assert received == [None if pcp_enabled or (dummy_run and skip_attn) else sync_state]
    assert batch.num_reqs == 8


@pytest.mark.parametrize("active_layers", [None, {"draft.1"}])
def test_dflash_attention_uses_only_draft_layers_and_int32_slots(monkeypatch, active_layers):
    speculator = AscendDFlashSpeculator.__new__(AscendDFlashSpeculator)
    speculator.context_kv_only = False
    speculator.device = torch.device("cpu")
    speculator.max_num_tokens = 8
    speculator.draft_kv_cache_group_ids = [0, 1]
    speculator.draft_attn_layer_names = active_layers
    speculator.attn_groups = [[AttentionGroup(AscendAttentionBackend, ["draft.0", "draft.1"], MagicMock(), 0)]]
    speculator.model = SimpleNamespace()
    speculator.vllm_config = SimpleNamespace(cache_config=SimpleNamespace(block_size=128))
    backends = {name: object() for name in ("draft.0", "draft.1")}
    layers = {name: SimpleNamespace(get_attn_backend=lambda name=name: backends[name]) for name in backends}
    cache = SimpleNamespace(kv_cache_groups=[SimpleNamespace(layer_names=[name]) for name in backends])
    monkeypatch.setattr(DFlashSpeculator, "set_attn", MagicMock())
    monkeypatch.setattr(dflash_module, "get_layers_from_vllm_config", lambda *args: layers)

    speculator.set_attn(None, cache, None, None, None, kernel_block_sizes=[128])

    assert speculator.attn_backends == {
        name: backend for name, backend in backends.items() if active_layers is None or name in active_layers
    }
    assert speculator._context_slot_mappings.shape == (2, 8)
    assert speculator._context_slot_mappings.dtype == torch.int32
    assert torch.count_nonzero(speculator._context_slot_mappings) == 0


@pytest.mark.parametrize("windowed", [False, True], ids=["mla", "windowed_flashmla"])
def test_dflash_context_only_prefill_does_not_read_mla_builders(monkeypatch, windowed):
    layer_name = "draft.0"
    backend = dflash_module.AscendMLABackend
    group = AttentionGroup(
        backend=backend,
        layer_names=[layer_name],
        kv_cache_spec=MagicMock(),
        kv_cache_group_id=0,
        metadata_builders=[],
    )
    speculator = AscendDFlashSpeculator.__new__(AscendDFlashSpeculator)
    speculator.context_kv_only = True
    speculator.device = torch.device("cpu")
    speculator.max_num_tokens = 8
    speculator.draft_kv_cache_group_ids = [0]
    speculator.draft_attn_layer_names = {layer_name}
    speculator.attn_groups = [[group]]
    speculator.vllm_config = SimpleNamespace()
    speculator.model = SimpleNamespace(
        get_draft_kv_cache_layer_names=lambda: [layer_name],
        get_draft_attn_causal=lambda: [True],
    )
    impl = MagicMock(
        spec=dflash_module.AscendMLAImpl,
        sliding_window=128 if windowed else None,
        use_flashmla=windowed,
    )
    layer = SimpleNamespace(get_attn_backend=lambda: backend, impl=impl)
    cache = SimpleNamespace(kv_cache_groups=[SimpleNamespace(layer_names=[layer_name])])
    monkeypatch.setattr("vllm_ascend.attention.mla_v1.is_dcp_enabled", lambda: False)
    monkeypatch.setattr(DFlashSpeculator, "set_attn", MagicMock())
    monkeypatch.setattr(dflash_module, "get_layers_from_vllm_config", lambda *_args: {layer_name: layer})
    monkeypatch.setattr(dflash_module, "vllm_version_is", lambda _version: False)
    monkeypatch.setattr(dflash_module, "install_ascend_dflash_input_preparation", MagicMock())

    speculator.set_attn(None, cache, None, None, None, kernel_block_sizes=[128])

    assert speculator.attn_backends == {layer_name: backend}
    assert speculator.attn_architecture == "MLA"
    assert not speculator.use_flashmla
    assert not speculator.use_a3_mla_sink
    assert speculator._windowed_flashmla_builders == ()
