#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from vllm.v1.kv_cache_interface import AttentionSpec

from vllm_ascend.attention import utils as attention_utils
from vllm_ascend.attention.utils import (
    AscendCommonAttentionMetadata,
    _select_seq_lens,
    filter_chunked_req_indices,
    get_flashmla_ops,
    get_or_register_attention_buffer,
    get_quant_flashmla_ops,
)

NUM_REQS = 2
# Distinct values so the selected source (CPU mirror vs NPU tensor) is identifiable.
CPU_SEQ_LENS = torch.tensor([10, 20, 30], dtype=torch.int32)
NPU_SEQ_LENS = torch.tensor([99, 99, 99], dtype=torch.int32)


def test_get_flashmla_ops_returns_none_without_cann_module(monkeypatch):
    monkeypatch.setattr(attention_utils, "_has_flashmla_module", lambda: False)

    assert get_flashmla_ops() is None


def test_get_flashmla_ops_returns_none_when_ops_submodule_is_missing(monkeypatch):
    error = ModuleNotFoundError(
        "No module named 'cann_ops_transformer.ops'",
        name="cann_ops_transformer.ops",
    )
    import_module = MagicMock(side_effect=error)
    monkeypatch.setattr(attention_utils, "_has_flashmla_module", lambda: True)
    monkeypatch.setattr(attention_utils, "import_module", import_module)

    assert get_flashmla_ops() is None
    import_module.assert_called_once_with("cann_ops_transformer.ops")


def test_get_flashmla_ops_requires_both_callable_apis(monkeypatch):
    ops = SimpleNamespace(
        flash_mla=MagicMock(),
        flash_mla_metadata=None,
    )
    import_module = MagicMock(return_value=ops)
    monkeypatch.setattr(attention_utils, "_has_flashmla_module", lambda: True)
    monkeypatch.setattr(attention_utils, "import_module", import_module)

    assert get_flashmla_ops() is None


def test_get_flashmla_ops_returns_both_callable_apis(monkeypatch):
    attention_op = MagicMock()
    metadata_op = MagicMock()
    ops = SimpleNamespace(
        flash_mla=attention_op,
        flash_mla_metadata=metadata_op,
    )
    import_module = MagicMock(return_value=ops)
    monkeypatch.setattr(attention_utils, "_has_flashmla_module", lambda: True)
    monkeypatch.setattr(attention_utils, "import_module", import_module)

    assert get_flashmla_ops() == (attention_op, metadata_op)
    import_module.assert_called_once_with("cann_ops_transformer.ops")


def test_get_flashmla_ops_propagates_internal_import_failure(monkeypatch):
    error = ModuleNotFoundError("No module named 'internal_dependency'", name="internal_dependency")
    import_module = MagicMock(side_effect=error)
    monkeypatch.setattr(attention_utils, "_has_flashmla_module", lambda: True)
    monkeypatch.setattr(attention_utils, "import_module", import_module)

    with pytest.raises(ModuleNotFoundError, match="internal_dependency"):
        get_flashmla_ops()


def test_get_quant_flashmla_ops_requires_both_callable_apis(monkeypatch):
    attention_op = MagicMock()
    metadata_op = MagicMock()
    monkeypatch.setattr(attention_utils, "_has_flashmla_module", lambda: True)
    monkeypatch.setattr(
        attention_utils,
        "import_module",
        MagicMock(
            return_value=SimpleNamespace(
                quant_flash_mla=attention_op,
                quant_flash_mla_metadata=metadata_op,
            )
        ),
    )

    assert get_quant_flashmla_ops() == (attention_op, metadata_op)

    monkeypatch.setattr(
        attention_utils,
        "import_module",
        MagicMock(return_value=SimpleNamespace(quant_flash_mla=attention_op)),
    )
    assert get_quant_flashmla_ops() is None


def _common_attn_metadata() -> AscendCommonAttentionMetadata:
    return AscendCommonAttentionMetadata(
        query_start_loc=torch.tensor([0, 2, 5]),
        query_start_loc_cpu=torch.tensor([0, 2, 5]),
        seq_lens=NPU_SEQ_LENS,
        _seq_lens_cpu=CPU_SEQ_LENS,
        num_reqs=NUM_REQS,
        num_actual_tokens=5,
        max_query_len=3,
        max_seq_len=30,
        block_table_tensor=torch.zeros((NUM_REQS, 4), dtype=torch.int32),
        slot_mapping=torch.arange(5, dtype=torch.int32),
    )


def _spec_config(method: str, parallel_drafting: bool) -> MagicMock:
    spec_config = MagicMock()
    spec_config.parallel_drafting = parallel_drafting
    spec_config.speculator_config.parallel_drafting = parallel_drafting
    spec_config.use_dspark.return_value = method == "dspark"
    return spec_config


def _vllm_config(model_type: str) -> SimpleNamespace:
    return SimpleNamespace(
        model_config=SimpleNamespace(hf_text_config=SimpleNamespace(model_type=model_type)),
    )


def test_select_seq_lens_defaults_to_cpu_mirror() -> None:
    seq_lens = _select_seq_lens(_common_attn_metadata(), None, None, _vllm_config("glm5_next"))

    torch.testing.assert_close(seq_lens, CPU_SEQ_LENS[:NUM_REQS])


@pytest.mark.parametrize(
    ("method", "parallel_drafting", "model_type", "expected"),
    [
        # DSpark on the GLM5.2 family keeps the CPU seq_lens mirror.
        ("dspark", True, "glm5_next", CPU_SEQ_LENS[:NUM_REQS]),
        ("dspark", True, "glm_moe_dsa", CPU_SEQ_LENS[:NUM_REQS]),
        # DSpark on other models and other parallel-drafting methods (DFlash,
        # PARD draft_model) keep the NPU seq_lens.
        ("dspark", True, "qwen3", NPU_SEQ_LENS),
        ("dflash", True, "glm5_next", NPU_SEQ_LENS),
        ("draft_model", True, "glm5_next", NPU_SEQ_LENS),
        # Non-parallel spec decode keeps the CPU mirror.
        ("mtp", False, "glm5_next", CPU_SEQ_LENS[:NUM_REQS]),
    ],
)
def test_select_seq_lens_spec_decode(
    method: str,
    parallel_drafting: bool,
    model_type: str,
    expected: torch.Tensor,
) -> None:
    seq_lens = _select_seq_lens(
        _common_attn_metadata(),
        None,
        _spec_config(method, parallel_drafting),
        _vllm_config(model_type),
    )

    torch.testing.assert_close(seq_lens, expected)


@pytest.mark.parametrize(
    ("method", "model_type", "parallel_drafting", "expected"),
    [
        ("dspark", "qwen3", True, NPU_SEQ_LENS),
        ("dflash", "qwen3", True, NPU_SEQ_LENS),
        ("dspark", "glm5_next", True, CPU_SEQ_LENS[:NUM_REQS]),
        ("mtp", "qwen3", False, CPU_SEQ_LENS[:NUM_REQS]),
    ],
)
def test_select_seq_lens_reads_the_speculator_capability(
    method: str,
    model_type: str,
    parallel_drafting: bool,
    expected: torch.Tensor,
) -> None:
    # Every supported pin exposes the capability on the speculator config.
    spec_config = SimpleNamespace(
        speculator_config=SimpleNamespace(parallel_drafting=parallel_drafting),
        use_dspark=lambda: method == "dspark",
    )

    seq_lens = _select_seq_lens(_common_attn_metadata(), None, spec_config, _vllm_config(model_type))

    torch.testing.assert_close(seq_lens, expected)


def test_select_seq_lens_cross_attention_uses_npu_seq_lens() -> None:
    kv_cache_spec = AttentionSpec(block_size=16, num_kv_heads=8, head_size=128, dtype=torch.float16)
    common = _common_attn_metadata().replace(encoder_seq_lens=NPU_SEQ_LENS)

    # Cross-attention wins even under dspark + GLM5.2.
    seq_lens = _select_seq_lens(common, kv_cache_spec, _spec_config("dspark", True), _vllm_config("glm5_next"))

    assert seq_lens is NPU_SEQ_LENS


def test_get_or_register_attention_buffer() -> None:
    module_a = torch.nn.Module()
    module_b = torch.nn.Module()
    vllm_config = SimpleNamespace(
        compilation_config=SimpleNamespace(
            static_forward_context={
                "layer.a": module_a,
                "layer.b": module_b,
            }
        )
    )
    factory_call_count = 0

    def factory() -> torch.Tensor:
        nonlocal factory_call_count
        factory_call_count += 1
        return torch.tensor([1, 2, 3])

    buffer = get_or_register_attention_buffer(
        vllm_config,
        ["layer.a", "layer.b"],
        "_test_buffer",
        factory,
    )

    assert factory_call_count == 1
    assert module_a._buffers["_test_buffer"] is buffer
    assert module_b._buffers["_test_buffer"] is buffer
    assert "_test_buffer" not in module_a.state_dict()
    assert "_test_buffer" not in module_b.state_dict()


def test_filter_chunked_req_indices_empty_mask() -> None:
    indices = filter_chunked_req_indices(
        torch.tensor([2, 1, 3]),
        [False, False, False],
    )

    torch.testing.assert_close(indices, torch.empty(0, dtype=torch.long))


def test_filter_chunked_req_indices_mixed_mask() -> None:
    indices = filter_chunked_req_indices(
        torch.tensor([2, 1, 3]),
        [True, False, True],
    )

    torch.testing.assert_close(indices, torch.tensor([0, 1, 3, 4, 5]))


def test_is_dcp_enabled_tracks_active_target_and_draft_config(monkeypatch):
    target = SimpleNamespace(parallel_config=SimpleNamespace(decode_context_parallel_size=8))
    draft = SimpleNamespace(parallel_config=SimpleNamespace(decode_context_parallel_size=1))
    for config, expected in [(target, True), (draft, False), (target, True)]:
        monkeypatch.setattr(attention_utils, "get_current_vllm_config", lambda config=config: config)
        assert attention_utils.is_dcp_enabled() is expected
        assert attention_utils.is_dcp_enabled(draft) is False


@pytest.mark.parametrize("tag", ["dflash_head", "dspark_head"])
def test_pcp_draft_override_is_scoped_to_model_tag(monkeypatch, tag):
    from vllm.compilation.backends import set_model_tag

    config = SimpleNamespace(parallel_config=SimpleNamespace(prefill_context_parallel_size=2))
    monkeypatch.setattr(attention_utils, "get_current_vllm_config", lambda: config)
    with set_model_tag(tag):
        assert not attention_utils.is_pcp_enabled(config)
    assert attention_utils.is_pcp_enabled()


def test_select_seq_lens_deduplicates_device_to_host_sync_within_batch() -> None:
    class _FakeDeviceTensor:
        def __init__(self, vals: list[int], ptr: int, calls: list[int] | None = None) -> None:
            self._vals = list(vals)
            self._ptr = ptr
            self.device = SimpleNamespace(type="npu")
            self.shape = (len(vals),)
            self._calls = calls if calls is not None else [0]

        @property
        def to_cpu_calls(self) -> int:
            return self._calls[0]

        def data_ptr(self) -> int:
            return self._ptr

        def __getitem__(self, slc):
            return _FakeDeviceTensor(self._vals[slc], self._ptr, self._calls)

        def to(self, target: str) -> torch.Tensor:
            assert target == "cpu"
            self._calls[0] += 1
            return torch.tensor(self._vals, dtype=torch.int32)

    fake_npu = _FakeDeviceTensor([12, 34], ptr=0x1000)
    batch_cache: dict[tuple[int, int], torch.Tensor] = {}
    spec_cfg = _spec_config("dflash", True)
    vllm_cfg = _vllm_config("qwen3")

    # Simulate two KV cache groups sharing one build_attn_metadata() batch cache
    # (first call exercises the cache miss; second exercises the hit).
    results = []
    for _ in range(2):
        common = _common_attn_metadata()
        common.seq_lens = fake_npu  # type: ignore[assignment]
        common._synced_seq_lens_cpu = batch_cache
        results.append(_select_seq_lens(common, None, spec_cfg, vllm_cfg))

    assert fake_npu.to_cpu_calls == 1
    for res in results:
        torch.testing.assert_close(res, torch.tensor([12, 34], dtype=torch.int32))

    # Next decode step uses a fresh per-call cache and observes updated device values.
    fake_npu._vals[:] = [15, 38]
    next_step_common = _common_attn_metadata()
    next_step_common.seq_lens = fake_npu  # type: ignore[assignment]
    next_step_common._synced_seq_lens_cpu = {}
    next_res = _select_seq_lens(next_step_common, None, spec_cfg, vllm_cfg)
    assert fake_npu.to_cpu_calls == 2
    torch.testing.assert_close(next_res, torch.tensor([15, 38], dtype=torch.int32))


def test_dflash_aclgraph_run_fullgraph_honors_supports_decode_metadata_update(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm.v1.worker.gpu.spec_decode.dflash.cudagraph import DFlashCudaGraphManager

    from vllm_ascend.attention.fa_v1 import AscendFlashAttentionBackend
    from vllm_ascend.worker.v2.spec_decode.dflash.aclgraph import DFlashAclGraphManager

    class _CustomFlashSubclass(AscendFlashAttentionBackend):
        pass

    calls: list[object] = []

    def _fake_super_run(self, desc):
        calls.append(desc)
        return "replayed"

    monkeypatch.setattr(DFlashCudaGraphManager, "run_fullgraph", _fake_super_run)

    # 1) Backend declaring supports_decode_metadata_update=True bypasses FIA replay update.
    mgr = object.__new__(DFlashAclGraphManager)
    mgr.speculator = SimpleNamespace(
        supports_decode_metadata_update=True,
        attn_backends={"layer.0": object},
        draft_graph_replay_metadata=None,
    )
    mgr.graphs = {}
    assert mgr.run_fullgraph("desc_a") == "replayed"

    # 2) Subclass of AscendFlashAttentionBackend also takes the direct replay path.
    mgr2 = object.__new__(DFlashAclGraphManager)
    mgr2.speculator = SimpleNamespace(
        supports_decode_metadata_update=False,
        attn_backends={"layer.0": _CustomFlashSubclass},
        draft_graph_replay_metadata=None,
    )
    mgr2.graphs = {}
    assert mgr2.run_fullgraph("desc_b") == "replayed"

    # 3) Unattached speculator=None does not raise AttributeError.
    mgr3 = object.__new__(DFlashAclGraphManager)
    mgr3.speculator = None
    mgr3.graphs = {"desc_c": SimpleNamespace(tasks=())}
    assert mgr3.run_fullgraph("desc_c") == "replayed"

    assert calls == ["desc_a", "desc_b", "desc_c"]
