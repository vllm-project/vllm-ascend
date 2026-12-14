# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.

import json
from contextlib import nullcontext
from copy import copy, deepcopy
from dataclasses import replace as dataclass_replace
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
from vllm.compilation import backends
from vllm.config import (
    DeviceConfig,
    ModelConfig,
    ParallelConfig,
    SchedulerConfig,
    SpeculativeConfig,
    VllmConfig,
    replace,
)
from vllm.config.compilation import CUDAGraphMode
from vllm.platforms import current_platform
from vllm.v1.attention.backends.registry import AttentionBackendEnum
from vllm.v1.worker.gpu.dp_utils import DPSyncState, dispatch_cg_and_sync_dp
from vllm.v1.worker.gpu.spec_decode.eagle import utils as eagle_utils
from vllm.v1.worker.gpu.spec_decode.mtp.speculator import MTPSpeculator
from vllm.v1.worker.gpu.spec_decode.target_dependent_ar import speculator as target_speculator_module

from vllm_ascend._310p.worker.v2.spec_decode.mtp_speculator import AscendMTPSpeculator310
from vllm_ascend.ascend_config import AscendConfig, EplbConfig, SparseKVOffloadConfig
from vllm_ascend.attention.mla_v1 import AscendMLADecodeMetadata, AscendMLAMetadata
from vllm_ascend.patch.worker import patch_dspark
from vllm_ascend.platform import _fix_upstream_eplb_config
from vllm_ascend.worker.v2.spec_decode.eagle.speculator import AscendEagleSpeculator
from vllm_ascend.worker.v2.spec_decode.mtp.speculator import (
    AscendMTPSpeculator,
)
from vllm_ascend.worker.v2.spec_decode.multi_module_mtp.speculator import AscendMultiModuleMTPSpeculator
from vllm_ascend.worker.v2.spec_decode.pcp_utils import build_dspark_draft_config
from vllm_ascend.worker.v2.spec_decode.target_dependent_ar import (
    speculator as speculator_module,
)


@pytest.fixture(autouse=True)
def _stub_pp_group(monkeypatch):
    # v0.34.0's draft loader resolves the PP-safe load config via get_pp_group().
    monkeypatch.setattr(
        "vllm.v1.worker.gpu.spec_decode.utils.get_pp_group",
        lambda: SimpleNamespace(world_size=1),
        raising=False,
    )


@pytest.fixture(autouse=True)
def _stub_ascend_config(monkeypatch):
    # Speculators built through the real __init__ read the global ascend
    # config during the lmhead TP construction-time validation; the stub
    # reads as lmhead-off so validation no-ops.
    from vllm_ascend import ascend_config as _ascend_config_module

    monkeypatch.setattr(
        _ascend_config_module,
        "_ASCEND_CONFIG",
        SimpleNamespace(
            finegrained_tp_config=SimpleNamespace(lmhead_tensor_parallel_size=0),
            sparse_kv_offload_config=SimpleNamespace(enabled=False),
            ascend_compilation_config=object(),
            eplb_config=object(),
        ),
    )


def _fake_config_replace(config, **changes):
    values = vars(config).copy()
    values.update(changes)
    return SimpleNamespace(**values)


def _config(additional_config, pp_size=2):
    return SimpleNamespace(
        parallel_config=SimpleNamespace(pipeline_parallel_size=pp_size),
        additional_config=additional_config,
    )


@pytest.fixture
def eplb_worker_config(tmp_path):
    # Exercise real config validation without downloading metadata or weights.
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["DeepseekV3ForCausalLM"],
                "model_type": "deepseek_v3",
                "num_nextn_predict_layers": 1,
            }
        ),
        encoding="utf-8",
    )
    # Static capabilities avoid registry inspection in an NPU-dependent subprocess.
    model_info = SimpleNamespace(
        architecture="DeepseekV3ForCausalLM",
        is_text_generation_model=True,
        is_pooling_model=False,
        attn_type="decoder",
        default_seq_pooling_type=None,
        default_tok_pooling_type=None,
        score_type=None,
        supports_multimodal=False,
        supports_multimodal_raw_input_only=False,
        requires_raw_input_tokens=False,
        supports_multimodal_encoder_tp_data=False,
        supports_pp=True,
        has_inner_state=False,
        is_attention_free=False,
        is_hybrid=False,
        has_noops=False,
        supports_mamba_prefix_caching=False,
        supports_replayssm=False,
        supports_transcription=False,
        supports_transcription_only=False,
        supported_video_pruning_methods=(),
    )
    # Validate MRV2 PCP/EPLB config without requiring accelerator kernels on CPU.
    with (
        patch(
            "vllm.model_executor.models.ModelRegistry.inspect_model_cls",
            return_value=(model_info, model_info.architecture),
        ),
        patch("vllm.config.parallel.current_platform.is_cuda_alike", return_value=True),
    ):
        # Keep the model dtype float-compatible with the bfloat16 KV cache the
        # draft loader override below sets: vLLM main rejects a mismatched
        # explicit float KV dtype.
        model_config = ModelConfig(
            model=str(tmp_path), skip_tokenizer_init=True, dtype="bfloat16", enforce_eager=True, max_model_len=128
        )
        parallel_config = ParallelConfig(
            prefill_context_parallel_size=8,
            enable_expert_parallel=True,
            enable_eplb=True,
            distributed_executor_backend="mp",
        )
        # Mirror the runtime marker added by communicator auto-selection.
        parallel_config.eplb_config.__dict__["_vllm_ascend_eplb_auto_selected"] = True
        yield VllmConfig(
            model_config=model_config,
            parallel_config=parallel_config,
            speculative_config=SpeculativeConfig(
                method="mtp",
                num_speculative_tokens=2,
                target_model_config=model_config,
                target_parallel_config=parallel_config,
            ),
            scheduler_config=SchedulerConfig(
                max_model_len=128, max_num_batched_tokens=128, max_num_seqs=4, is_encoder_decoder=False
            ),
            device_config=DeviceConfig(device="cpu"),
        )


@pytest.fixture
def validate_eplb_on_cpu(monkeypatch):
    # The real platform hook skips Ascend validation for this fixture's CPU
    # device. Run the EPLB checks on the derived config during reconstruction,
    # in the same order as check_and_update_config.
    platform = current_platform
    original_check = platform.check_and_update_config

    def check_and_update_config(config):
        original_check(config)
        eplb_config = EplbConfig.from_additional_config((config.additional_config or {}).get("eplb_config", {}))
        ascend_config = AscendConfig(sparse_kv_offload_config=SparseKVOffloadConfig(), eplb_config=eplb_config)
        ascend_config.derive_and_validate(config)
        _fix_upstream_eplb_config(config, ascend_config)

    monkeypatch.setattr(platform, "check_and_update_config", check_and_update_config)


@pytest.mark.parametrize(
    ("tp_size", "pcp_size", "dp_size", "enabled", "redundant", "expected", "phase"),
    [
        (1, 8, 1, True, 0, False, "prefill"),
        (1, 8, 1, True, 0, False, "decode"),
        (1, 8, 1, True, 8, False, "prefill"),
        (2, 8, 1, True, 0, True, "prefill"),
        (2, 8, 1, True, 0, True, "decode"),
        (1, 8, 2, True, 0, True, "decode"),
        (2, 1, 1, True, 0, True, "prefill"),
        (1, 8, 1, False, 0, False, "all"),
    ],
)
def test_dspark_draft_eplb_policy(
    eplb_worker_config, validate_eplb_on_cpu, tp_size, pcp_size, dp_size, enabled, redundant, expected, phase
):
    config = replace(
        eplb_worker_config,
        parallel_config=replace(
            eplb_worker_config.parallel_config,
            tensor_parallel_size=tp_size,
            prefill_context_parallel_size=pcp_size,
            data_parallel_size=dp_size,
            enable_eplb=enabled,
            eplb_config=dataclass_replace(
                eplb_worker_config.parallel_config.eplb_config, num_redundant_experts=redundant
            ),
        ),
        additional_config={"eplb_config": {"load_collection_phase": phase, "stair_config": {"load_window_bins": 32}}},
    )
    original_additional_config = deepcopy(config.additional_config)
    draft = build_dspark_draft_config(config)
    # Upstream DFlash derives PCP=1 later; the Ascend builder keeps topology.
    assert draft.parallel_config.prefill_context_parallel_size == pcp_size
    assert (draft is config) == (pcp_size == 1)
    assert draft.parallel_config.enable_expert_parallel
    assert draft.parallel_config.enable_eplb == expected
    assert draft.parallel_config.eplb_config.num_redundant_experts == (redundant if expected else 0)
    assert draft.additional_config == config.additional_config == original_additional_config
    assert config.parallel_config.prefill_context_parallel_size == pcp_size
    assert config.parallel_config.enable_eplb == enabled
    assert config.parallel_config.eplb_config.num_redundant_experts == redundant


def test_dspark_draft_config_leaves_dcp_to_upstream(eplb_worker_config):
    """PCP=2/DCP=2 on TP=1 is valid for the target; the draft copy keeps it.

    Re-validating PCP=1 with DCP=2 on TP=1 would fail, so the Ascend builder
    must not change the PCP/DCP sizes; upstream DFlash derives them.
    """
    config = replace(
        eplb_worker_config,
        parallel_config=replace(
            eplb_worker_config.parallel_config,
            prefill_context_parallel_size=2,
            decode_context_parallel_size=2,
        ),
    )
    draft = build_dspark_draft_config(config)
    assert draft is not config
    assert draft.parallel_config.prefill_context_parallel_size == 2
    assert draft.parallel_config.decode_context_parallel_size == 2
    assert not draft.parallel_config.enable_eplb
    assert config.parallel_config.enable_eplb


def test_dspark_loader_reconstructs_physical_topology_then_exposes_query_view(eplb_worker_config, monkeypatch):
    parallel = replace(
        eplb_worker_config.parallel_config,
        decode_context_parallel_size=8,
        cp_kv_cache_interleave_size=4,
        dcp_kv_cache_interleave_size=4,
        enable_eplb=False,
        eplb_config=dataclass_replace(eplb_worker_config.parallel_config.eplb_config, num_redundant_experts=0),
    )
    config = replace(eplb_worker_config, parallel_config=parallel)
    spec = config.speculative_config
    spec.method = "dspark"
    spec.draft_model_config.hf_config.model_type = "k3_dspark"
    spec.target_parallel_config = parallel
    assert spec.draft_parallel_config.prefill_context_parallel_size == 1
    assert spec.draft_parallel_config.decode_context_parallel_size == 1

    # The loader receives the PCP=1 query view created by DFlash's constructor.
    config.parallel_config = copy(parallel)
    config.parallel_config.prefill_context_parallel_size = 1
    with (
        patch(
            "vllm.model_executor.model_loader.get_model", side_effect=RuntimeError("reached model construction")
        ) as get_model,
        pytest.raises(RuntimeError, match="reached model construction"),
    ):
        patch_dspark.speculator_module.load_dspark_model(torch.nn.Module(), config)

    loaded = get_model.call_args.kwargs["vllm_config"].parallel_config
    assert loaded.pipeline_parallel_size == loaded.prefill_context_parallel_size == 1
    assert loaded.decode_context_parallel_size == 8
    assert loaded.cp_kv_cache_interleave_size == loaded.dcp_kv_cache_interleave_size == 4
    assert parallel.prefill_context_parallel_size == parallel.decode_context_parallel_size == 8
    with pytest.raises(ValueError, match="must be divisible"):
        patch_dspark.dspark_utils.replace(parallel, prefill_context_parallel_size=1)


@pytest.mark.parametrize("speculator_cls", [AscendMultiModuleMTPSpeculator, AscendMTPSpeculator310])
@pytest.mark.parametrize("is_moe", [False, True], ids=["dense", "moe"])
def test_mtp_loader_uses_draft_expert_parallelism(eplb_worker_config, speculator_cls, is_moe):
    target = eplb_worker_config
    spec = target.speculative_config
    draft = spec.draft_model_config
    if not is_moe:
        draft.model_arch_config = dataclass_replace(draft.model_arch_config, num_experts=0)
    parallel = target.parallel_config
    parallel.eplb_config.num_redundant_experts = 8
    spec.draft_parallel_config = SpeculativeConfig.create_draft_parallel_config(
        parallel, parallel.tensor_parallel_size, draft
    )
    assert spec.draft_parallel_config.enable_expert_parallel is is_moe
    loader = object.__new__(speculator_cls)
    loader.vllm_config = target
    loader.speculative_config = spec
    loader.draft_model_config = draft

    loaded = loader._create_draft_vllm_config().parallel_config
    assert loaded.enable_expert_parallel is is_moe
    assert loaded.enable_eplb is is_moe
    assert loaded.pipeline_parallel_size == 1
    assert loaded.prefill_context_parallel_size == parallel.prefill_context_parallel_size == 8
    assert parallel.enable_expert_parallel and parallel.enable_eplb
    assert parallel.eplb_config.num_redundant_experts == 8
    if not is_moe:
        assert loaded.eplb_config.num_redundant_experts == 0
        assert loaded.eplb_config is not parallel.eplb_config
        # An invalid dense draft must still reach the upstream TP validator.
        target.parallel_config = replace(parallel, tensor_parallel_size=2)
        draft.model_arch_config = dataclass_replace(draft.model_arch_config, total_num_attention_heads=3)
        with pytest.raises(ValueError, match="divisible by tensor parallel size"):
            loader._create_draft_vllm_config()


def test_mtp_draft_config_keeps_target_pcp_topology(eplb_worker_config):
    """Sharded MTP drafts attend with the target's PCP partition (upstream #56107)."""
    speculator = object.__new__(AscendMTPSpeculator)
    speculator.vllm_config = eplb_worker_config
    speculator.draft_model_config = eplb_worker_config.speculative_config.draft_model_config
    speculator.speculative_config = eplb_worker_config.speculative_config
    draft_config = speculator._create_draft_vllm_config()
    assert draft_config.parallel_config.prefill_context_parallel_size == 8
    assert draft_config.parallel_config.decode_context_parallel_size == 1
    assert draft_config.parallel_config.pipeline_parallel_size == 1
    assert draft_config.parallel_config.enable_eplb


@pytest.mark.parametrize("phase", ["prefill", "decode"])
def test_mtp_eplb_draft_reaches_inherited_loader(eplb_worker_config, validate_eplb_on_cpu, phase):
    eplb_worker_config = replace(
        eplb_worker_config, additional_config={"eplb_config": {"load_collection_phase": phase}}
    )
    spec_config = eplb_worker_config.speculative_config
    # Exercise every loader override that reconstructs the config.
    spec_config.moe_backend = "auto"
    spec_config.kv_cache_dtype = "bfloat16"
    spec_config.attention_backend = AttentionBackendEnum.CUSTOM
    eplb_worker_config.load_config = replace(eplb_worker_config.load_config, load_format="fastsafetensors")
    speculator = object.__new__(AscendMTPSpeculator)
    speculator.vllm_config = eplb_worker_config
    speculator.draft_model_config = spec_config.draft_model_config
    speculator.speculative_config = spec_config
    speculator.draft_vllm_config = speculator._create_draft_vllm_config()

    def get_draft_model(*, vllm_config, model_config):
        assert vllm_config.additional_config["eplb_config"]["load_collection_phase"] == phase
        raise RuntimeError("reached model construction")

    with (
        patch.object(eagle_utils, "get_model", side_effect=get_draft_model) as get_model,
        pytest.raises(RuntimeError, match="reached model construction"),
    ):
        speculator.load_draft_model(torch.nn.Module(), set())
    assert speculator.vllm_config is eplb_worker_config
    loading_config = get_model.call_args.kwargs["vllm_config"]
    assert loading_config.parallel_config.enable_eplb
    assert loading_config.parallel_config.enable_expert_parallel
    assert loading_config.parallel_config.prefill_context_parallel_size == 8
    assert loading_config.kernel_config.moe_backend == "auto"
    assert loading_config.cache_config.cache_dtype == "bfloat16"
    assert loading_config.attention_config.backend == AttentionBackendEnum.CUSTOM
    assert loading_config.load_config.load_format == "fastsafetensors"
    assert speculator.draft_vllm_config.parallel_config.enable_eplb
    assert eplb_worker_config.parallel_config.enable_eplb
    assert eplb_worker_config.parallel_config.prefill_context_parallel_size == 8
    assert eplb_worker_config.parallel_config.eplb_config.__dict__["_vllm_ascend_eplb_auto_selected"]


def _mla_pcp_decode_metadata(num_tokens, query_ends):
    num_reqs = len(query_ends)
    seq_lens = torch.tensor([10] + [0] * (num_reqs - 1), dtype=torch.int32)
    block_tables = torch.zeros(num_reqs, 1, dtype=torch.int32)
    decode = AscendMLADecodeMetadata(
        input_positions=torch.arange(num_tokens),
        block_table=block_tables,
        seq_lens=seq_lens,
        max_seq_lens=10,
        seq_lens_list=seq_lens.tolist(),
        actual_seq_lengths_q=query_ends,
    )
    return AscendMLAMetadata(
        num_actual_tokens=num_tokens,
        num_input_tokens=query_ends[-1],
        num_decode_tokens=num_tokens,
        num_decodes=num_reqs,
        num_prefills=0,
        slot_mapping=torch.full((2 * query_ends[-1],), -1, dtype=torch.int32),
        query_start_loc=torch.tensor([0] + query_ends),
        seq_lens=seq_lens,
        seq_lens_cpu=seq_lens,
        block_tables=block_tables,
        decode=decode,
    )


@pytest.mark.parametrize(
    "num_tokens,query_ends,expected",
    [(4, [4, 8], [4, 4]), (0, [4, 8], [0, 0]), (1, [1, 2, 3, 4], [1, 1, 1, 1]), (8, [4, 8], [4, 8])],
    ids=["uneven-rank", "empty-rank", "single-token", "balanced-rank"],
)
def test_pcp_draft_mla_query_lengths_match_real_decode_rows(num_tokens, query_ends, expected):
    target = _mla_pcp_decode_metadata(num_tokens, query_ends)
    target_metadata = {"mtp": target}
    draft = AscendMTPSpeculator._get_draft_prefill_metadata(target_metadata)["mtp"]

    # This is the FIA TND contract that failed on PCP1 with Q=4, offsets=[4, 8].
    assert draft.decode.actual_seq_lengths_q == expected
    assert draft.decode.actual_seq_lengths_q[-1] == draft.num_decode_tokens
    assert draft.num_actual_tokens == num_tokens
    assert target.decode.actual_seq_lengths_q == query_ends
    assert target_metadata["mtp"] is target
    assert draft.slot_mapping is target.slot_mapping
    assert draft.decode.input_positions is target.decode.input_positions
    assert draft.decode.seq_lens_list is target.decode.seq_lens_list
    if expected != query_ends:
        assert draft is not target and draft.decode is not target.decode
    else:
        assert draft is target


def test_pcp_draft_metadata_preserves_other_attention_paths():
    prefill_only = _mla_pcp_decode_metadata(4, [4])
    prefill_only.decode = None
    other_backend = SimpleNamespace(num_decode_tokens=4, decode=SimpleNamespace(actual_seq_lengths_q=[4, 8]))
    metadata = {"prefill": prefill_only, "other": other_backend, "missing": None}
    assert AscendMTPSpeculator._get_draft_prefill_metadata(metadata) == metadata
    assert other_backend.decode.actual_seq_lengths_q == [4, 8]


@pytest.fixture
def padded_dsa_mtp():
    speculator = object.__new__(AscendMTPSpeculator)
    speculator.attn_architecture = "DSA"
    speculator.speculative_config = SimpleNamespace(enforce_eager=True)
    speculator.pcp_manager = None
    speculator.use_dcp = False
    speculator._eplb_dummy_run = False
    speculator.input_batch = SimpleNamespace(
        num_reqs=7,
        num_reqs_after_padding=8,
        num_tokens=14,
        num_tokens_after_padding=16,
        query_start_loc_np=torch.arange(0, 18, 2, dtype=torch.int32).numpy(),
        seq_lens_cpu_upper_bound=torch.arange(20, 27, dtype=torch.int32),
        is_prefilling_np=torch.zeros(7, dtype=torch.bool).numpy(),
        has_prefill=False,
    )
    return speculator


def test_eager_mtp_rebuilds_padded_dsa_metadata(padded_dsa_mtp):
    speculator = padded_dsa_mtp
    batch = speculator.input_batch
    target = {"mtp": SimpleNamespace(query_start_loc=torch.from_numpy(batch.query_start_loc_np))}
    slots = {"mtp": torch.arange(16)}
    speculator.block_tables = SimpleNamespace(
        input_block_tables=[torch.zeros(8, 1)], slot_mappings=slots["mtp"].unsqueeze(0)
    )
    speculator.input_buffers = SimpleNamespace(
        positions=torch.arange(16),
        query_start_loc=torch.arange(0, 16, 2, dtype=torch.int32),
        seq_lens=batch.seq_lens_cpu_upper_bound.clone(),
    )
    speculator.draft_is_prefilling = torch.zeros(8, dtype=torch.bool)
    speculator.dcp_size = 1
    speculator.draft_max_seq_len = 128
    speculator.vllm_config = SimpleNamespace(model_config=SimpleNamespace(max_model_len=128))
    speculator.model_state = SimpleNamespace(attn_metadata=target)
    speculator.draft_vllm_config = SimpleNamespace(parallel_config=object())
    speculator._sparse_kv_offload_metadata = MagicMock()
    speculator._sparse_kv_offload_metadata.build_kwargs.return_value = {}
    speculator.attn_groups = [["mtp"]]
    speculator.kv_cache_config = object()

    with (
        patch("vllm_ascend.worker.v2.attn_utils.build_attn_metadata", return_value={"mtp": SimpleNamespace()}) as build,
        speculator_module.build_attn_metadata_wrapper(),
    ):
        draft, draft_slots = speculator._build_drafter_attn_metadata(batch, target, slots)

    build.assert_called_once()
    args = build.call_args.kwargs
    assert args["num_reqs"] == 7 and args["num_tokens"] == 14
    assert args["query_start_loc_cpu"].tolist() == args["query_start_loc_gpu"].tolist() == list(range(0, 16, 2))
    assert args["positions"].numel() == args["slot_mappings"].shape[1] == 14
    assert args["block_tables"][0].shape[0] == args["seq_lens"].numel() == 7
    assert torch.equal(args["seq_lens_cpu_upper_bound"], batch.seq_lens_cpu_upper_bound)
    assert draft is build.return_value and draft_slots is slots
    assert speculator.model_state.attn_metadata is target
    assert target["mtp"].query_start_loc.tolist() == list(range(0, 18, 2))


@pytest.mark.parametrize(
    "case",
    [
        "unpadded",
        "zero_width",
        "idle",
        "dummy",
        "prefill",
        "graph",
        "capture",
        "mla",
        "pcp",
        "dcp",
        "ubatch",
        "fallback",
    ],
)
def test_mtp_preserves_default_metadata_path(padded_dsa_mtp, case):
    speculator = padded_dsa_mtp
    batch = speculator.input_batch
    if case == "unpadded":
        batch.num_reqs_after_padding = batch.num_reqs
        batch.query_start_loc_np = batch.query_start_loc_np[:-1]
    elif case == "zero_width":
        batch.query_start_loc_np[-1] = batch.num_tokens
    elif case == "idle":
        batch.num_reqs = batch.num_tokens = 0
    elif case == "dummy":
        speculator._eplb_dummy_run = True
    elif case == "prefill":
        batch.has_prefill = True
    elif case == "mla":
        speculator.attn_architecture = "MLA"
    elif case == "pcp":
        speculator.pcp_manager = object()
    elif case == "dcp":
        speculator.use_dcp = True
    elif case == "ubatch":
        speculator.can_reuse_target_attn_metadata = False
    elif case == "fallback":
        speculator.speculative_config.enforce_eager = False
    mode = CUDAGraphMode.FULL if case == "graph" else CUDAGraphMode.NONE
    target, slots = {"mtp": object()}, {"mtp": torch.arange(16)}
    with patch.object(MTPSpeculator, "_build_drafter_attn_metadata") as parent:
        result = speculator._build_drafter_attn_metadata(batch, target, slots, mode, for_capture=case == "capture")
    parent.assert_called_once_with(batch, target, slots, mode, case == "capture")
    assert result is parent.return_value


@pytest.mark.parametrize("mode", [CUDAGraphMode.NONE, CUDAGraphMode.PIECEWISE, CUDAGraphMode.FULL])
@pytest.mark.parametrize("query_ends", [[2, 4, 6, 8], [2]])
def test_non_pcp_propose_handles_target_graph_padding(mode, query_ends):
    speculator = object.__new__(AscendMTPSpeculator)
    speculator.attn_architecture = "MLA"
    speculator.pcp_manager = None
    speculator.draft_attn_layer_names = {"mtp"}
    speculator.dp_size = 1
    speculator.dp_rank = 0
    speculator.max_num_reqs = 4
    speculator.vllm_config = SimpleNamespace(model_config=SimpleNamespace(max_model_len=32), parallel_config=object())
    speculator.can_reuse_target_attn_metadata = True
    speculator.input_buffers = object()
    speculator.last_token_indices = torch.zeros(4, dtype=torch.int64)
    speculator.current_draft_step = torch.tensor(0)
    speculator.hidden_states = torch.zeros(8, 1)
    speculator.draft_tokens = torch.zeros(4, 1, dtype=torch.int64)
    speculator.prefill_cudagraph_manager = MagicMock()
    batch = SimpleNamespace(
        num_reqs=1,
        num_tokens=2,
        num_tokens_after_padding=8,
        num_scheduled_tokens=torch.tensor([2]),
        seq_lens_cpu_upper_bound=torch.tensor([2]),
        idx_mapping=torch.tensor([0]),
        decode_graph_eligible=True,
    )
    target = _mla_pcp_decode_metadata(2, query_ends)
    other = SimpleNamespace()
    target_metadata = {"mtp": target, "target_only": other}
    speculator.model_state = SimpleNamespace(attn_metadata=target_metadata)
    slots = {"mtp": target.slot_mapping}
    batch_desc = SimpleNamespace(cg_mode=mode, num_tokens=8)

    with (
        patch.object(speculator_module, "build_attn_metadata_wrapper", return_value=nullcontext()),
        patch.object(speculator_module, "torch_gather_wrapper", return_value=nullcontext()),
        patch.object(speculator, "_lmhead_pad_size_context", return_value=nullcontext()),
        patch.object(speculator, "_copy_request_inputs"),
        patch.object(speculator, "_prepare_eplb_forward"),
        patch.object(speculator, "on_prefill_begin"),
        patch.object(speculator, "on_prefill_end"),
        patch.object(target_speculator_module, "prepare_prefill_inputs"),
        patch.object(target_speculator_module, "dispatch_cg_and_sync_dp", return_value=(batch_desc, None)),
        patch.object(speculator_module.TargetDependentARSpeculator, "_prefill") as parent,
    ):
        speculator.propose(batch, target_metadata, slots, torch.zeros(8, 1), *[None] * 7, num_speculative_tokens=1)

    assert speculator.model_state.attn_metadata is target_metadata
    assert target_metadata == {"mtp": target, "target_only": other}
    assert target.decode.actual_seq_lengths_q == query_ends

    replay = speculator.prefill_cudagraph_manager.run_fullgraph
    if mode == CUDAGraphMode.FULL:
        replay.assert_called_once_with(batch_desc)
        parent.assert_not_called()
        return

    replay.assert_not_called()
    parent.assert_called_once()
    passed_metadata = parent.call_args.args[2]
    assert set(passed_metadata) == {"mtp"}
    draft = passed_metadata["mtp"]
    expected = [2] * len(query_ends)
    assert draft.decode.actual_seq_lengths_q == expected
    assert draft.slot_mapping is target.slot_mapping
    assert draft.decode.seq_lens_list is target.decode.seq_lens_list
    assert parent.call_args.args[0:2] == (1, 8)
    assert parent.call_args.args[3] is slots
    assert parent.call_args.args[5] == mode
    if expected != query_ends:
        assert draft is not target and draft.decode is not target.decode
    else:
        assert draft is target


@pytest.mark.parametrize("pcp_enabled", [False, True])
@pytest.mark.parametrize("mismatch", ["tokens", "uniform"])
@pytest.mark.parametrize("dummy_run", [False, True])
def test_propose_renegotiates_pcp_draft_dp_sync(pcp_enabled, mismatch, dummy_run) -> None:
    speculator = object.__new__(AscendMTPSpeculator)
    speculator.enable_adaptive_verification = False
    speculator.speculative_config = SimpleNamespace(enforce_eager=False)
    speculator.dp_size = 2
    speculator.pcp_manager = object() if pcp_enabled else None
    input_batch = object()
    attn_metadata = {"mtp": _mla_pcp_decode_metadata(4, [4, 8])}
    dp_sync = DPSyncState(
        num_tokens_across_dp=torch.tensor([64, 64]),
        uniform_token_count=4,
        eager=True,
        num_reqs=16,
        max_query_len=None,
    )

    def parent_propose(*args, **kwargs):
        sync = args[11]
        if sync is not None:
            # Exercise the upstream contract that failed on PCP8+DP2 hardware.
            dispatch_cg_and_sync_dp(
                None,
                16,
                128 if pcp_enabled and mismatch == "tokens" else 64,
                None if pcp_enabled and mismatch == "uniform" else 4,
                dp_size=2,
                dp_rank=0,
                need_eager=True,
                dp_sync_state=sync,
            )
        return torch.empty(16, 3, dtype=torch.int64)

    with (
        patch.object(speculator_module, "build_attn_metadata_wrapper", return_value=nullcontext()),
        patch.object(speculator_module, "torch_gather_wrapper", return_value=nullcontext()),
        patch.object(MTPSpeculator, "propose", side_effect=parent_propose) as parent,
    ):
        speculator.propose(input_batch, attn_metadata, *[MagicMock() for _ in range(9)], dp_sync, dummy_run=dummy_run)
    assert parent.call_args.args[0] is input_batch
    assert parent.call_args.args[11] is (None if pcp_enabled else dp_sync)
    assert speculator.input_batch is input_batch
    passed_metadata = parent.call_args.args[1]["mtp"]
    assert passed_metadata.decode.actual_seq_lengths_q == [4, 4]
    assert attn_metadata["mtp"].decode.actual_seq_lengths_q == [4, 8]


def test_capture_follows_upstream_contract() -> None:
    speculator = object.__new__(AscendMTPSpeculator)
    events: list[tuple[str, object]] = []
    speculator.num_speculative_steps = 3
    speculator.vllm_config = SimpleNamespace(num_spec_tokens_for_verification=3)
    speculator.max_num_reqs = 4
    speculator.last_token_indices = torch.full((4,), 7)
    speculator.idx_mapping = torch.full((4,), 9, dtype=torch.int32)
    speculator.model = object()
    speculator.model_state = object()
    speculator.target_input_buffers = object()
    speculator.input_buffers = object()
    speculator.block_tables = object()
    speculator.target_attn_groups = [["target"]]
    speculator.attn_groups = [["draft"]]
    speculator.kv_cache_config = object()
    speculator.pcp_manager = object()
    for hook in ("on_prefill_begin", "on_prefill_end", "on_multi_step_decode_begin", "on_multi_step_decode_end"):
        setattr(speculator, hook, lambda n, hook=hook: events.append((hook, n)))

    def manager(name):
        mgr = MagicMock(use_breakable_cg=False)
        mgr.capture.side_effect = lambda fn, *args, **kwargs: events.append((name, (fn, args, kwargs)))
        return mgr

    prefill_manager = manager("prefill")
    decode_manager = manager("decode")
    speculator.prefill_cudagraph_manager = prefill_manager
    speculator.decode_cudagraph_manager = decode_manager
    with patch.object(speculator_module, "build_attn_metadata_wrapper", return_value=nullcontext()):
        speculator.capture()

    assert torch.all(speculator.last_token_indices == 0)
    assert torch.all(speculator.idx_mapping == 0)
    names = [name for name, _ in events]
    assert names == [
        "on_prefill_begin",
        "prefill",
        "on_prefill_end",
        "on_multi_step_decode_begin",
        "decode",
        "on_multi_step_decode_end",
    ]
    prefill_fn, *prefill_args = prefill_manager.capture.call_args.args
    prefill_kwargs = prefill_manager.capture.call_args.kwargs
    # Prefill captures the routine the runtime replays, with target metadata.
    assert prefill_fn == speculator._prefill
    assert prefill_args[0] is speculator.model_state
    assert prefill_args[1] is speculator.target_input_buffers
    assert prefill_args[3] is speculator.target_attn_groups
    # Its dummy is staged PCP-locally, like the target capture.
    assert prefill_kwargs["pcp_manager"] is speculator.pcp_manager
    decode_fn, *decode_args = decode_manager.capture.call_args.args
    decode_kwargs = decode_manager.capture.call_args.kwargs
    assert "pcp_manager" not in decode_kwargs
    assert decode_fn == speculator._multi_step_decode
    assert decode_args[1] is speculator.input_buffers
    assert decode_args[3] is speculator.attn_groups
    assert all(n == 4 for name, n in events if name.startswith("on_"))


def test_eagle_inherited_loader_keeps_upstream_construction_tag(eplb_worker_config):
    speculator = object.__new__(AscendEagleSpeculator)
    speculator.vllm_config = eplb_worker_config
    speculator.draft_model_config = eplb_worker_config.speculative_config.draft_model_config
    speculator.draft_vllm_config = speculator._create_draft_vllm_config()
    original_tag = backends.model_tag
    seen = []

    def inspect_construction(*, vllm_config, model_config):
        seen.append(backends.model_tag)
        assert model_config is eplb_worker_config.speculative_config.draft_model_config
        assert vllm_config.model_config is eplb_worker_config.model_config
        assert vllm_config.model_config.runner_type == "generate"
        raise RuntimeError("observed actual inherited EAGLE loader")

    with (
        patch.object(eagle_utils, "get_model", side_effect=inspect_construction),
        pytest.raises(RuntimeError, match="observed actual inherited EAGLE loader"),
    ):
        speculator.load_draft_model(torch.nn.Module(), set())
    assert speculator.vllm_config is eplb_worker_config
    assert seen == ["eagle_head"]
    assert backends.model_tag == original_tag
