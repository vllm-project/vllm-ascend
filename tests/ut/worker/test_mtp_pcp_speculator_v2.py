# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.

import json
from contextlib import nullcontext
from copy import deepcopy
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
from vllm.v1.worker.gpu.spec_decode.speculator import DraftModelSpeculator
from vllm.v1.worker.gpu.spec_decode.target_dependent_ar import speculator as target_speculator_module

from vllm_ascend._310p.worker.v2.spec_decode.mtp_speculator import AscendMTPSpeculator310
from vllm_ascend.ascend_config import AscendConfig, EplbConfig, SparseKVOffloadConfig
from vllm_ascend.attention.context_parallel.dsa_cp import AscendDSAPCPMetadata
from vllm_ascend.attention.dsa_v1 import AscendDSAMetadata, AscendDSAReqMetadata
from vllm_ascend.attention.mla_v1 import AscendMLADecodeMetadata, AscendMLAMetadata
from vllm_ascend.patch.worker import patch_dspark
from vllm_ascend.platform import _fix_upstream_eplb_config
from vllm_ascend.worker.v2.spec_decode.dspark.speculator import AscendDSparkSpeculator
from vllm_ascend.worker.v2.spec_decode.eagle.speculator import AscendEagleSpeculator
from vllm_ascend.worker.v2.spec_decode.mtp.speculator import (
    AscendMTPSpeculator,
)
from vllm_ascend.worker.v2.spec_decode.multi_module_mtp.speculator import AscendMultiModuleMTPSpeculator
from vllm_ascend.worker.v2.spec_decode.target_dependent_ar import (
    speculator as speculator_module,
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


def _capture_dspark_config(config, *, draft_model_type="deepseek_v4"):
    # Stop after the real DSpark/DFlash config derivation, before GPU allocation.
    config.speculative_config.method = "dspark"
    # DSpark checks draft EPLB support by model type, unlike the shared MTP fixture.
    config.speculative_config.draft_model_config.hf_config.model_type = draft_model_type
    config.speculative_config.draft_decode_context_parallel_size = config.parallel_config.decode_context_parallel_size

    class DraftConfigReady(Exception):
        pass

    with (
        patch.object(DraftModelSpeculator, "__init__", side_effect=DraftConfigReady) as init,
        pytest.raises(DraftConfigReady),
    ):
        AscendDSparkSpeculator(config, torch.device("cpu"))
    return init.call_args.args[0]


@pytest.mark.parametrize(
    ("tp_size", "pcp_size", "dp_size", "enabled", "redundant", "phase"),
    [
        (1, 8, 1, True, 0, "prefill"),
        (1, 8, 1, True, 0, "decode"),
        (1, 8, 1, True, 8, "prefill"),
        (2, 8, 1, True, 0, "prefill"),
        (2, 8, 1, True, 0, "decode"),
        (1, 8, 2, True, 0, "decode"),
        (2, 1, 1, True, 0, "prefill"),
        (1, 8, 1, False, 0, "all"),
    ],
)
def test_dspark_draft_eplb_policy(
    eplb_worker_config, validate_eplb_on_cpu, tp_size, pcp_size, dp_size, enabled, redundant, phase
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
    draft = _capture_dspark_config(config)
    # Physical PCP topology and EPLB settings remain intact on the draft config.
    assert draft.parallel_config.prefill_context_parallel_size == pcp_size
    assert draft.parallel_config.enable_expert_parallel
    assert draft.parallel_config.enable_eplb == enabled
    assert draft.parallel_config.eplb_config.num_redundant_experts == redundant
    assert draft.additional_config == config.additional_config == original_additional_config


def test_dspark_draft_config_preserves_pcp_dcp_and_eplb_without_engram(eplb_worker_config):
    """PCP=2/DCP=2 on TP=1 is valid for the target; the draft keeps it intact."""
    config = replace(
        eplb_worker_config,
        parallel_config=replace(
            eplb_worker_config.parallel_config,
            prefill_context_parallel_size=2,
            decode_context_parallel_size=2,
        ),
    )
    draft = _capture_dspark_config(config)
    assert draft.parallel_config.prefill_context_parallel_size == 2
    assert draft.parallel_config.decode_context_parallel_size == 2
    assert draft.parallel_config.enable_eplb


def _load_dspark_config(config):
    # Run upstream config reconstruction and stop at the model construction boundary.
    with (
        patch(
            "vllm.model_executor.model_loader.get_model", side_effect=RuntimeError("reached model construction")
        ) as get_model,
        pytest.raises(RuntimeError, match="reached model construction"),
    ):
        patch_dspark.speculator_module.load_dspark_model(torch.nn.Module(), config)
    return get_model.call_args.kwargs["vllm_config"]


@pytest.mark.parametrize("pool", [None, "embedded", "a3"])
def test_dspark_preserves_shared_engram_config(eplb_worker_config, pool):
    from vllm.config import EngramConfig
    from vllm.v1.worker.gpu.spec_decode.dspark.utils import dspark_draft_supports_eplb

    from vllm_ascend.ascend_config import draft_config_context, normalize_engram_config
    from vllm_ascend.models.config import _validate_engram_config
    from vllm_ascend.patch.platform.patch_eplb import _clear_auto_selected

    config = eplb_worker_config
    config.model_config._architecture = "DeepseekV41ForCausalLM"
    config.model_config.hf_text_config.engram_layer_ids = [1]
    config.engram_config = EngramConfig(cpu_offload=True, dp_shared_memory=True)
    if pool == "embedded":
        config.additional_config = {
            "engram_config": {
                "embedded_pool": {"store_url": "tcp://localhost:29500", "world_size": 8, "contribute": True}
            }
        }
        normalize_engram_config(config)
    elif pool == "a3":
        config.additional_config = {"shared_engram": {"backend": "a3", "endpoints": ["localhost:29500"]}}

    # The worker resolves the EPLB communicator before loading the draft.
    _clear_auto_selected(config.parallel_config.eplb_config)
    original = deepcopy(config.additional_config)
    draft = _load_dspark_config(_capture_dspark_config(config, draft_model_type="deepseek_v41"))
    assert draft.parallel_config.prefill_context_parallel_size == 8
    assert config.parallel_config.enable_eplb
    assert draft.parallel_config.enable_eplb == dspark_draft_supports_eplb(config.speculative_config.draft_model_config)
    assert draft.engram_config.cpu_offload and draft.engram_config.dp_shared_memory
    assert config.engram_config.cpu_offload and config.engram_config.dp_shared_memory
    assert draft.additional_config == config.additional_config == original
    with draft_config_context():
        _validate_engram_config(draft)
        AscendConfig(sparse_kv_offload_config=SparseKVOffloadConfig(), **draft.additional_config).derive_and_validate(
            draft
        )


def test_dspark_loader_preserves_physical_pcp_dcp_topology(eplb_worker_config):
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

    loaded = _load_dspark_config(config).parallel_config
    assert loaded.pipeline_parallel_size == 1
    assert loaded.prefill_context_parallel_size == 8
    assert loaded.decode_context_parallel_size == 8
    assert loaded.cp_kv_cache_interleave_size == loaded.dcp_kv_cache_interleave_size == 4
    assert parallel.prefill_context_parallel_size == parallel.decode_context_parallel_size == 8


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


@pytest.mark.parametrize(
    "case,pcp,mode,live_reqs,expected",
    [
        ("padded", False, CUDAGraphMode.NONE, 1, [0, 4, 4, 4, 4]),
        ("pcp_padded", True, CUDAGraphMode.PIECEWISE, 2, [0, 4, 8, 8, 8]),
        ("full", False, CUDAGraphMode.FULL, 1, None),
        ("mixed", False, CUDAGraphMode.NONE, 4, None),
        ("global_prefill", True, CUDAGraphMode.NONE, 1, None),
        ("unpadded", True, CUDAGraphMode.NONE, 4, None),
        ("empty", True, CUDAGraphMode.NONE, 0, None),
    ],
)
def test_draft_prefill_only_trims_padded_dsa_decode(case, pcp, mode, live_reqs, expected):
    speculator = object.__new__(AscendMTPSpeculator)
    speculator.draft_attn_layer_names = {"mtp"}
    speculator.can_reuse_target_attn_metadata = True
    # Two decode and two prefill requests, with no padding.
    boundaries = [0, 2, 4, 10, 16] if case == "mixed" else [0, 4, 8, 12, 16]
    rows = boundaries[live_reqs]
    req = AscendDSAReqMetadata(
        block_table=torch.zeros(4, 1, dtype=torch.int32),
        seq_lens=torch.tensor([100] * live_reqs + [0] * (4 - live_reqs), dtype=torch.int32),
        slot_mapping=None,
        storage_block_size=128,
        query_start_loc=torch.tensor(boundaries, dtype=torch.int32),
        num_actual_reqs=live_reqs,
        sas_metadata=torch.empty(1),
    )
    num_decodes, decode_tokens, num_prefills = (2, 4, 2) if case == "mixed" else (4, rows, 0)
    meta = AscendDSAMetadata(rows, num_decodes, decode_tokens, num_prefills, req_metadata=req)
    if pcp:
        meta = AscendDSAPCPMetadata.from_local_metadata(meta, 16, torch.arange(16), meta, case == "global_prefill")

    target = {"mtp": meta, "target_only": meta}
    draft_metadata, _ = speculator._build_drafter_attn_metadata(object(), target, {}, mode)
    if mode == CUDAGraphMode.FULL:
        draft_metadata = speculator.draft_graph_replay_metadata
    assert set(draft_metadata) == {"mtp"}
    draft = draft_metadata["mtp"]
    assert target["mtp"] is meta and meta.req_metadata is req
    assert req.query_start_loc.tolist() == boundaries
    if expected is None:
        assert draft is meta
        return
    assert draft is not meta and draft.req_metadata is not req
    assert draft.req_metadata.query_start_loc.tolist() == expected
    for field in ("sas_metadata", "seq_lens", "block_table"):
        assert getattr(draft.req_metadata, field) is getattr(req, field)


def test_pcp_draft_metadata_preserves_other_attention_paths():
    prefill_only = _mla_pcp_decode_metadata(4, [4])
    prefill_only.decode = None
    other_backend = SimpleNamespace(num_decode_tokens=4, decode=SimpleNamespace(actual_seq_lengths_q=[4, 8]))
    metadata = {"prefill": prefill_only, "other": other_backend, "missing": None}
    assert AscendMTPSpeculator._get_draft_prefill_metadata(metadata) == metadata
    assert other_backend.decode.actual_seq_lengths_q == [4, 8]


@pytest.mark.parametrize("mode", [CUDAGraphMode.NONE, CUDAGraphMode.PIECEWISE, CUDAGraphMode.FULL])
@pytest.mark.parametrize("query_ends", [[2, 4, 6, 8], [2]])
def test_non_pcp_propose_handles_target_graph_padding(mode, query_ends):
    speculator = object.__new__(AscendMTPSpeculator)
    speculator.enable_adaptive_verification = False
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
        assert speculator.draft_graph_replay_metadata == {"mtp": target}
        parent.assert_not_called()
        return

    replay.assert_not_called()
    parent.assert_called_once()
    passed_metadata = parent.call_args.args[2]
    assert set(passed_metadata) == {"mtp"}
    draft = passed_metadata["mtp"]
    expected = [2] * len(query_ends)
    assert draft.decode.actual_seq_lengths_q == expected
    assert draft.seq_lens_cpu is target.seq_lens_cpu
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
    speculator.vllm_config = SimpleNamespace(
        compilation_config=SimpleNamespace(cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY)
    )
    speculator.dp_size = 2
    speculator.pcp_manager = object() if pcp_enabled else None
    speculator.draft_graph_replay_metadata = {"previous": object()}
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
    # Parent propose is mocked here, so its metadata hook has not run yet.
    # The real propose path is exercised by the padded-query test above.
    assert passed_metadata is attn_metadata["mtp"]
    assert passed_metadata.decode.actual_seq_lengths_q == [4, 8]
    assert speculator.draft_graph_replay_metadata is None


@pytest.mark.parametrize("speculator_cls", [AscendMTPSpeculator, AscendEagleSpeculator])
def test_capture_follows_upstream_contract(speculator_cls) -> None:
    speculator = object.__new__(speculator_cls)
    events: list[tuple[str, object]] = []
    speculator.num_speculative_steps = 3
    speculator.supports_decode_metadata_update = False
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

    def capture(name, fn, *args, **kwargs):
        assert torch.all(speculator.idx_mapping == -1)
        events.append((name, (fn, args, kwargs)))

    def manager(name):
        mgr = MagicMock(use_breakable_cg=False)
        mgr.capture.side_effect = lambda fn, *args, **kwargs: capture(name, fn, *args, **kwargs)
        return mgr

    prefill_manager = manager("prefill")
    decode_manager = manager("decode")
    speculator.prefill_cudagraph_manager = prefill_manager
    speculator.decode_cudagraph_manager = decode_manager
    with patch.object(speculator_module, "build_attn_metadata_wrapper", return_value=nullcontext()):
        speculator.capture()

    assert torch.all(speculator.last_token_indices == 0)
    assert torch.all(speculator.idx_mapping == -1)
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

    # A dense EAGLE draft must not inherit the target's redundant experts: give the target
    # a count and check the draft config built from it. Scoped so the target is unchanged.
    target_eplb = eplb_worker_config.parallel_config.eplb_config
    marker = "_vllm_ascend_eplb_auto_selected"
    with patch.object(target_eplb, "num_redundant_experts", 16):
        draft = speculator._create_draft_vllm_config().parallel_config
        assert draft.enable_expert_parallel is False
        assert draft.enable_eplb is False
        assert draft.eplb_config.num_redundant_experts == 0
        assert marker not in vars(draft.eplb_config)
        assert target_eplb.num_redundant_experts == 16
        assert vars(target_eplb)[marker] is True
