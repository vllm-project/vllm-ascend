# mypy: disable-error-code="annotation-unchecked, arg-type, attr-defined, method-assign"
# SPDX-License-Identifier: Apache-2.0
"""Exercise the DSpark/MTP entry points, not just the length helper."""

from contextlib import contextmanager, nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from vllm.config import AttentionConfig
from vllm.config.compilation import CUDAGraphMode
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheGroup
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor
from vllm.v1.worker.gpu.spec_decode import speculator as upstream_speculator
from vllm.v1.worker.gpu.spec_decode.dflash import speculator as upstream_dflash
from vllm.v1.worker.gpu.spec_decode.target_dependent_ar.speculator import (
    TargetDependentARSpeculator,
)

from vllm_ascend._310p.worker.v2.spec_decode.mtp_speculator import AscendMTPSpeculator310
from vllm_ascend.attention.attention_v1 import AscendAttentionBackend, AscendAttentionState
from vllm_ascend.attention.context_parallel import sfa_cp
from vllm_ascend.attention.context_parallel.mla_cp import AscendMLADCPDecodeMetadata
from vllm_ascend.attention.context_parallel.sfa_cp import AscendSFADCPMetadata, AscendSFADCPMetadataBuilder
from vllm_ascend.attention.fa_v1 import AscendFlashAttentionBackend
from vllm_ascend.attention.mla_v1 import AscendMLABackend
from vllm_ascend.attention.utils import split_decodes_and_prefills
from vllm_ascend.worker.dcp_utils import DCPManager
from vllm_ascend.worker.v2 import attn_utils
from vllm_ascend.worker.v2.input_batch import AscendInputBatch, AscendInputBuffers
from vllm_ascend.worker.v2.spec_decode import pcp_utils
from vllm_ascend.worker.v2.spec_decode.dflash import aclgraph as dflash_graph
from vllm_ascend.worker.v2.spec_decode.dflash.speculator import AscendDFlashSpeculator
from vllm_ascend.worker.v2.spec_decode.dspark.speculator import AscendDSparkSpeculator
from vllm_ascend.worker.v2.spec_decode.mtp.speculator import AscendMTPSpeculator
from vllm_ascend.worker.v2.spec_decode.multi_module_mtp.speculator import AscendMultiModuleMTPSpeculator
from vllm_ascend.worker.v2.spec_decode.standalone_ar.speculator import AscendStandaloneARSpeculator


def _local(lengths, rank=1, size=8, interleave=4):
    return torch.tensor(
        [sum((i // interleave) % size == rank for i in range(n)) for n in lengths],
        dtype=torch.int32,
    )


def _dcp_local_cpu(common):
    """CPU DCP-local lengths under either the Ascend or upstream field name.

    Ascend's ``AscendCommonAttentionMetadata`` keeps ``dcp_local_seq_lens_cpu``;
    vLLM main (#56157) renamed the upstream field to
    ``dcp_local_seq_lens_cpu_upper_bound``. Accept either spelling across upstream versions.
    """
    if hasattr(common, "dcp_local_seq_lens_cpu"):
        return common.dcp_local_seq_lens_cpu
    return getattr(common, "dcp_local_seq_lens_cpu_upper_bound", None)


def _speculator(monkeypatch, kind, architecture, width, padded, step, use_dcp=True):
    config = SimpleNamespace(
        attention_config=AttentionConfig(),
        model_config=SimpleNamespace(max_model_len=128, dtype=torch.bfloat16),
        parallel_config=SimpleNamespace(
            decode_context_parallel_size=8 if use_dcp else 1,
            cp_kv_cache_interleave_size=4,
        ),
    )
    manager = DCPManager(config.parallel_config.decode_context_parallel_size, int(use_dcp), config)
    cls = {
        "dspark": AscendDSparkSpeculator,
        "dflash": AscendDFlashSpeculator,
        "mtp": AscendMTPSpeculator,
        "310p": AscendMTPSpeculator310,
        "multi_module": AscendMultiModuleMTPSpeculator,
        "standalone": AscendStandaloneARSpeculator,
    }[kind]
    spec = object.__new__(cls)
    spec.dtype = config.model_config.dtype
    spec.replicated_pcp = False
    spec.pcp_manager = None
    spec.enable_adaptive_verification = False
    if kind in ("mtp", "310p"):
        spec.supports_decode_metadata_update = False
        spec._sparse_kv_offload_metadata = SimpleNamespace(build_kwargs=lambda *args: None)
        spec.model_state = object()
    else:
        spec.model_state = SimpleNamespace(force_draft=False, prepare_draft_inputs=lambda shared, groups: False)
    spec.attn_architecture = architecture
    spec.attn_backends = {"draft.layer": AscendMLABackend if architecture == "MLA" else AscendAttentionBackend}
    if kind in ("dspark", "dflash"):
        spec.use_flashmla = False
        spec.use_a3_mla_sink = False
    spec.use_dcp = use_dcp
    spec.dcp_manager = manager
    # vLLM main (#56723) reads speculator.dcp_size in _build_attn_metadata.
    spec.dcp_size = config.parallel_config.decode_context_parallel_size
    spec.draft_max_seq_len = 128
    spec.num_query_per_req = width
    spec.vllm_config = spec.draft_vllm_config = config
    # vLLM main reads the draft overrides from the speculator's own config.
    spec.speculative_config = SimpleNamespace(  # type: ignore[assignment]
        moe_backend=None, attention_backend=None, kv_cache_dtype=None
    )
    spec.requires_non_causal = kind == "dspark"
    spec._group_causal = {0: False} if kind == "dspark" else True
    spec.draft_attn_layer_names = {"draft.layer"}
    # Rank 1 owns token 37, so draft length 37 and upper bound 38 differ locally.
    target = torch.tensor([35, 127, 99, 99], dtype=torch.int32)
    spec.target_input_buffers = AscendInputBuffers(4, 4 * width, torch.device("cpu"))
    spec.target_input_buffers.seq_lens_cpu[:4].copy_(target)
    target = spec.target_input_buffers.seq_lens_cpu[:4]
    spec.input_batch = SimpleNamespace(
        num_reqs=2,
        is_prefilling_np=np.array([True, False]),
        seq_lens_cpu_upper_bound=target[:2],
    )
    if kind == "dspark":
        spec._num_draft_reqs = spec.input_batch.num_reqs
    # Deliberately different from the target CPU upper bound. DSpark's input
    # preparation has already applied rejection correction and query width;
    # its host metadata must copy this exact view without modifying either input.
    device_lengths = torch.tensor([34 + step, 126, 0, 0], dtype=torch.int32)
    spec.input_buffers = SimpleNamespace(
        seq_lens=device_lengths,
        positions=torch.arange(padded * width),
        query_start_loc=torch.tensor([0, width, 2 * width, 2 * width, 2 * width], dtype=torch.int32),
        dcp_local_seq_lens=torch.zeros(4, dtype=torch.int32),
    )
    spec.arange_np = np.arange(5, dtype=np.int32)
    # The upstream builder owns the decode-only draft flags.
    spec.draft_is_prefilling = torch.zeros(4, dtype=torch.bool)
    spec.block_tables = SimpleNamespace(
        cp_size=8 if use_dcp else 1,
        cp_rank=1 if use_dcp else 0,
        cp_interleave=4,
        input_block_tables=[torch.zeros((4, 4), dtype=torch.int32)],
        slot_mappings=torch.zeros((1, padded * width), dtype=torch.int64),
    )
    spec.kv_cache_config = KVCacheConfig(1, [], [KVCacheGroup({}, FullAttentionManager.config(), 16)])

    class RecordingBuilder:
        # vLLM main inspects this on the builder before building metadata.
        supports_update_block_table = False

        def build(self, common_prefix_len, common_attn_metadata):
            common = common_attn_metadata
            # Keep the layer metadata's CPU view independent of the batch-level
            # one, matching the real builder (see the "without_aliasing" case in
            # test_mla_dcp_metadata_v2.py). vLLM main also dropped the deprecated
            # CommonAttentionMetadata.seq_lens_cpu property, so fall back to the
            # device lengths for the upstream pass-through.
            seq_lens_cpu = getattr(common, "seq_lens_cpu", None)
            if seq_lens_cpu is None:
                seq_lens_cpu = common.seq_lens
            # Populate the same per-request fields as the real MLA/GQA
            # builders: FULL-graph post-processing aligns all of them.
            decode = AscendMLADCPDecodeMetadata(
                input_positions=spec.input_buffers.positions,
                actual_seq_lengths_q=common.query_start_loc_cpu[1:].tolist(),
                seq_lens=seq_lens_cpu.clone(),
                seq_lens_list=seq_lens_cpu.tolist(),
                max_seq_lens=128,
                block_table=common.block_table_tensor.clone(),
            )
            return SimpleNamespace(
                common=common,
                decode=decode if architecture == "MLA" else None,
                actual_seq_lengths_q=common.query_start_loc_cpu[1:].tolist(),
                seq_lens_list=seq_lens_cpu.tolist(),
                seq_lens=seq_lens_cpu.clone(),
                seq_lens_cpu=seq_lens_cpu.clone(),
                block_tables=common.block_table_tensor.clone(),
            )

    class RecordingAttnGroup:
        # Both supported vLLM lanes (#56723) call the group's build_metadata.
        layer_names = ["draft.layer"]
        metadata_builders = [RecordingBuilder()]

        def get_metadata_builder(self, ubatch_idx=0):
            return self.metadata_builders[ubatch_idx]

        def build_metadata(self, common_attn_metadata, ubatch_idx=0, **kwargs):
            return self.get_metadata_builder(ubatch_idx).build(0, common_attn_metadata)

    spec.attn_groups = [[RecordingAttnGroup()]]

    def prepare_device(out, seq_lens, num_reqs, size, rank, interleave):
        out.zero_()
        out[:num_reqs].copy_(_local(seq_lens[:num_reqs].tolist(), rank, size, interleave))
        return out

    # vLLM main returns the prepared buffer; 0.29 calls the in-place helper.
    prepare_name = (
        "maybe_prepare_dcp_local_seq_lens"
        if hasattr(upstream_speculator, "maybe_prepare_dcp_local_seq_lens")
        else "prepare_dcp_local_seq_lens"
    )
    monkeypatch.setattr(upstream_speculator, prepare_name, prepare_device)
    monkeypatch.setattr(attn_utils, "get_dcp_group", lambda: SimpleNamespace(rank_in_group=1))
    return spec, target.clone(), device_lengths.clone()


@pytest.mark.parametrize(
    "kind,step,padded",
    [
        ("mtp", 0, 2),
        ("mtp", 1, 4),
        ("multi_module", 0, 2),
        ("standalone", 0, 4),
        ("standalone", 1, 4),
        ("310p", 0, 2),
        ("310p", 1, 4),
    ],
)
def test_draft_builder_prefill_flags(monkeypatch, kind, step, padded):
    # Equal query lengths make the short extend distinguishable only by its flag.
    width = 2 if kind == "standalone" and step == 0 else 1
    spec, _, _ = _speculator(monkeypatch, kind, "MLA", width, padded, step, use_dcp=False)
    spec.input_batch.is_prefilling_np[:] = [False, True]
    if kind == "multi_module":
        spec.input_batch = Mock(spec=AscendInputBatch, **vars(spec.input_batch))
    if kind == "standalone":
        spec.expanded_positions = torch.arange(padded * width)
    seq_lens = spec.input_batch.seq_lens_cpu_upper_bound
    desc = BatchExecutionDescriptor(cg_mode=CUDAGraphMode.FULL, num_tokens=padded * width, num_reqs=padded)
    query_start = spec.arange_np[:3] * width

    with nullcontext() if kind == "standalone" else attn_utils.build_attn_metadata_wrapper():
        if kind == "310p":
            result = spec._build_draft_attn_metadata(
                2,
                padded,
                desc.num_tokens,
                seq_lens,
                step,
                desc.cg_mode,
                query_start_loc_np=query_start if step == 0 else None,
            )
        else:
            result = spec._build_attn_metadata(2, desc, query_start, seq_lens, step)

    common = result["draft.layer"].common
    split = split_decodes_and_prefills(common, decode_threshold=width, treat_short_extends_as_decodes=False)
    if step == 0 and kind != "standalone":
        assert common.is_prefilling.tolist() == [False, True]
        assert split == (1, 1, 1, 1)
    else:
        assert common.is_prefilling.tolist() == [False] * padded
        assert common.is_prefilling.data_ptr() == spec.draft_is_prefilling.data_ptr()
        assert split == (padded, 0, desc.num_tokens, 0)
    np.testing.assert_array_equal(spec.input_batch.is_prefilling_np, [False, True])


@pytest.mark.parametrize(
    "architecture,padded,width,uniform_entry",
    [("MLA", 2, 3, False), ("MLA", 4, 4, True), ("SFA", 4, 3, False), ("SFA", 2, 4, True)],
)
def test_dspark_common_dcp_preparation(monkeypatch, architecture, padded, width, uniform_entry):
    spec, original_target, device_lengths = _speculator(monkeypatch, "dspark", architecture, width, padded, width)
    if uniform_entry:
        result = spec._build_uniform_attn_metadata(
            batch_desc=BatchExecutionDescriptor(cg_mode=CUDAGraphMode.FULL, num_tokens=padded * width, num_reqs=padded),
            num_reqs=2,
            num_query_per_req=width,
            seq_lens_cpu_upper_bound=spec.input_batch.seq_lens_cpu_upper_bound,
            step=width,
            causal=spec._group_causal,
        )
    else:
        result = spec._build_attn_metadata(
            num_reqs=2,
            batch_desc=BatchExecutionDescriptor(cg_mode=CUDAGraphMode.FULL, num_tokens=padded * width, num_reqs=padded),
            query_start_loc_np=np.arange(padded + 1, dtype=np.int32) * width,
            seq_lens_cpu_upper_bound=spec.input_batch.seq_lens_cpu_upper_bound,
            step=width,
            causal=spec._group_causal,
        )
    common = result["draft.layer"].common
    torch.testing.assert_close(common.seq_lens, device_lengths[:padded])
    # DSpark consumes initialized draft KV lengths, not the target's
    # optimistic upper bound advanced by another query block.
    expected = device_lengths[:2].tolist() + [0] * (padded - 2)
    assert common.seq_lens_cpu.tolist() == expected
    assert common.seq_lens_cpu.data_ptr() != spec.input_buffers.seq_lens.data_ptr()
    assert torch.equal(common.dcp_local_seq_lens_cpu, _local(expected))
    assert common.is_prefilling.tolist() == [False] * padded
    assert torch.equal(common.dcp_local_seq_lens, _local(device_lengths[:padded].tolist()))
    assert common.causal is False
    assert torch.equal(spec.input_buffers.seq_lens, device_lengths)
    assert torch.equal(spec.target_input_buffers.seq_lens_cpu, original_target)
    if architecture == "MLA":
        assert result["draft.layer"].decode.actual_seq_lengths_q == [(i + 1) * width for i in range(padded)]


@pytest.mark.parametrize("architecture,padded,step", [("MLA", 4, 0), ("MLA", 2, 3), ("SFA", 2, 0), ("SFA", 4, 1)])
def test_mtp_common_dcp_preparation(monkeypatch, architecture, padded, step):
    spec, original_target, device_lengths = _speculator(monkeypatch, "mtp", architecture, 1, padded, step)
    supplied_device_local = _local(device_lengths.tolist())
    with attn_utils.build_attn_metadata_wrapper():
        result = spec._build_uniform_attn_metadata(
            batch_desc=BatchExecutionDescriptor(cg_mode=CUDAGraphMode.FULL, num_tokens=padded, num_reqs=padded),
            num_reqs=2,
            num_query_per_req=1,
            seq_lens_cpu_upper_bound=spec.input_batch.seq_lens_cpu_upper_bound,
            step=step,
            dcp_local_seq_lens=supplied_device_local,
        )
    common = result["draft.layer"].common
    expected = [35 + step, min(127 + step, 128)] + [0] * (padded - 2)
    assert common.seq_lens_cpu.tolist() == expected
    assert torch.equal(common.dcp_local_seq_lens_cpu, _local(expected))
    assert common.dcp_local_seq_lens.data_ptr() == supplied_device_local.data_ptr()
    flags = [True, False] + [False] * (padded - 2) if step == 0 else [False] * padded
    assert common.is_prefilling.tolist() == flags
    if step > 0:
        assert common.is_prefilling.data_ptr() == spec.draft_is_prefilling.data_ptr()
    assert torch.equal(spec.target_input_buffers.seq_lens_cpu, original_target)


@pytest.mark.parametrize("kind,uniform_entry", [("mtp", False), ("dspark", False), ("dspark", True)])
@pytest.mark.parametrize("architecture", ["MLA", "SFA"])
def test_non_dcp_uses_per_request_length_bounds(monkeypatch, kind, architecture, uniform_entry):
    width = 3 if kind == "dspark" else 1
    spec, original_target, device_lengths = _speculator(monkeypatch, kind, architecture, width, 2, width, use_dcp=False)

    def unexpected(*args, **kwargs):
        raise AssertionError("Non-DCP must not enter DCP CPU preparation")

    spec.dcp_manager.prepare_draft_dcp_metadata_inputs = unexpected
    if uniform_entry:
        result = spec._build_uniform_attn_metadata(
            batch_desc=BatchExecutionDescriptor(cg_mode=CUDAGraphMode.FULL, num_tokens=2 * width, num_reqs=2),
            num_reqs=2,
            num_query_per_req=width,
            seq_lens_cpu_upper_bound=spec.input_batch.seq_lens_cpu_upper_bound,
            step=width,
        )
    else:
        with attn_utils.build_attn_metadata_wrapper() if kind == "mtp" else nullcontext():
            if kind == "mtp":
                result = spec._build_uniform_attn_metadata(
                    batch_desc=BatchExecutionDescriptor(cg_mode=CUDAGraphMode.FULL, num_tokens=2, num_reqs=2),
                    num_reqs=2,
                    num_query_per_req=1,
                    seq_lens_cpu_upper_bound=spec.input_batch.seq_lens_cpu_upper_bound,
                    step=width,
                )
            else:
                result = spec._build_attn_metadata(
                    num_reqs=2,
                    batch_desc=BatchExecutionDescriptor(cg_mode=CUDAGraphMode.FULL, num_tokens=2 * width, num_reqs=2),
                    query_start_loc_np=np.arange(3, dtype=np.int32) * width,
                    seq_lens_cpu_upper_bound=spec.input_batch.seq_lens_cpu_upper_bound,
                    step=width,
                )
    common = result["draft.layer"].common
    assert _dcp_local_cpu(common) is None
    assert common.dcp_local_seq_lens is None
    if kind == "dspark" and architecture == "MLA":
        # Non-causal MLA consumes the initialized draft KV lengths, not the
        # target's optimistic bound plus another query block.
        assert common.seq_lens_cpu.tolist() == device_lengths[:2].tolist()
    else:
        # The first request uses its own bound after advancing the draft step;
        # only the second request reaches the model-length cap.
        assert common.seq_lens_cpu.tolist() == [35 + width, 128]
    assert torch.equal(common.seq_lens, device_lengths[:2])
    assert torch.equal(spec.target_input_buffers.seq_lens_cpu, original_target)


def test_sfa_consumer_uses_device_local_lengths_and_ignores_cpu(monkeypatch):
    builder = object.__new__(AscendSFADCPMetadataBuilder)
    builder.device = torch.device("cpu")  # Device stand-in; no NPU kernels run.
    builder.dcp_local_seq_lens_buf = torch.empty(4, dtype=torch.int32)
    builder.decode_threshold = 4
    builder.vllm_config = SimpleNamespace(model_config=None, kv_transfer_config=None)
    monkeypatch.setattr(AscendSFADCPMetadataBuilder, "use_dcp", False, raising=False)
    monkeypatch.setattr(sfa_cp, "split_decodes_and_prefills", lambda *a, **kw: (4, 0, 4, 0))
    block_table = torch.zeros((4, 2), dtype=torch.int32)
    slots = torch.arange(4)
    builder._get_dcp_local_block_table = lambda *_: block_table
    builder._build_block_table_replicated_view = lambda *_: block_table
    builder._build_slot_mapping_replicated_view = lambda *_: slots
    common = SimpleNamespace(
        slot_mapping=slots,
        block_table_tensor=block_table,
        num_reqs=4,
        num_input_tokens=4,
        seq_lens=torch.tensor([36, 126, 0, 0], dtype=torch.int32),
        dcp_local_seq_lens=torch.tensor([4, 16, 0, 0], dtype=torch.int32),
        dcp_local_seq_lens_cpu=torch.full((4,), 999, dtype=torch.int32),
    )
    metadata = object.__new__(AscendSFADCPMetadata)
    metadata.seq_lens = common.seq_lens
    result = builder._build_with_metadata_view(common, lambda: metadata)
    assert result.dcp_context.seq_lens.tolist() == [4, 16, 0, 0]
    assert common.dcp_local_seq_lens_cpu.tolist() == [999] * 4


@pytest.mark.parametrize("architecture", ["MLA", "SFA"])
@pytest.mark.parametrize("use_dcp", [False, True])
def test_draft_decode_hooks_forward_parallel_config(monkeypatch, architecture, use_dcp):
    """Both upstream draft hooks must receive the current DCP CPU view."""
    spec, _, _ = _speculator(monkeypatch, "mtp", architecture, 1, 2, 1, use_dcp=use_dcp)
    seen = []

    @contextmanager
    def factory(_positions, _num_tokens, is_prefilling, **kwargs):
        seen.append((kwargs["parallel_config"], kwargs["seq_lens_cpu"], is_prefilling))
        yield

    monkeypatch.setattr(
        "vllm_ascend.worker.v2.spec_decode.target_dependent_ar.speculator.build_attn_metadata_factory",
        factory,
    )
    monkeypatch.setattr(TargetDependentARSpeculator, "_build_attn_metadata", lambda *a, **k: None)
    batch = SimpleNamespace(num_tokens=2, num_reqs=2)
    seq_lens = spec.input_batch.seq_lens_cpu_upper_bound
    dcp_local = spec.input_buffers.dcp_local_seq_lens
    spec._build_uniform_attn_metadata(batch, 2, 1, seq_lens, 1, dcp_local_seq_lens=dcp_local)
    spec._build_attn_metadata(2, batch, np.array([0, 1, 2]), seq_lens, 1, dcp_local_seq_lens=dcp_local)

    assert len(seen) == 2
    for parallel_config, seq_lens_cpu, is_prefilling in seen:
        assert parallel_config is spec.draft_vllm_config.parallel_config
        # Both entry points leave the padded draft flags to vLLM.
        assert is_prefilling is None
        if use_dcp:
            assert seq_lens_cpu.tolist() == [36, 128]
        else:
            assert seq_lens_cpu is None


@pytest.mark.parametrize("mode", ["NONE", "PIECEWISE", "FULL"])
@pytest.mark.parametrize(
    ("kind", "architecture", "use_dcp"),
    [
        ("dspark", "MLA", False),
        ("dspark", "MLA", True),
        ("dspark", "GQA", False),
        ("dspark", "SFA", False),
        ("dspark", "SFA", True),
        ("dflash", "MLA", False),
        ("dflash", "MLA", True),
        ("dflash", "GQA", False),
    ],
)
def test_draft_query_metadata_scope(monkeypatch, mode, kind, architecture, use_dcp):
    from vllm.config import CUDAGraphMode
    from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor
    from vllm.v1.worker.gpu.spec_decode.dspark.speculator import DSparkSpeculator

    width = 3
    padded = 4 if mode == "FULL" else 2
    spec, target, device_lengths = _speculator(monkeypatch, kind, architecture, width, padded, width, use_dcp=use_dcp)
    spec.max_num_reqs = 4
    spec.max_num_tokens = 12
    desc = BatchExecutionDescriptor(
        cg_mode=getattr(CUDAGraphMode, mode), num_tokens=12, num_reqs=4 if mode == "FULL" else None
    )
    module = attn_utils._BUILD_ATTN_METADATA_MODULE
    original_builder = module.build_attn_metadata

    def propose(self, input_batch, *args, **kwargs):
        assert module.build_attn_metadata is original_builder
        built = self._build_uniform_attn_metadata(
            batch_desc=desc,
            num_reqs=input_batch.num_reqs,
            num_query_per_req=width,
            seq_lens_cpu_upper_bound=input_batch.seq_lens_cpu_upper_bound,
            step=width,
            causal=self._group_causal,
        )
        assert module.build_attn_metadata is original_builder
        return built

    parent = DSparkSpeculator if kind == "dspark" else upstream_dflash.DFlashSpeculator
    monkeypatch.setattr(parent, "propose", propose)
    result = spec.propose(spec.input_batch, {}, {}, None, None, None, None, None, None, None, None)
    common = result["draft.layer"].common
    sparse_eager = architecture == "SFA" and mode != "FULL"
    if architecture == "MLA" or (use_dcp and not sparse_eager):
        expected = device_lengths[:2].tolist() + [0] * (padded - 2)
        assert common.seq_lens_cpu.data_ptr() != spec.input_buffers.seq_lens.data_ptr()
    else:
        # Sparse non-FULL builds retain upstream bounds without a host copy.
        expected = [38, 128] + [0] * (padded - 2)
    assert common.seq_lens_cpu.tolist() == expected
    if use_dcp:
        torch.testing.assert_close(common.dcp_local_seq_lens_cpu, _local(expected))
        torch.testing.assert_close(common.dcp_local_seq_lens, _local(device_lengths[:padded].tolist()))
    # The draft query pass has no prefill requests, including sparse drafts.
    assert common.is_prefilling.tolist() == [False] * padded
    assert common.is_prefilling.dtype == torch.bool
    assert common.is_prefilling.data_ptr() == spec.draft_is_prefilling.data_ptr()
    if mode == "FULL" and architecture in ("GQA", "MLA"):
        assert spec.draft_graph_replay_metadata is result
        layer = result["draft.layer"]
        metadata = layer.decode if architecture == "MLA" else layer
        assert metadata.actual_seq_lengths_q == [(i + 1) * width for i in range(padded)]
        assert metadata.seq_lens_list == expected
        torch.testing.assert_close(metadata.seq_lens, torch.tensor(expected, dtype=torch.int32))
        table = metadata.block_table if architecture == "MLA" else metadata.block_tables
        assert table.shape[0] == padded
        if architecture == "GQA":
            torch.testing.assert_close(metadata.seq_lens_cpu, metadata.seq_lens)
    # Match the old final rebuild's Ascend context, now supplied by the first
    # build. Sparse eager builds previously inherited the target's outer scope.
    upstream_state = sparse_eager or (kind == "dflash" and architecture == "GQA")
    assert common.attn_state is (None if upstream_state else AscendAttentionState.ChunkedPrefill)
    torch.testing.assert_close(common.positions, spec.input_buffers.positions)
    np.testing.assert_array_equal(spec.input_batch.is_prefilling_np, [True, False])
    torch.testing.assert_close(spec.target_input_buffers.seq_lens_cpu, target)
    torch.testing.assert_close(spec.input_buffers.seq_lens, device_lengths)
    assert module.build_attn_metadata is original_builder


@pytest.mark.parametrize(
    "flashmla,device_update",
    [(True, False), (False, False), (False, True)],
    ids=["all-flashmla", "fia", "flash-attn-device-update"],
)
def test_dspark_full_proposal_reuses_built_metadata_for_replay(monkeypatch, flashmla, device_update):
    width, padded = 3, 4
    spec, target, _ = _speculator(monkeypatch, "dspark", "MLA", width, padded, width)
    spec.use_flashmla = flashmla
    spec.max_num_reqs, spec.max_num_tokens = padded, padded * width
    spec.num_speculative_steps = width - 1
    spec.input_batch.num_tokens = 2
    spec.context_kv_only = False
    spec.supports_decode_metadata_update = device_update
    if device_update:
        spec.attn_backends = {"draft.layer": AscendFlashAttentionBackend}
    spec.dp_size, spec.dp_rank = 1, 0
    spec.draft_kv_cache_group_id, spec.draft_kv_cache_group_ids = 0, [0]
    group = spec.attn_groups[0][0]
    group.kernel_block_stride = 0
    group.kv_cache_group_id = 0

    def map_to_kernel_block_table(block_table):
        assert block_table is spec.block_tables.input_block_tables[0]

    group.map_to_kernel_block_table = map_to_kernel_block_table
    spec.block_tables.block_sizes = [128]
    spec.parallel_drafting_token_id, spec.sample_from_anchor = 0, False
    spec.draft_tokens = torch.zeros((padded, width - 1), dtype=torch.int64)
    spec.context_positions = spec.sample_indices = spec.sample_pos = spec.sample_idx_mapping = torch.empty(0)
    spec.temperature = spec.seeds = torch.empty(0)
    spec._context_slot_mappings = [torch.empty(0)]

    desc = BatchExecutionDescriptor(cg_mode=CUDAGraphMode.FULL, num_tokens=padded * width, num_reqs=padded)
    manager = dflash_graph.DFlashAclGraphManager.__new__(dflash_graph.DFlashAclGraphManager)
    manager.speculator = spec
    spec.query_cudagraph_manager = manager
    replay = Mock()
    direct_replay = Mock()
    monkeypatch.setattr(upstream_dflash, "dispatch_cg_and_sync_dp", lambda *args, **kwargs: (desc, None))
    monkeypatch.setattr(spec, "_prepare_graph_replay", Mock())
    monkeypatch.setattr(spec, "_prepare_eplb_forward", Mock())
    manager.graphs = {desc: SimpleNamespace(tasks=[object()])}
    monkeypatch.setattr(manager, "_updatable_graph_replay", replay)
    monkeypatch.setattr(dflash_graph.DFlashCudaGraphManager, "run_fullgraph", direct_replay)

    # Stand in for the input preparation kernel, which corrects the device
    # lengths before upstream builds metadata and dispatches the captured graph.
    device_lengths = spec.input_buffers.seq_lens

    def prepare_inputs(input_buffers, *args, **kwargs):
        assert input_buffers is spec.input_buffers
        device_lengths[:2] = target[:2] + width - rejected

    monkeypatch.setattr(upstream_dflash, "prepare_dflash_inputs", prepare_inputs)
    copies = []
    copy_tensor = torch.Tensor.copy_

    def count_length_copy(dst, src, *args, **kwargs):
        if src.data_ptr() == device_lengths.data_ptr():
            copies.append(dst)
        return copy_tensor(dst, src, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "copy_", count_length_copy)
    prepare_metadata = spec._prepare_draft_dcp_metadata_inputs
    snapshots = []

    def record_snapshot(*args):
        result = prepare_metadata(*args)
        snapshots.append(result)
        return result

    monkeypatch.setattr(spec, "_prepare_draft_dcp_metadata_inputs", record_snapshot)
    for rejected in (torch.tensor([2, 3]), torch.tensor([3, 4])):
        replay.reset_mock()
        direct_replay.reset_mock()
        copies.clear()
        snapshots.clear()
        spec._prepare_graph_replay.reset_mock()
        spec.draft_graph_replay_metadata = {"previous_batch": object()}
        spec.propose(spec.input_batch, {}, {}, None, None, None, rejected, None, None, None, None)
        if device_update:
            direct_replay.assert_called_once_with(desc)
            replay.assert_not_called()
            assert spec.draft_graph_replay_metadata is None
            assert not snapshots and not copies
            spec._prepare_graph_replay.assert_called_once_with(spec.input_batch, padded, None, None, rejected, False)
            continue
        direct_replay.assert_not_called()
        replay.assert_called_once_with(desc, spec.draft_graph_replay_metadata)
        assert spec.draft_graph_replay_metadata is not None
        assert len(snapshots) == 1
        if flashmla:
            assert snapshots == [None] and not copies
        else:
            assert len(copies) == 1
            expected = (target[:2] + width - rejected).tolist() + [0, 0]
            assert snapshots[0].tolist() == expected
            assert replay.call_args.args[1]["draft.layer"].common.seq_lens_cpu.tolist() == expected


def test_dspark_profile_without_attention_skips_cpu_lengths(monkeypatch):
    from vllm.v1.worker.gpu.spec_decode.dspark.speculator import DSparkSpeculator

    spec, _, _ = _speculator(monkeypatch, "dspark", "MLA", 3, 2, 3)
    spec.max_num_tokens = 12
    del spec.target_input_buffers
    del spec.model_state
    sentinel = object()
    monkeypatch.setattr(pcp_utils, "get_pcp_group", lambda: SimpleNamespace(world_size=1))
    monkeypatch.setattr(DSparkSpeculator, "propose", lambda *args, **kwargs: sentinel)
    result = spec.propose(
        spec.input_batch,
        {},
        {},
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        dummy_run=True,
        skip_attn_for_dummy_run=True,
        is_profile=True,
    )
    assert result is sentinel
