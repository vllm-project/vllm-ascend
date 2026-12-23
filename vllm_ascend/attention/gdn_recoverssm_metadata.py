# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GDN backend for the shared RecoverSSM metadata lifecycle."""

from copy import copy
from dataclasses import dataclass, field, fields, replace

import torch
from vllm.config import VllmConfig
from vllm.v1.attention.backend import AttentionCGSupport, CommonAttentionMetadata
from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata
from vllm.v1.attention.backends.recoverssm_metadata import (
    RecoverSSMMetadata,
    RecoverSSMPostprocessMetadata,
)
from vllm.v1.kv_cache_interface import AttentionSpec

from vllm_ascend.attention.gdn_attn_builder import (
    AscendGDNAttentionBackend,
    AscendGDNAttentionMetadataBuilder,
)
from vllm_ascend.attention.recoverssm_gdn import GDNRecoverSSMCommitContext
from vllm_ascend.attention.recoverssm_metadata import (
    recoverssm_request_indices,
    recoverssm_spec_rows,
)
from vllm_ascend.models.glm5next.recoverssm_metadata import AscendKDARecoverSSMMetadataBuilder
from vllm_ascend.utils import get_mamba_cache_mode


# TODO: Once the pinned vLLM revision includes #61309, might replace this class
# with upstream GDNRecoverSSMCommitMetadata.
# Keep supplying the Ascend convolution descriptors from the builder.
@dataclass
class AscendGDNRecoverSSMCommitMetadata:
    state_indices: torch.Tensor
    query_start_loc: torch.Tensor
    request_indices: torch.Tensor | None
    block_table: torch.Tensor | None
    num_computed_tokens: torch.Tensor | None
    block_size: int | None


# TODO: Once the pinned vLLM revision includes #61309, might replace this class
# with upstream GDNRecoverSSMMetadata.
# Keep supplying the Ascend NPU commit context through the same commit() interface.
@dataclass
class AscendGDNRecoverSSMMetadata(GDNAttentionMetadata, RecoverSSMMetadata):
    recoverssm_commit: AscendGDNRecoverSSMCommitMetadata | None = None
    recoverssm_context: GDNRecoverSSMCommitContext | None = field(
        default=None,
        repr=False,
        compare=False,
    )

    def commit_recoverssm_state(
        self,
        num_accepted_tokens: torch.Tensor,
    ) -> RecoverSSMPostprocessMetadata | None:
        commit = self.recoverssm_commit
        if commit is None:
            return None
        context = self.recoverssm_context
        assert context is not None
        num_spec_decodes = self.num_spec_decodes
        context.commit(
            num_accepted_tokens,
            commit.state_indices[:num_spec_decodes, 0],
            commit.query_start_loc[: num_spec_decodes + 1],
            request_indices=commit.request_indices,
            block_table=commit.block_table,
            num_computed_tokens=commit.num_computed_tokens,
            mamba_block_size=commit.block_size,
        )
        if commit.block_table is None:
            return None
        assert commit.num_computed_tokens is not None
        assert commit.block_size is not None
        return RecoverSSMPostprocessMetadata(
            num_spec_decodes=num_spec_decodes,
            request_indices=commit.request_indices,
            block_table=commit.block_table,
            num_computed_tokens=commit.num_computed_tokens,
            block_size=commit.block_size,
        )


class AscendGDNRecoverSSMMetadataBuilder(AscendGDNAttentionMetadataBuilder):
    """Build GDN RecoverSSM metadata without inheriting the KDA builder."""

    _cudagraph_support = AttentionCGSupport.UNIFORM_BATCH

    # TODO: Remove this temporary compatibility binding once the pinned vLLM
    # includes #61309 or equivalent native GDN RecoverSSM metadata support.
    _normalize_graph_padding = AscendKDARecoverSSMMetadataBuilder._normalize_graph_padding

    def __init__(
        self,
        kv_cache_spec: AttentionSpec,
        layer_names: list[str],
        vllm_config: VllmConfig,
        device: torch.device,
    ) -> None:
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        self._ones = torch.ones(
            max(vllm_config.scheduler_config.max_num_seqs, self.spec_state_indices_tensor.shape[0]),
            dtype=torch.int32,
            device=self.spec_state_indices_tensor.device,
        )
        self._checkpoint_indices = torch.empty_like(self._ones)
        self._context: GDNRecoverSSMCommitContext | None = None
        self._capturing = False
        self._uniform_layout = None

        spec = vllm_config.speculative_config
        self.share_recover_decode = (
            spec is not None
            and spec.method == "dflash"
            and not spec.enable_adaptive_verification
            and self.use_full_cuda_graph
            and self.use_spec_decode
            and not self._ascend_gdn_checkpoints
            and vllm_config.parallel_config.prefill_context_parallel_size == 1
            and get_mamba_cache_mode(vllm_config.cache_config) == "align"
            and self._num_mamba_speculative_blocks == 0
        )
        if self.share_recover_decode:
            from vllm_ascend.ops.triton.mamba.graph_state import GDNGraphStateUpdater

            self.mamba_aligned_state_indices: torch.Tensor | None = None
            self.graph_state_updater = GDNGraphStateUpdater()

    def reuse_recover_decode(self, leader, block_table, writes):
        """Share request layout but bind the follower's checkpoint, convolution and commit state."""
        self._uniform_layout = None
        commit = leader.recoverssm_commit
        assert commit is not None and commit.request_indices is None
        rows = leader.spec_state_indices_tensor.size(0)
        dest = self._checkpoint_indices.view(-1, 1)
        source = self.mamba_aligned_state_indices
        assert source is not None and source.size(1) == 1
        writes.append((source, dest, leader.num_spec_decodes, rows, self._SPEC_GRAPH_PAD_SLOT_ID, None))
        states = dest[:rows]
        # A graph may capture this group on a shared build and replay it after
        # an independent build, or vice versa. Both paths must publish query
        # offsets at the same group-owned address.
        offsets = self.spec_query_start_loc[: leader.spec_query_start_loc.numel()]
        offsets.copy_(leader.spec_query_start_loc)
        result = copy(leader)
        result.spec_query_start_loc = offsets
        result.spec_state_indices_tensor = states
        result.recoverssm_context = self._get_context()
        result.recoverssm_commit = replace(
            commit, state_indices=states, query_start_loc=offsets, block_table=block_table
        )
        spec = getattr(leader, "spec_decode_metadata", None)
        if spec is not None:
            conv = spec.spec_causal_conv1d
            conv_rows = conv.query_start_loc.size(0) - 1
            result.spec_decode_metadata = replace(
                spec,
                spec_causal_conv1d=replace(
                    conv, query_start_loc=offsets[: conv_rows + 1], cache_indices=states[:conv_rows, 0]
                ),
            )
        return result

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        num_accepted_tokens: torch.Tensor | None = None,
        num_decode_draft_tokens_cpu: torch.Tensor | None = None,
        fast_build: bool = False,
        num_actual_reqs: int | None = None,
        uniform_recover_decode: bool = False,
    ) -> AscendGDNRecoverSSMMetadata:
        previous = self._uniform_layout if uniform_recover_decode else None
        self._uniform_layout = None
        rows_live = common_attn_metadata.num_reqs
        uniform = (
            uniform_recover_decode
            and self.share_recover_decode
            and not self._capturing
            and num_accepted_tokens is not None
            and common_attn_metadata.num_actual_tokens == rows_live * (self.num_spec + 1)
            and self.mamba_aligned_state_indices is not None
            and self._can_pad_spec_decode(rows_live, common_attn_metadata.num_actual_tokens)
        )
        if uniform and previous is not None and previous.num_spec_decodes == rows_live:
            # Consecutive full-width batches have identical query offsets, masks and
            # token indices. Only the state pages, accepted counts and lengths vary.
            state_rows = self.mamba_aligned_state_indices[:rows_live]
            self._checkpoint_indices[:rows_live].copy_(state_rows[:, 0])
            self.num_accepted_tokens[:rows_live].copy_(num_accepted_tokens)
            result = copy(previous)
            result.gdn_seq_lens = common_attn_metadata.seq_lens
            result.recoverssm_commit = replace(
                previous.recoverssm_commit,
                block_table=common_attn_metadata.block_table_tensor,
                num_computed_tokens=common_attn_metadata.seq_lens - (self.num_spec + 1),
            )
            self._uniform_layout = result
            return result
        m, num_decode_draft_tokens_cpu = self._normalize_graph_padding(
            common_attn_metadata,
            num_actual_reqs,
            num_decode_draft_tokens_cpu,
        )
        rows = None
        if self.use_spec_decode and num_decode_draft_tokens_cpu is not None:
            if self._capturing and m.is_prefilling is None:
                m = m.replace(is_prefilling=torch.zeros(m.num_reqs, dtype=torch.bool))
            if m.is_prefilling is None or m.is_prefilling.device.type != "cpu":
                raise ValueError("GDN RecoverSSM needs the CPU is_prefilling mask")
            num_reqs = m.num_reqs if num_actual_reqs is None else num_actual_reqs
            num_decode_draft_tokens_cpu, rows = recoverssm_spec_rows(
                m.is_prefilling,
                m.query_start_loc_cpu,
                num_decode_draft_tokens_cpu,
                num_reqs,
            )

        meta = super().build(
            common_prefix_len,
            m,
            num_accepted_tokens=num_accepted_tokens,
            num_decode_draft_tokens_cpu=num_decode_draft_tokens_cpu,
            fast_build=fast_build,
            num_actual_reqs=num_actual_reqs,
        )
        base = {f.name: getattr(meta, f.name) for f in fields(meta)}
        commit = None
        if meta.num_spec_decodes > 0:
            n = meta.num_spec_decodes
            assert meta.spec_state_indices_tensor is not None
            assert meta.spec_query_start_loc is not None
            count = meta.spec_state_indices_tensor.shape[0]
            # Materialize a contiguous 1D checkpoint-index view once per step
            # to avoid per-layer .contiguous() copies.
            checkpoint = self._checkpoint_indices[:count]
            checkpoint.copy_(meta.spec_state_indices_tensor[:, 0])
            base["spec_state_indices_tensor"] = checkpoint.view(-1, 1)
            # The checkpoint already holds the accepted state. Size the
            # one-token counts to the potentially graph-padded indices.
            base["num_accepted_tokens"] = self._ones[: base["spec_state_indices_tensor"].shape[0]]
            if rows is None:
                raise ValueError("GDN RecoverSSM: spec rows without draft counts")
            request_indices = recoverssm_request_indices(rows, n, m.query_start_loc.device)
            align = get_mamba_cache_mode(self.vllm_config.cache_config) == "align"
            commit = AscendGDNRecoverSSMCommitMetadata(
                state_indices=base["spec_state_indices_tensor"],
                query_start_loc=meta.spec_query_start_loc,
                request_indices=request_indices,
                block_table=m.block_table_tensor if align else None,
                num_computed_tokens=m.compute_num_computed_tokens() if align else None,
                block_size=self.kv_cache_spec.block_size if align else None,
            )

            # Reuse the checkpoint column and one-token counts in the Ascend
            # convolution descriptor, which may have a different row count.
            spec_decode_metadata = getattr(meta, "spec_decode_metadata", None)
            if spec_decode_metadata is not None:
                conv_metadata = spec_decode_metadata.spec_causal_conv1d
                num_rows = conv_metadata.query_start_loc.shape[0] - 1
                conv_metadata.cache_indices = base["spec_state_indices_tensor"][:num_rows, 0]
                conv_metadata.num_accepted_tokens = base["num_accepted_tokens"][:num_rows]

        result_meta = AscendGDNRecoverSSMMetadata(
            **base,
            recoverssm_commit=commit,
            recoverssm_context=(self._get_context() if commit is not None else None),
        )
        self._attach_ascend_metadata(result_meta, meta, base, common_attn_metadata)
        if (
            uniform and result_meta.num_spec_decodes == rows_live
            and result_meta.recoverssm_commit is not None
            and result_meta.recoverssm_commit.request_indices is None
            and result_meta.recoverssm_commit.block_table is not None
            and result_meta.spec_state_indices_tensor.data_ptr() == self._checkpoint_indices.data_ptr()
            and result_meta.spec_query_start_loc.data_ptr() == self.spec_query_start_loc.data_ptr()
            and result_meta.spec_token_indx.data_ptr() == self.spec_token_indx.data_ptr()
        ):
            self._uniform_layout = result_meta
        return result_meta

    @staticmethod
    def _attach_ascend_metadata(
        result_meta: AscendGDNRecoverSSMMetadata,
        meta: GDNAttentionMetadata,
        base: dict[str, object],
        common_attn_metadata: CommonAttentionMetadata,
    ) -> None:
        # Ascend GDN attaches device-specific convolution and PCP descriptors
        # dynamically rather than declaring them on the upstream dataclass.
        for name, value in vars(meta).items():
            if name not in base:
                setattr(result_meta, name, value)
        result_meta.pcp_context = getattr(common_attn_metadata, "pcp_context", None)

    def build_for_cudagraph_capture(
        self,
        common_attn_metadata: CommonAttentionMetadata,
    ):
        self._capturing = True
        try:
            return super().build_for_cudagraph_capture(common_attn_metadata)
        finally:
            self._capturing = False

    # TODO: Once the pinned vLLM revision includes #61309, reuse upstream context
    # creation and caching. Remove this override once the upstream path can
    # instantiate Ascend's GDNRecoverSSMCommitContext.
    def _get_context(self):
        layers = self.vllm_config.compilation_config.static_forward_context
        # The address tables cover all layers, including layers that share a page pool.
        # Compare references only, without reading any device data.
        if self._context is None or not all(
            cache.matches(layers[name])
            for name, cache in zip(self.layer_names, self._context.layer_caches, strict=True)
        ):
            self._context = GDNRecoverSSMCommitContext.create(
                [layers[name] for name in self.layer_names],
                spec_query_len=self.num_spec + 1,
                max_num_reqs=self.vllm_config.scheduler_config.max_num_seqs,
            )
        return self._context


class AscendGDNRecoverSSMAttentionBackend(AscendGDNAttentionBackend):
    @staticmethod
    def get_name() -> str:
        return "GDN_RECOVERSSM"

    @staticmethod
    def get_builder_cls() -> type[AscendGDNRecoverSSMMetadataBuilder]:
        return AscendGDNRecoverSSMMetadataBuilder
