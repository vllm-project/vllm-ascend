# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GDN backend for the shared RecoverSSM metadata lifecycle."""

from dataclasses import dataclass, field, fields

import torch
from vllm.config import VllmConfig
from vllm.v1.attention.backend import AttentionCGSupport, CommonAttentionMetadata
from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata
from vllm.v1.attention.backends.recoverssm_metadata import (
    RecoverSSMMetadata,
    RecoverSSMPostprocessMetadata,
)
from vllm.v1.kv_cache_interface import AttentionSpec

from vllm_ascend.ascend_config import get_ascend_config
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
@dataclass(frozen=True)
class MegaPrefillPages:
    """Host slot IDs/offsets and optional selectors for inactive rows."""

    slots: torch.Tensor
    starts: torch.Tensor
    token_indices: torch.Tensor | None = None
    request_indices: torch.Tensor | None = None


def prepare_mega_prefill_pages(slots: torch.Tensor, starts: torch.Tensor) -> MegaPrefillPages:
    device = slots.device
    host_slots = slots.reshape(-1).to(device="cpu", dtype=torch.int32, copy=True).contiguous()
    host_starts = starts.to(device="cpu", dtype=torch.int32, copy=True).contiguous()
    offsets = host_starts.tolist()
    pages = host_slots.tolist()
    if len(offsets) != len(pages) + 1 or offsets[0] != 0 or any(a > b for a, b in zip(offsets, offsets[1:])):
        raise ValueError("Invalid Mega GDN prefill query offsets")
    live = [i for i, page in enumerate(pages) if page > 0 and offsets[i] < offsets[i + 1]]
    if len(live) == len(pages):
        return MegaPrefillPages(host_slots, host_starts)

    # The vLLM null page can appear in startup and padded batches.
    # The native Prefill API permits writing page zero. Remove inactive rows.
    tokens = [t for i in live for t in range(offsets[i], offsets[i + 1])]
    compact = [0]
    for i in live:
        compact.append(compact[-1] + offsets[i + 1] - offsets[i])
    return MegaPrefillPages(
        torch.tensor([pages[i] for i in live], dtype=torch.int32),
        torch.tensor(compact, dtype=torch.int32),
        torch.tensor(tokens, dtype=torch.long, device=device),
        torch.tensor(live, dtype=torch.long, device=device),
    )


@dataclass
class MegaPrefillGraphMetadata:
    """Fixed-address device metadata shared by the layers in one attention group."""

    slots: torch.Tensor
    starts: torch.Tensor
    initial: torch.Tensor


@dataclass
class MegaPrefillGraphBatch:
    buffers: MegaPrefillGraphMetadata
    max_slot: int
    uploaded: bool = False


@dataclass
class AscendGDNRecoverSSMMetadata(GDNAttentionMetadata, RecoverSSMMetadata):
    mega_decode_page_ids: torch.Tensor | None = None
    mega_decode_tokens_contiguous: bool = False
    mega_prefill_pages: MegaPrefillPages | None = None
    mega_prefill_graph: dict[int, MegaPrefillGraphBatch] = field(default_factory=dict)
    mega_non_spec_decode_pages: MegaPrefillPages | None = None
    mega_prefill_eager_metadata: dict[tuple[int, int, int, torch.device], tuple[torch.Tensor, torch.Tensor]] = field(
        default_factory=dict
    )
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
        self._mega_decode_graph_pages: torch.Tensor | None = None
        self._capturing = False
        self._mega_prefill_graph_buffers: dict[tuple[int, int], MegaPrefillGraphMetadata] = {}

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        num_accepted_tokens: torch.Tensor | None = None,
        num_decode_draft_tokens_cpu: torch.Tensor | None = None,
        fast_build: bool = False,
        num_actual_reqs: int | None = None,
    ) -> AscendGDNRecoverSSMMetadata:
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
        if get_ascend_config().enable_mega_gdn:
            self._prepare_mega_prefill_host_metadata(result_meta, m)
            if not self._capturing:
                self._prepare_mega_prefill_graph_metadata(result_meta, m, num_actual_reqs)
            self._prepare_mega_decode_pages(result_meta)
            if not self._capturing:
                self._mark_mega_decode_contiguous(result_meta, m)
        return result_meta

    def _prepare_mega_decode_pages(self, meta: AscendGDNRecoverSSMMetadata) -> None:
        if meta.num_spec_decodes == 0:
            return
        slots = meta.spec_state_indices_tensor
        assert slots is not None
        if self.use_full_cuda_graph and meta.num_prefills == 0 and meta.num_decodes == 0:
            # The parent uses stable graph padding and writes zero into unused rows.
            # The graph captures the full column, including those padded rows.
            # Keep a contiguous copy at a fixed address shared by this layer group.
            rows = slots.shape[0]
            if rows <= self.spec_state_indices_tensor.shape[0]:
                if self._mega_decode_graph_pages is None:
                    self._mega_decode_graph_pages = self.spec_state_indices_tensor.new_empty(
                        self.spec_state_indices_tensor.shape[0]
                    )
                pages = self._mega_decode_graph_pages[:rows]
                pages.copy_(slots[:, 0], non_blocking=True)
                meta.mega_decode_page_ids = pages[: meta.num_spec_decodes]
                return
        meta.mega_decode_page_ids = slots[: meta.num_spec_decodes, 0].contiguous()

    def _prepare_mega_prefill_graph_metadata(self, meta, common, num_actual_reqs) -> None:
        shapes = get_ascend_config().mega_gdn_prefill_graph_shapes
        tokens, requests = meta.num_prefill_tokens, meta.num_prefills
        if not shapes or requests <= 0:
            return
        if (
            meta.num_decodes
            or meta.num_spec_decodes
            or meta.checkpoint is not None
            or meta.non_spec_token_indx is not None
            or tokens != common.num_actual_tokens
            or requests != (common.num_reqs if num_actual_reqs is None else num_actual_reqs)
        ):
            return
        pages = meta.mega_prefill_pages
        initial = meta.prefill_has_initial_state
        if pages is None or pages.token_indices is not None or initial is None:
            return
        slots = pages.slots.tolist()
        starts = pages.starts.tolist()
        if (
            len(slots) != requests
            or len(set(slots)) != requests
            or min(slots) <= 0
            or len(starts) != requests + 1
            or starts[-1] != tokens
            or initial.numel() != requests
        ):
            return
        # Only the configured (token capacity, request capacity) pairs can
        # allocate persistent graph storage. Use the smallest matching request
        # capacity for each token bucket.
        device = self.spec_state_indices_tensor.device
        max_slot = max(slots)
        for token_capacity, request_capacity in sorted(shapes):
            if token_capacity < tokens or not requests <= request_capacity <= token_capacity:
                continue
            if token_capacity in meta.mega_prefill_graph:
                continue
            key = (token_capacity, request_capacity)
            if key not in self._mega_prefill_graph_buffers:
                self._mega_prefill_graph_buffers[key] = MegaPrefillGraphMetadata(
                    torch.empty(request_capacity, dtype=torch.int32, device=device),
                    torch.empty(request_capacity + 1, dtype=torch.int32, device=device),
                    torch.empty(request_capacity, dtype=torch.bool, device=device),
                )
            meta.mega_prefill_graph[token_capacity] = MegaPrefillGraphBatch(
                self._mega_prefill_graph_buffers[key], max_slot
            )

    @staticmethod
    def _mark_mega_decode_contiguous(meta, common_attn_metadata) -> None:
        n = meta.num_spec_decodes
        if n <= 0:
            return
        if not (
            meta.num_prefills == 0
            and meta.num_decodes == 0
            and meta.num_prefill_tokens == 0
            and meta.num_decode_tokens == 0
            and n == common_attn_metadata.num_reqs
            and meta.num_spec_decode_tokens == common_attn_metadata.num_actual_tokens
            and meta.spec_token_indx is not None
            and meta.spec_token_indx.numel() == meta.num_spec_decode_tokens
            and (meta.non_spec_token_indx is None or meta.non_spec_token_indx.numel() == 0)
        ):
            return
        # The upstream all-spec branch constructs spec_token_indx = arange(T).
        # CPU offsets also exclude graph padding/empty requests without a D2H.
        starts = common_attn_metadata.query_start_loc_cpu
        if starts.device.type != "cpu":
            return
        starts = starts[: n + 1]
        if (
            starts.numel() == n + 1
            and starts[0].item() == 0
            and starts[-1].item() == meta.num_spec_decode_tokens
            and bool(torch.all(starts[1:] > starts[:-1]))
        ):
            meta.mega_decode_tokens_contiguous = True

    @staticmethod
    def _prepare_mega_prefill_host_metadata(meta, common_attn_metadata) -> None:
        # Build once per metadata group. Host page IDs let the native adapter
        # submit ACLNN work without a device-to-host copy at every GDN layer.
        if meta.num_prefills > 0:
            starts = meta.prefill_query_start_loc
            if (
                meta.num_decodes == 0
                and meta.num_spec_decodes == 0
                and meta.non_spec_token_indx is None
                and meta.num_prefills == common_attn_metadata.num_reqs
                and meta.num_prefill_tokens == common_attn_metadata.num_actual_tokens
            ):
                starts = common_attn_metadata.query_start_loc_cpu[: meta.num_prefills + 1]
            meta.mega_prefill_pages = prepare_mega_prefill_pages(meta.prefill_state_indices, starts)
        if meta.num_decodes > 0:
            n = meta.num_decodes
            meta.mega_non_spec_decode_pages = prepare_mega_prefill_pages(
                meta.non_spec_state_indices_tensor[:n], torch.arange(n + 1, dtype=torch.int32)
            )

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
