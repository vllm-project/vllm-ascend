# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GDN backend for the shared RecoverSSM metadata lifecycle."""

from collections.abc import Callable
from dataclasses import dataclass, field, fields
from functools import partial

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


@dataclass(frozen=True)
class MegaPrefillPages:
    """Host slot IDs/offsets and optional selectors for inactive rows."""

    slots: torch.Tensor
    starts: torch.Tensor
    token_indices: torch.Tensor | None = None
    request_indices: torch.Tensor | None = None


def prepare_mega_prefill_pages(slots: torch.Tensor, starts: torch.Tensor) -> MegaPrefillPages:
    # CPU inputs are already available. Own copies because scheduler views are reused.
    return _filter_mega_prefill_pages(
        slots.reshape(-1).to(torch.int32, copy=True), starts.to(torch.int32, copy=True), slots.device
    )


@dataclass
class PendingMegaPrefillPages:
    """Overlap the page-table download with the rest of metadata construction."""

    slots: torch.Tensor
    starts: torch.Tensor
    device: torch.device
    ready: torch.Event
    prepare_graph: Callable

    def finish(self, meta) -> MegaPrefillPages:
        # FlashInfer requires unique, in-range pages. Wait for this copy only,
        # once per group, before the first layer consumes the CPU snapshot.
        with torch.profiler.record_function("MegaGDN::wait_for_pages"):
            self.ready.synchronize()
        pages = _filter_mega_prefill_pages(self.slots, self.starts, self.device)
        meta.mega_prefill_pages = pages
        self.prepare_graph(meta)
        return pages


def _filter_mega_prefill_pages(host_slots, host_starts, device) -> MegaPrefillPages:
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
class MegaPrefillGraphPool:
    """One scratch pool for serial replays in a GDN attention group."""

    owner: tuple[torch.device, int] | None = None
    handle: tuple[int, int] | None = None

    def acquire(self, device: torch.device) -> tuple[int, int] | None:
        stream = (device, torch.npu.current_stream(device).npu_stream)
        if self.owner is None:
            self.handle = torch.npu.graph_pool_handle()
            self.owner = stream
        # Other streams must not overwrite this group's workspace or metadata.
        return self.handle if self.owner == stream else None


@dataclass
class MegaPrefillGraphMetadata:
    """Fixed-address device metadata shared by the layers in one attention group."""

    slots: torch.Tensor
    starts: torch.Tensor
    initial: torch.Tensor
    pool: MegaPrefillGraphPool


@dataclass
class MegaPrefillGraphBatch:
    buffers: MegaPrefillGraphMetadata
    max_slot: int
    uploaded: bool = False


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
    mega_prefill_pages: MegaPrefillPages | PendingMegaPrefillPages | None = None
    mega_prefill_graph: dict[int, MegaPrefillGraphBatch] = field(default_factory=dict)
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
        self._capturing = False
        self._mega_prefill_graph_pool = MegaPrefillGraphPool()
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
        if (
            not self._capturing
            and result_meta.num_prefills > 0
            and result_meta.num_decodes == 0
            and result_meta.num_spec_decodes == 0
            and result_meta.non_spec_token_indx is None
            and result_meta.checkpoint is None
            and hasattr(torch.ops.vllm, "ascend_mega_gdn_prefill_with_output")
        ):
            requests = result_meta.num_prefills
            slots = result_meta.prefill_state_indices
            starts = m.query_start_loc_cpu[: requests + 1]
            if (
                slots is not None
                and slots.numel() == requests
                and starts.numel() == requests + 1
                and starts[-1].item() == result_meta.num_prefill_tokens
            ):
                if slots.device.type == "cpu":
                    result_meta.mega_prefill_pages = prepare_mega_prefill_pages(slots, starts)
                    self._prepare_mega_prefill_graph_metadata(result_meta, m, num_actual_reqs)
                else:
                    host_slots = torch.empty(requests, dtype=torch.int32, pin_memory=True)
                    host_starts = torch.empty(requests + 1, dtype=torch.int32, pin_memory=True)
                    host_slots.copy_(slots.reshape(-1).int().contiguous(), non_blocking=True)
                    ready = torch.npu.Event()
                    ready.record()
                    host_starts.copy_(starts)
                    result_meta.mega_prefill_pages = PendingMegaPrefillPages(
                        host_slots,
                        host_starts,
                        slots.device,
                        ready,
                        partial(self._prepare_mega_prefill_graph_metadata, common=m, num_actual_reqs=num_actual_reqs),
                    )
        return result_meta

    def _prepare_mega_prefill_graph_metadata(self, meta, common, num_actual_reqs) -> None:
        tokens, requests = meta.num_prefill_tokens, meta.num_prefills
        compilation = self.vllm_config.compilation_config
        # PIECEWISE keeps query counts logical even when model inputs are padded.
        slot_mapping = getattr(common, "slot_mapping", None)
        token_capacity = slot_mapping.shape[0] if slot_mapping is not None else common.num_input_tokens or tokens
        if (
            not compilation.cudagraph_mode.has_piecewise_cudagraphs()
            or token_capacity not in (compilation.cudagraph_capture_sizes or ())
            or not 0 < requests <= tokens <= token_capacity
        ):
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
        # Reuse the runner's token bucket. Round requests up to limit the
        # number of fixed-address metadata buffers without padding to max_num_seqs.
        request_capacity = min(
            1 << (requests - 1).bit_length(),
            token_capacity,
            self.vllm_config.scheduler_config.max_num_seqs,
        )
        device = self.spec_state_indices_tensor.device
        key = (token_capacity, request_capacity)
        if key not in self._mega_prefill_graph_buffers:
            self._mega_prefill_graph_buffers[key] = MegaPrefillGraphMetadata(
                torch.empty(request_capacity, dtype=torch.int32, device=device),
                torch.empty(request_capacity + 1, dtype=torch.int32, device=device),
                torch.empty(request_capacity, dtype=torch.bool, device=device),
                self._mega_prefill_graph_pool,
            )
        meta.mega_prefill_graph[token_capacity] = MegaPrefillGraphBatch(
            self._mega_prefill_graph_buffers[key], max(slots)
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
