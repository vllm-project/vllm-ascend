# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Opt-in dispatcher for 950PR UB-domain grouped EP (GLM-5.3, EP8/EP16/EP32).

Works for any EP size that spans at least two four-rank UB domains: EP8
(two domains), EP16 (four), EP32 (eight), etc. A single-domain EP world is
served by the flat MC2 dispatcher, which is the same in-domain exchange
without the cross-domain hop.

Dispatch rides the lane exchange in ep16_domain_transport.py: each rank
packs fixed-capacity BF16 packets per destination UB domain and one
all-to-all on the lane group lands every packet on its domain. The joined
rows — every token routed to this domain — then feed the fused MC2
``npu_moe_distribute_dispatch_v2`` over the four-rank island communicator,
which performs the intra-domain exchange, permutation, expert counting and
BF16→FP4 quantization in one op, mirroring the flat MC2 dispatch contract
(``quant_mode=4``) the grouped matmuls already consume.

Combine: ``npu_moe_distribute_combine_v2`` over the same island returns each
member's weighted contribution onto the joined rows, and one reduce-scatter
on the lane group merges the domain members and returns each rank its own
token rows.

Every shape is static and every data-dependent value stays on device, so
decode runs under FULL_DECODE_ONLY cudagraph replay.

The opt-in prequantized path quantizes at the source, exchanges FP4/E8M0
packets, and uses quant_mode=0 for in-domain MC2 dispatch. Its combine and
return lane retain BF16.
"""

import os
from dataclasses import dataclass, field
from weakref import WeakKeyDictionary

import torch
import torch.distributed as dist
import torch_npu
from vllm.distributed import get_ep_group
from vllm.logger import logger
from vllm.platforms import current_platform

from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.ops.fused_moe.dataclass.token_dispatcher import (
    MoEMC2CombineMetadata,
    MoETokenDispatchInput,
    MoETokenDispatchOutput,
)
from vllm_ascend.ops.fused_moe.ep8_prequant_transport import EPDomainTransport
from vllm_ascend.ops.fused_moe.ep16_domain_transport import (
    DOMAIN_SIZE,
    DomainGroups,
    DomainTransport,
)
from vllm_ascend.ops.fused_moe.token_dispatcher import TokenDispatcherWithMC2

# Packet buffers are sized for decode batches; larger local batches fall back
# to the plain MC2 dispatcher (prefill selects a different comm method anyway).
MAX_DOMAIN_EP_LOCAL_ROWS = 96
MAX_DOMAIN_EP_TOPK = 16
PREQUANTIZED_GLM53_SHAPE = (6144, 8, 256)

_DOMAIN_GROUPS: WeakKeyDictionary = WeakKeyDictionary()


def check_domain_layout() -> None:
    """Fail fast on a non-domain-aligned EP group, creating no communicator.

    The EP group is DP chunks of PCP*TP ranks; every DOMAIN_SIZE-sized slice
    (one UB domain) must be contiguous in the EP rank list. Chunks may be apart
    when DP > 1. Group creation (with its warm-up all-reduce) must NOT happen
    here: workers reach model construction at different times, so a
    constructor-time HCCL comm init races across workers (EI0015 /
    "error 4 internal error"). During dummy_run every worker enters the same
    collective, which aligns the group members before the first create.
    """
    ep_group = get_ep_group()
    ranks = list(ep_group.ranks)
    ep_size = len(ranks)
    contiguous = all(
        ranks[start + offset + 1] - ranks[start + offset] == 1
        for start in range(0, ep_size, DOMAIN_SIZE)
        for offset in range(DOMAIN_SIZE - 1)
    )
    if ep_size % DOMAIN_SIZE or not contiguous:
        raise RuntimeError(
            f"Grouped domain EP requires an EP group of {ep_size} ranks made of {DOMAIN_SIZE}-contiguous "
            f"slices, got ranks {ranks}"
        )


def _check_prequantized_domain_devices() -> None:
    """Validate the bound physical IDs in EP rank order before warming HCCL groups."""
    ep_group = get_ep_group()
    try:
        device = current_platform.visible_device_id_to_physical_device_id(torch_npu.npu.current_device())
    except Exception:
        # Participate even if the lookup fails locally, so all ranks see the
        # invalid layout instead of leaving peers blocked in the gather.
        logger.exception("Could not resolve the physical NPU ID for prequantized domain EP")
        device = -1
    local = torch.tensor([device], device="cpu", dtype=torch.int64)
    gathered = [torch.empty_like(local) for _ in ep_group.ranks]
    dist.all_gather(gathered, local, group=ep_group.cpu_group)
    devices = [int(value.item()) for value in gathered]
    if len(set(devices)) != len(devices) or any(
        devices[start] < 0
        or devices[start] % DOMAIN_SIZE
        or devices[start : start + DOMAIN_SIZE] != list(range(devices[start], devices[start] + DOMAIN_SIZE))
        for start in range(0, len(devices), DOMAIN_SIZE)
    ):
        raise RuntimeError(
            "GLM-5.3 prequantized domain EP requires aligned, ordered physical NPU quartets, "
            f"got devices {devices} for EP ranks {ep_group.ranks}"
        )


def get_domain_groups() -> DomainGroups:
    check_domain_layout()
    world = dist.group.WORLD
    groups = _DOMAIN_GROUPS.get(world)
    if groups is None:
        if get_ascend_config().enable_glm53_ep8_prequantized_dispatch:
            _check_prequantized_domain_devices()
        groups = DomainGroups.create()
        _DOMAIN_GROUPS[world] = groups
    return groups


@dataclass(frozen=True, slots=True)
class DomainEPCombineMetadata(MoEMC2CombineMetadata):
    transport: DomainTransport = field(kw_only=True)


@dataclass(frozen=True, slots=True)
class PrequantizedDomainEPCombineMetadata(MoEMC2CombineMetadata):
    transport: EPDomainTransport = field(kw_only=True)


def prewrite_domain_groups() -> None:
    """Create and warm the island and lane groups during worker init.

    Called from the cross-engine warm-up block at the end of
    ``initialize_model_parallel``: every worker is deterministically inside
    that function, so the group warm-ups inside ``DomainGroups.create()``
    find all members present. Doing this later on
    the first transport dispatch cannot work — decode traffic reaches one
    engine at a time, and model-construction time has no reliable
    all-member rendezvous either.
    """
    check_domain_layout()
    get_domain_groups()


class DomainEPTokenDispatcher(TokenDispatcherWithMC2):
    """Lane packet exchange plus the fused in-domain MC2 dispatch contract."""

    def __init__(self):
        super().__init__()
        check_domain_layout()
        self._domain_groups: DomainGroups | None = None
        self._prequantized_ep8 = get_ascend_config().enable_glm53_ep8_prequantized_dispatch

    @property
    def domain_groups(self) -> DomainGroups:
        # Normally a cache hit: prewrite_domain_groups() already created the
        # groups during worker init. This lazy path only fires when the
        # prewrite was skipped, so first use pays the creation cost.
        if self._domain_groups is None:
            self._domain_groups = get_domain_groups()
        return self._domain_groups

    def token_dispatch(self, token_dispatch_input: MoETokenDispatchInput) -> MoETokenDispatchOutput:
        item = token_dispatch_input
        options = self.get_dispatch_mc2_kwargs(item)
        x = item.hidden_states
        experts = options["moe_expert_num"]
        topk = item.topk_ids.shape[1]
        # Both domain paths supply their own non-zero island capacity.
        # BF16 transport retains the flat MC2 x/y dtype contract, including
        # profile runs without an FP4 output dtype.
        if (
            self.domain_groups.ep_size < 2 * DOMAIN_SIZE
            or experts % self.domain_groups.ep_size != 0
            or item.routing.global_redundant_expert_num
            or options["quant_mode"] != 4
            or x.dtype != torch.bfloat16
            or not 0 < x.shape[0] <= MAX_DOMAIN_EP_LOCAL_ROWS
            or x.shape[1] % 128 != 0
            or not 0 < topk <= MAX_DOMAIN_EP_TOPK
        ):
            if not getattr(self, "_fallback_logged", False):
                self._fallback_logged = True
                logger.info(
                    "DomainEP transport skipped (flat MC2 fallback): experts=%s ep=%s redundant=%s "
                    "quant_mode=%s y_dtype=%s global_bs=%s dtype=%s rows=%s width=%s topk=%s",
                    experts,
                    self.domain_groups.ep_size,
                    item.routing.global_redundant_expert_num,
                    options["quant_mode"],
                    options.get("y_dtype"),
                    self.global_bs,
                    x.dtype,
                    x.shape[0],
                    x.shape[1],
                    topk,
                )
            return super().token_dispatch(item)

        rows, width = x.shape
        if (
            self._prequantized_ep8
            and self.domain_groups.ep_size % DOMAIN_SIZE == 0
            and self.domain_groups.ep_size >= 2 * DOMAIN_SIZE
            and (width, topk, experts) == PREQUANTIZED_GLM53_SHAPE
            and options.get("y_dtype") == torch_npu.float4_e2m1fn_x2
            and options["expert_token_nums_type"] == 0
        ):
            if not getattr(self, "_prequantized_logged", False):
                self._prequantized_logged = True
                logger.info("DomainEP prequantized FP4 dispatch active: rows=%d width=%d topk=%d", rows, width, topk)
            return self._dispatch_prequantized(item, rows, width, topk, experts)
        if not getattr(self, "_transport_logged", False):
            self._transport_logged = True
            logger.info(
                "DomainEP transport dispatch active: domains=%d rows=%d width=%d topk=%d",
                self.domain_groups.domains,
                rows,
                width,
                topk,
            )
        transport = DomainTransport(self.domain_groups, rows, width, topk, experts, x.device)
        # The wire carries uncompressed BF16; the in-domain MC2 dispatch
        # performs the BF16→FP4 quantization exactly like the flat MC2 path.
        joined, ids, weights = transport.prepare(x, item.topk_ids, item.topk_weights, item.routing.mc2_mask)
        # Island capacity mode: the island-wide token capacity is the joined
        # block replicated across the four members (global_bs=0 deadlocks the
        # island-scoped operators on this stack).
        options.update(self.domain_groups.mc2_options(transport.domain_experts, DOMAIN_SIZE * transport.joined_rows))
        options.update(x=joined, expert_ids=ids, scales=None, x_active_mask=None, zero_expert_num=1)
        output = torch_npu.npu_moe_distribute_dispatch_v2(**options)
        (
            hidden,
            dynamic_scale,
            assist_info_for_combine,
            expert_token_nums,
            ep_recv_counts,
            tp_recv_counts,
            expand_scales,
        ) = output[0:7]
        return MoETokenDispatchOutput(
            hidden_states=hidden,
            dynamic_scale=dynamic_scale,
            group_list=expert_token_nums,
            group_list_type=options["expert_token_nums_type"],
            combine_metadata=DomainEPCombineMetadata(
                topk_ids=ids,
                topk_weights=weights,
                expert_map=item.routing.expert_map,
                ep_recv_counts=ep_recv_counts,
                tp_recv_counts=tp_recv_counts,
                assist_info_for_combine=assist_info_for_combine,
                expand_scales=expand_scales,
                quant=item.quant,
                mc2_mask=None,
                transport=transport,
            ),
        )

    def _dispatch_prequantized(self, item, rows, width, topk, experts):
        groups = self.domain_groups
        transport = EPDomainTransport(groups, rows, width, topk, experts, item.hidden_states.device)
        q, scales, ids, weights = transport.prepare(
            item.hidden_states, item.topk_ids, item.topk_weights, item.routing.mc2_mask
        )
        options = groups.mc2_options(transport.experts, DOMAIN_SIZE * q.shape[0])
        hidden, scale, assist, counts, ep_counts, tp_counts, expanded = torch_npu.npu_moe_distribute_dispatch_v2(
            **options,
            x=q,
            expert_ids=ids,
            scales=scales,
            quant_mode=0,
            zero_expert_num=1,
            x_active_mask=None,
            expert_token_nums_type=0,
            x_dtype=torch_npu.float4_e2m1fn_x2,
            y_dtype=torch_npu.float4_e2m1fn_x2,
            scales_dtype=torch_npu.float8_e8m0fnu,
        )[:7]
        return MoETokenDispatchOutput(
            hidden_states=hidden,
            dynamic_scale=scale,
            group_list=counts,
            group_list_type=0,
            combine_metadata=PrequantizedDomainEPCombineMetadata(
                topk_ids=ids,
                topk_weights=weights,
                expert_map=item.routing.expert_map,
                ep_recv_counts=ep_counts,
                tp_recv_counts=tp_counts,
                assist_info_for_combine=assist,
                expand_scales=expanded,
                quant=item.quant,
                mc2_mask=None,
                transport=transport,
            ),
        )

    @staticmethod
    def _combine_prequantized(hidden_states, metadata):
        transport = metadata.transport
        options = transport.groups.mc2_options(transport.experts, DOMAIN_SIZE * metadata.topk_ids.shape[0])
        partial = torch_npu.npu_moe_distribute_combine_v2(
            **options,
            expand_x=hidden_states,
            expert_ids=metadata.topk_ids,
            expert_scales=metadata.topk_weights,
            ep_send_counts=metadata.ep_recv_counts,
            tp_send_counts=metadata.tp_recv_counts,
            assist_info_for_combine=metadata.assist_info_for_combine,
            expand_scales=metadata.expand_scales,
            zero_expert_num=1,
            x_active_mask=None,
            comm_quant_mode=0,
        )
        return transport.finish(partial)

    def token_combine(self, hidden_states, combine_metadata, bias=None):
        if isinstance(combine_metadata, PrequantizedDomainEPCombineMetadata):
            if bias is not None:
                raise ValueError("Grouped domain EP requires unbiased expert outputs")
            return self._combine_prequantized(hidden_states, combine_metadata)
        if not isinstance(combine_metadata, DomainEPCombineMetadata):
            return super().token_combine(hidden_states, combine_metadata, bias)
        if bias is not None:
            raise ValueError("Grouped domain EP requires unbiased expert outputs")
        md = combine_metadata
        options = self.get_combine_mc_kwargs(hidden_states, md)
        options.update(
            self.domain_groups.mc2_options(md.transport.domain_experts, DOMAIN_SIZE * md.transport.joined_rows)
        )
        # The down projection already produces BF16. The island combine rides
        # the MX FP4 communication quantizer when GLM53_EP16_COMBINE_MX_COMM=1
        # (probe: -12.3% on the combine+RS segment at rows=96, mean relative
        # deviation ~2.8% per layer); otherwise it stays lossless BF16.
        combine_comm_quant_mode = 4 if os.environ.get("GLM53_EP16_COMBINE_MX_COMM", "0") == "1" else 0
        options.update(
            zero_expert_num=1,
            comm_quant_mode=combine_comm_quant_mode,
            x_active_mask=None,
        )
        partial = torch_npu.npu_moe_distribute_combine_v2(**options)
        return md.transport.finish(partial)
