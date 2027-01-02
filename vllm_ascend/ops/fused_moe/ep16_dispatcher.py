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
"""

from dataclasses import dataclass, field
from weakref import WeakKeyDictionary

import os

import torch
import torch.distributed as dist
import torch_npu
from vllm.distributed import get_ep_group
from vllm.logger import logger

from vllm_ascend.ops.fused_moe.dataclass.token_dispatcher import (
    MoEMC2CombineMetadata,
    MoETokenDispatchInput,
    MoETokenDispatchOutput,
)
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

_DOMAIN_GROUPS: WeakKeyDictionary = WeakKeyDictionary()


def check_domain_layout() -> None:
    """Fail fast on a non-domain-aligned EP group, creating no communicator.

    The EP group is DP chunks of PCP*TP ranks; every DOMAIN_SIZE-sized slice
    (one UB domain) must itself be physically contiguous. Chunks may be apart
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


def get_domain_groups() -> DomainGroups:
    check_domain_layout()
    world = dist.group.WORLD
    groups = _DOMAIN_GROUPS.get(world)
    if groups is None:
        groups = DomainGroups.create()
        _DOMAIN_GROUPS[world] = groups
    return groups


def destroy_domain_groups() -> None:
    """Destroy the island/lane communicators registered by this module.

    Called from ``destroy_ascend_model_parallel``: HCCL communicators are a
    finite driver resource and stale ones poison subsequent group
    initialization (EI0015), so none may outlive the engine. A single-domain
    EP owns no communicator of its own (its island is the framework EP group,
    which the model parallel teardown handles), so only the groups created
    through ``dist.new_group`` are destroyed here.
    """
    for groups in list(_DOMAIN_GROUPS.values()):
        if groups.ep_size > DOMAIN_SIZE:
            if groups.island is not None:
                dist.destroy_process_group(groups.island)
            if groups.link is not None:
                dist.destroy_process_group(groups.link)
    _DOMAIN_GROUPS.clear()


@dataclass(frozen=True, slots=True)
class DomainEPCombineMetadata(MoEMC2CombineMetadata):
    transport: DomainTransport = field(kw_only=True)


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
        # NOTE(weixuezheng): the v0.34 compile/cudagraph path always sets a
        # compile-time global_bs (num_tokens_per_tp_rank * ep_world_size), and
        # the island MC2 options actually REQUIRE that non-zero value for the
        # capacity block (global_bs=0 deadlocks the island operators), so the
        # original `self.global_bs != 0` guard inverted the intended contract
        # and made the transport unreachable on single-node 8-rank EP stacks.
        # The island dispatch shares the flat MC2 contract (quant_mode=4 with
        # the same x/y dtypes), so the y_dtype==fp4 guard is likewise dropped:
        # profile runs carry bf16 dummy weights and must reach the transport
        # too, otherwise the flat MC2 fallback crashes on stacks without MC2
        # multicast links.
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
                    experts, self.domain_groups.ep_size, item.routing.global_redundant_expert_num,
                    options["quant_mode"], options.get("y_dtype"), self.global_bs, x.dtype, x.shape[0], x.shape[1], topk,
                )
            return super().token_dispatch(item)

        rows, width = x.shape
        if not getattr(self, "_transport_logged", False):
            self._transport_logged = True
            logger.info(
                "DomainEP transport dispatch active: domains=%d rows=%d width=%d topk=%d",
                self.domain_groups.domains, rows, width, topk,
            )
        transport = DomainTransport(self.domain_groups, rows, width, topk, experts, x.device)
        # The wire carries uncompressed BF16; the in-domain MC2 dispatch
        # performs the BF16→FP4 quantization exactly like the flat MC2 path.
        joined, ids, weights = transport.prepare(x, item.topk_ids, item.topk_weights, item.routing.mc2_mask)
        # Island capacity mode: the island-wide token capacity is the joined
        # block replicated across the four members (global_bs=0 deadlocks the
        # island-scoped operators on this stack).
        options.update(
            self.domain_groups.mc2_options(transport.domain_experts, DOMAIN_SIZE * transport.joined_rows)
        )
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

    def token_combine(self, hidden_states, combine_metadata, bias=None):
        if not isinstance(combine_metadata, DomainEPCombineMetadata):
            return super().token_combine(hidden_states, combine_metadata, bias)
        if bias is not None:
            raise ValueError("Grouped domain EP requires unbiased expert outputs")
        md = combine_metadata
        options = self.get_combine_mc_kwargs(hidden_states, md)
        options.update(
            self.domain_groups.mc2_options(
                md.transport.domain_experts, DOMAIN_SIZE * md.transport.joined_rows
            )
        )
        # The down projection already produces BF16. The island combine rides
        # the MX FP4 communication quantizer when GLM53_EP16_COMBINE_MX_COMM=1
        # (probe: -12.3% on the combine+RS segment at rows=96, mean relative
        # deviation ~2.8% per layer); otherwise it stays lossless BF16.
        combine_comm_quant_mode = (
            4 if os.environ.get("GLM53_EP16_COMBINE_MX_COMM", "0") == "1" else 0
        )
        options.update(
            zero_expert_num=1,
            comm_quant_mode=combine_comm_quant_mode,
            x_active_mask=None,
        )
        partial = torch_npu.npu_moe_distribute_combine_v2(**options)
        return md.transport.finish(partial)
