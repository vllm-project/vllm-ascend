# SPDX-License-Identifier: Apache-2.0
"""GLM-5.3 shared P/D indexer cache. Keep physical pages in MXFP8 end to end."""

from dataclasses import dataclass
from inspect import Parameter, signature

import torch
from vllm.logger import logger

from vllm_ascend.ops.triton.sfa_indexer_store import store_indexer_key_scale

FP8 = torch.float8_e4m3fn
MX = torch.float8_e8m0fnu


def supports_max_kv_len() -> bool:
    """Older FlashInfer builds only support dispatch by physical table width."""
    from flashinfer import quant_lightning_indexer

    try:
        param = signature(quant_lightning_indexer).parameters.get("max_kv_len")
    except (TypeError, ValueError):
        return False
    return param is not None and param.kind in (Parameter.POSITIONAL_OR_KEYWORD, Parameter.KEYWORD_ONLY)


def _short_kv_bound(upper: torch.Tensor | None, offsets: torch.Tensor, columns: int) -> int | None:
    # PCP's local segment ends include cached prefixes and the mirrored tail.
    # Query lengths alone would underestimate the visible history.
    batch = offsets.numel() - 1
    if (
        not isinstance(upper, torch.Tensor)
        or upper.device.type != "cpu"
        or upper.dtype not in (torch.int32, torch.int64)
        or upper.ndim != 1
        or upper.numel() < batch
    ):
        return None
    lengths = upper[:batch].numpy()
    cu = offsets.numpy()
    bound = int(lengths.max())
    # Use the tested short-KV range only. Leave longer contexts and
    # inconsistent CPU metadata on the original capacity-based dispatch.
    if not 0 < bound <= min(65536, columns * 128) or (lengths < cu[1:] - cu[:-1]).any():
        return None
    return bound


def store_mx(cache, k, scale, slots):
    """Write all four E8M0 bytes together. Strides of the Triton op are in elements."""
    key, sk = cache
    n = slots.numel()
    if (
        key.dtype != FP8
        or key.shape[1:] != (128, 1, 128)
        or sk.dtype != MX
        or sk.shape != (*key.shape[:3], 4)
        or key.stride(-1) != 1
        or key.stride(1) != 128
        or sk.stride(-1) != 1
        or sk.stride(1) != 4
        or sk.stride(0) % 4
        or sk.storage_offset() % 4
        or k.dtype != FP8
        or k.numel() != n * 128
        or scale is None
        or scale.dtype != MX
        or scale.numel() != n * 4
    ):
        raise RuntimeError("Indexer cache must contain one E4M3[128] and four E8M0 bytes per slot")
    if not n:
        return
    # These are bitwise int32 views, never FP32 scale values. Preserve page
    # strides even when a shared slab backs both component planes.
    dst = sk.view(torch.uint8).view(torch.int32)
    src = scale.view(torch.uint8).contiguous().view(n, 4).view(torch.int32)
    store_indexer_key_scale(
        k.view(torch.uint8).contiguous().view(n, 128),
        src,
        slots.contiguous(),
        key.view(torch.uint8),
        dst,
        block_size=128,
        key_block_stride=key.stride(0),
        scale_block_stride=dst.stride(0),
    )


@dataclass(frozen=True)
class MXPlan:
    cu: torch.Tensor
    used: torch.Tensor
    table: torch.Tensor
    live: int
    # Only needed for eager PCP batches exceeding the FI request/token limit.
    boundaries: tuple[int, ...] | None = None
    max_kv_len: int | None = None
    pcp_prefill: bool = False

    def __call__(self, query, weights, indexer, metadata, scale):
        """Use the native indexer's topk_selector contract for either projection path."""
        query = query.view(-1, indexer.n_head, indexer.head_dim)
        return select_mx(self, query, scale, weights, indexer.k_cache.kv_cache)


class MXPlans:
    """Keep replay addresses stable across steps, independently per draft slot."""

    def __init__(self, vc, max_reqs):
        self.max_reqs = max_reqs
        self.buffers = {}
        self.decode = not vc.model_config.enforce_eager or bool(
            getattr(getattr(vc, "kv_transfer_config", None), "is_kv_consumer", False)
        )

    def build(self, key, common, metadata, *, pcp_prefill=False, short_kv=False):
        cu, used, table = metadata.query_start_loc, metadata.actual_seq_lengths_key, metadata.block_table
        b = used.numel()
        if (
            not 0 < b <= self.max_reqs
            or cu.shape != (b + 1,)
            or used.shape != (b,)
            or table.ndim != 2
            or table.shape[0] != b
            or not 1 <= table.shape[1] <= 32768
        ):
            raise RuntimeError("Bad MX indexer metadata geometry")
        # Decode always captures the full table width. A host-derived short
        # bound must never be frozen into a graph that replays longer contexts.
        if self.decode:
            if b > 256 or common.num_input_tokens > 4096:
                raise RuntimeError("MX decode graph exceeds FI limits")
            if key not in self.buffers:
                opts = dict(device=table.device, dtype=torch.int32)
                self.buffers[key] = (
                    torch.empty(self.max_reqs + 1, **opts),
                    torch.empty(self.max_reqs, **opts),
                    torch.empty((self.max_reqs, table.shape[1]), **opts),
                )
            q, k, pages = self.buffers[key]
            if pages.shape[1] != table.shape[1]:
                raise RuntimeError("Decode block table width changed after allocation")
            q[: b + 1].copy_(cu)
            k[:b].copy_(used)
            pages[:b].copy_(table)
            if b < self.max_reqs:
                q[b + 1 :].copy_(cu[-1:].expand(self.max_reqs - b))
                k[b:].zero_()
                pages[b:].zero_()
            return MXPlan(q[: b + 1], k[:b], pages[:b], common.num_input_tokens)

        live = metadata.num_actual_tokens
        host = common.query_start_loc_cpu
        if (
            not 0 <= live <= common.num_input_tokens
            or host is None
            or host.device.type != "cpu"
            or host.numel() < b + 1
            or int(host[0]) != 0
            or int(host[b]) != live
        ):
            raise RuntimeError("Invalid PCP query boundaries for MX QLI")
        cuts = tuple(host[: b + 1].tolist()) if b > 256 or live > 4096 else None
        bound = None
        if pcp_prefill and short_kv:
            bound = _short_kv_bound(getattr(common, "seq_lens_cpu_upper_bound", None), host[: b + 1], table.shape[1])
        return MXPlan(
            cu.int().contiguous(),
            used.int().contiguous(),
            table.int().contiguous(),
            live,
            cuts,
            max_kv_len=bound,
            pcp_prefill=pcp_prefill,
        )


def select_mx(plan, query, sq, weights, cache):
    from flashinfer import quant_lightning_indexer

    key, sk = cache
    rows = query.shape[0]
    if (
        not isinstance(plan, MXPlan)
        or not 0 < plan.live <= rows
        or query.shape != (rows, 32, 128)
        or query.dtype != FP8
        or sq is None
        or sq.dtype != MX
        or sq.shape != (rows, 32, 2, 2)
        or key.dtype != FP8
        or sk.dtype != MX
        or sk.shape != (*key.shape[:3], 4)
    ):
        raise RuntimeError("Cannot dispatch a non-MX tensor with the MX indexer ABI")

    # The worker owns a flat four-byte scale component. Only the kernel needs pairs.
    sk = sk.unflatten(-1, (2, 2))

    def run(start, end, cu, used, table):
        indices, _ = quant_lightning_indexer(
            query[start:end].contiguous(),
            key,
            weights[start:end].float().contiguous(),
            sq[start:end].contiguous(),
            sk,
            cu,
            used,
            table,
            topk=2048,
            **({"max_kv_len": plan.max_kv_len} if plan.max_kv_len is not None else {}),
        )
        return indices

    if plan.boundaries is None:
        indices = run(0, plan.live, plan.cu, plan.used, plan.table)
        logger.info_once(
            "GLM53 FI QLI hit: direct physical MXFP8 pages, bounded KV=%s", plan.max_kv_len is not None, scope="process"
        )
        if plan.live == rows:
            return indices
        out = indices.new_full((rows, 1, 2048), -1)
        out[: plan.live].copy_(indices)
        return out

    # TODO: Remove chunking when FI supports larger eager batches. Keep
    # right-aligned causal visibility, original page IDs and a single K write.
    out = torch.full((rows, 1, 2048), -1, device=query.device, dtype=torch.int32)
    cuts = plan.boundaries
    i = 0
    while i < len(cuts) - 1:
        j = i + 1
        start = cuts[i]
        if cuts[j] - start > 4096:
            for lo in range(start, cuts[j], 4096):
                hi = min(lo + 4096, cuts[j])
                cu = torch.arange(2, dtype=torch.int32, device=query.device) * (hi - lo)
                out[lo:hi].copy_(run(lo, hi, cu, plan.used[i:j] - (cuts[j] - hi), plan.table[i:j]))
        else:
            while j + 1 < len(cuts) and j - i < 256 and cuts[j + 1] - start <= 4096:
                j += 1
            if cuts[j] > start:
                out[start : cuts[j]].copy_(
                    run(start, cuts[j], plan.cu[i : j + 1] - start, plan.used[i:j], plan.table[i:j])
                )
        i = j
    return out
