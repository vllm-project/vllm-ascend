# SPDX-License-Identifier: Apache-2.0
"""Physical layout of the NOVA-KV dual-vector GQA cache."""

from dataclasses import dataclass, fields, replace
from math import lcm

import torch
from vllm.config import VllmConfig
from vllm.utils.math_utils import cdiv
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheSpec, KVQuantMode, MambaSpec

from vllm_ascend.core.kv_cache_compat import FullAttentionSpec
from vllm_ascend.core.kv_cache_interface import AscendPackedAttentionSpec
from vllm_ascend.quantization.methods.kv_cache.nova_kv import HEAD_DIM, NUM_GROUPS, SCALE_LANES, attention_layer_types

# Each token and KV head stores two uint8 index planes and two BF16 RMS values.
KERNEL_BLOCK_SIZE = 128
SLOT_BYTES = 2 * NUM_GROUPS + torch.bfloat16.itemsize * SCALE_LANES


def nova_kv_attention_spec(spec: AttentionSpec) -> AttentionSpec:
    """Report the same slot cost for the one-token hybrid probe and the worker."""
    if spec.head_size != HEAD_DIM or spec.head_size_v != HEAD_DIM:
        raise ValueError("NOVA-KV GQA requires D256 K/V inputs")
    if spec.tokens_per_state != 1 or spec.num_head_slots is not None:
        raise ValueError("NOVA-KV GQA requires one state per token and one slot per KV head")
    if spec.state_content_bytes is not None:
        if (
            spec.dtype != torch.uint8
            or spec.kv_quant_mode != KVQuantMode.CUSTOM
            or spec.state_content_bytes != SLOT_BYTES
        ):
            raise ValueError("NOVA-KV GQA requires unpacked K/V or a matching NOVA-KV slot")
        return spec
    return replace(spec, dtype=torch.uint8, kv_quant_mode=KVQuantMode.CUSTOM, state_content_bytes=SLOT_BYTES)


def nova_kv_hybrid_block_size(config: VllmConfig, attention_bytes: int, state_bytes: int, alignment: int) -> int | None:
    """Pack GDN states across a full BLNHC block, including the optional BF16 MTP layer."""
    layers = attention_layer_types(config.model_config.hf_text_config)
    attention_layers = layers.count("full_attention")
    state_layers = layers.count("linear_attention")
    if not attention_layers or not state_layers or config.scheduler_config.disable_hybrid_kv_cache_manager:
        return None

    row_bytes = attention_layers * attention_bytes
    spec = config.speculative_config
    if spec is not None:
        draft = spec.draft_model_config
        if draft is None:
            return None
        heads = draft.get_num_kv_heads(spec.draft_parallel_config or config.parallel_config)
        row_bytes += 2 * heads * draft.get_head_size() * torch.bfloat16.itemsize

    # Charge one partial attention block for prefix granularity and one kernel
    # page per group as a scheduling penalty. Otherwise equally dense layouts
    # favor one GDN layer per group, multiplying the block tables on every step.
    step = lcm(alignment, config.cache_config.block_size)
    # A mixed target/draft block can narrowly miss a whole GDN state. Allow
    # at most one target kernel page of slack across the entire block.
    slack = KERNEL_BLOCK_SIZE * attention_bytes if spec is not None else 0
    candidates = []
    for groups in range(1, state_layers + 1):
        states = cdiv(state_layers, groups)
        tokens = step * max(1, cdiv(states * state_bytes - slack, step * row_bytes))
        # A chunk can be smaller than one state. Keep the smallest packed
        # block in that case and let the scheduler validate checkpoint splits.
        if states == 1 or tokens <= config.scheduler_config.max_num_batched_tokens:
            charged_tokens = max(tokens, cdiv(states * state_bytes, row_bytes))
            cost = (groups + 1) * charged_tokens + groups * KERNEL_BLOCK_SIZE
            candidates.append((cost, tokens))
    return min(candidates)[1]


@dataclass(frozen=True, kw_only=True)
class NovaKVGQACacheSpec(AscendPackedAttentionSpec):
    @classmethod
    def from_spec(cls, spec: FullAttentionSpec) -> "NovaKVGQACacheSpec":
        if spec.block_size <= 0 or spec.block_size % KERNEL_BLOCK_SIZE:
            raise ValueError("NOVA-KV requires a positive cache block size divisible by 128")
        packed = nova_kv_attention_spec(spec)
        return cls(**{f.name: getattr(packed, f.name) for f in fields(packed) if f.init})

    def get_packed_cache_layout(self, kernel_block_size: int):
        if kernel_block_size <= 0 or kernel_block_size % 128 or self.block_size % kernel_block_size:
            raise ValueError("NOVA-KV kernel blocks must divide the manager block and be a multiple of 128")
        splits = self.block_size // kernel_block_size
        if self.page_size_bytes % (2 * splits):
            raise ValueError("NOVA-KV split pages must be evenly padded and BF16 aligned")
        codes = (self.num_kv_heads, NUM_GROUPS, kernel_block_size)
        scales = (self.num_kv_heads, SCALE_LANES, kernel_block_size)
        return (codes, codes, scales), (torch.uint8, torch.uint8, torch.bfloat16)


def nova_kv_cache_spec(spec: KVCacheSpec, *, full_attention: bool, layer_name: str) -> NovaKVGQACacheSpec:
    """Only convert plain full attention, both before and after layout bridging."""
    if not full_attention or type(spec) is not FullAttentionSpec:
        raise ValueError(f"NOVA-KV requires unpacked full attention for {layer_name}")
    return NovaKVGQACacheSpec.from_spec(spec)


def align_nova_kv_pages(specs: dict[str, KVCacheSpec]) -> None:
    """Align kernel slices and account for mixed-block slack before grouping GDN layers."""
    state_sizes = set()
    targets = {}
    total = 0
    has_draft = False
    for name, spec in specs.items():
        if isinstance(spec, MambaSpec):
            state_sizes.add(spec.page_size_bytes)
            continue
        if not isinstance(spec, FullAttentionSpec) or spec.block_size % KERNEL_BLOCK_SIZE:
            raise ValueError(f"Unsupported NOVA-KV cache geometry for {name}.")
        splits = spec.block_size // KERNEL_BLOCK_SIZE
        aligned = replace(spec, block_stride_alignment=torch.bfloat16.itemsize * splits, page_size_padded=None)
        specs[name] = aligned
        total += aligned.page_size_bytes
        if isinstance(aligned, NovaKVGQACacheSpec):
            targets[name] = aligned
        else:
            has_draft = True

    if not targets or not has_draft or len(state_sizes) != 1:
        return
    # The upstream planner counts states using the sum of attention page
    # sizes, before stride alignment. Spread any shortfall evenly across
    # target pages so their views stay identical and the draft stays dense.
    gap = -total % next(iter(state_sizes))
    target = next(iter(targets.values()))
    alignment = torch.bfloat16.itemsize * (target.block_size // KERNEL_BLOCK_SIZE)
    extra = cdiv(gap, len(targets) * alignment) * alignment
    if 0 < extra * len(targets) <= KERNEL_BLOCK_SIZE * target.num_kv_heads * SLOT_BYTES:
        for name, packed in targets.items():
            specs[name] = replace(packed, page_size_padded=packed.page_size_bytes + extra)


def nova_kv_layer_spans(span, pages: int):
    """Describe the same interleaved byte ranges used by nova_kv_page_layout.

    The planner reports a single range per layer. Its block stride is shared
    by all pages, while the offset and length apply to the whole manager block.
    """
    if pages == 1:
        return (span,)
    start, stride, size = span.offset // pages, span.block_stride // pages, span.length // pages
    return tuple(span._replace(offset=start + i * stride, length=size) for i in range(pages))


def nova_kv_page_layout(
    spec: AttentionSpec, backing: torch.Tensor, start: int, block_stride: int, num_blocks: int, kernel_size: int
) -> tuple[torch.Tensor, list[tuple[int, ...]], tuple[torch.dtype, ...], int]:
    """Map the planner's per-layer byte range to interleaved kernel pages.

    Divide each layer's offset, size and the common block stride equally among
    the kernel pages. This keeps flattened page IDs linear across manager blocks.
    """
    if kernel_size <= 0 or spec.block_size % kernel_size:
        raise ValueError("Invalid NOVA-KV kernel block size.")
    splits = spec.block_size // kernel_size
    if isinstance(spec, NovaKVGQACacheSpec):
        shapes, dtypes = spec.get_packed_cache_layout(kernel_size)
    elif type(spec) is FullAttentionSpec and spec.dtype == torch.bfloat16 and spec.state_content_bytes is None:
        # Native MTP consumes page-local [K | V] in NHD order.
        prefix = (kernel_size, spec.num_kv_heads)
        shapes = ((*prefix, spec.head_size), (*prefix, spec.head_size_v))
        dtypes = (spec.dtype, spec.dtype)
    else:
        raise ValueError("Unsupported NOVA-KV draft cache.")
    if (
        start < 0
        or start + spec.page_size_bytes > block_stride
        or start % splits
        or spec.page_size_bytes % splits
        or block_stride % splits
        or num_blocks <= 0
        or num_blocks * block_stride > backing.nbytes
    ):
        raise ValueError("Invalid NOVA-KV block placement.")
    stride = block_stride // splits
    offset = start // splits
    pages = num_blocks * splits
    span = (pages - 1) * stride + spec.page_size_bytes // splits
    return backing[offset : offset + span], [(pages, *shape) for shape in shapes], dtypes, stride
