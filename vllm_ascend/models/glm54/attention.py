# SPDX-License-Identifier: Apache-2.0

import torch
import torch.nn.functional as F

from vllm_ascend.hisparse.c8 import compact_c8_indices


def _merge_banks(first, local):
    outputs = torch.stack((first[0].float(), local[0].float()))
    maxima = torch.stack((first[1].squeeze(0), local[1].squeeze(0))).float()
    sums = torch.stack((first[2].squeeze(0), local[2].squeeze(0))).float()
    valid = sums > 0
    maxima = maxima.masked_fill(~valid, -torch.inf)
    maximum = maxima.amax(dim=0, keepdim=True)
    maximum = torch.where(valid.any(dim=0, keepdim=True), maximum, 0)
    mass = (maxima - maximum).exp() * sums
    denominator = mass.sum(dim=0)
    denominator = torch.where(denominator > 0, denominator, 1)
    outputs = outputs.masked_fill(~valid.unsqueeze(-1), 0)
    return ((outputs * mass.unsqueeze(-1)).sum(dim=0) / denominator.unsqueeze(-1)).to(first[0].dtype)


def two_bank_mla_quant(
    q_latent: torch.Tensor,
    q_rope: torch.Tensor,
    first_cache: tuple[torch.Tensor, ...],
    local_cache: tuple[torch.Tensor, ...],
    first_indices: torch.Tensor,
    block_table: torch.Tensor,
    query_start_loc: torch.Tensor,
    seq_lens: torch.Tensor,
    window: int,
    scale: float,
    local_block_table: torch.Tensor | None = None,
    *,
    quant_block_size: int,
    sfa_impl,
) -> torch.Tensor:
    """Joint attention over two resident INT8 banks using sparse attention statistics."""
    # DeviceOperator imports the registered operators, which also import it.
    from vllm_ascend.device.device_op import DeviceOperator

    if quant_block_size != 128 or q_latent.shape[-1] != 512 or q_rope.shape[-1] != 64:
        raise ValueError("Quantized two-bank MLA requires latent512/RoPE64 and tile128")
    if any(len(bank) != 1 or bank[0].dtype != torch.int8 for bank in (first_cache, local_cache)):
        raise ValueError("Quantized two-bank MLA requires two packed INT8 caches")
    tokens = q_latent.shape[0]
    if tokens == 0:
        return torch.empty_like(q_latent)
    query_lens = query_start_loc[1:] - query_start_loc[:-1]
    request_ids = torch.repeat_interleave(
        torch.arange(query_lens.numel(), device=q_latent.device), query_lens, output_size=tokens
    )
    positions = (
        seq_lens[request_ids]
        - query_lens[request_ids]
        + torch.arange(tokens, device=q_latent.device)
        - query_start_loc[request_ids]
    )
    selected = first_indices.reshape(tokens, -1)
    selected = selected.masked_fill((selected < 0) | (selected > positions[:, None]), -1)
    local = positions[:, None] - torch.arange(window - 1, -1, -1, device=q_latent.device)
    local = local.masked_fill(local < 0, -1)
    local_block_table = block_table if local_block_table is None else local_block_table
    packed_query = torch.cat((q_latent, q_rope), dim=-1)
    results = []
    for bank, indices, table in ((first_cache, selected, block_table), (local_cache, local, local_block_table)):
        indices = compact_c8_indices(indices.to(torch.int32))
        indices = F.pad(indices, (0, -indices.shape[-1] % quant_block_size), value=-1).unsqueeze(1)
        results.append(
            DeviceOperator.execute_sparse_flash_attention_process(
                sfa_impl,
                q_latent,
                q_rope,
                bank,
                indices,
                None,
                query_start_loc[1:],
                seq_lens,
                block_table=table,
                sparse_mode=0,
                return_lse=True,
                packed_query=packed_query,
            )
        )
    return _merge_banks(*results)
