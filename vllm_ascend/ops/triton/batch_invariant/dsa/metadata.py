# SPDX-License-Identifier: Apache-2.0
"""Map packed queries to their request and causal KV length."""

import torch
import triton
import triton.language as tl


@triton.jit
def expand_metadata(CU, SEQ, OWNERS, LENGTHS, QUERY_CU, TOKENS,
                    CS: tl.constexpr, SS: tl.constexpr,
                    WRITE_CUM: tl.constexpr, BLOCK: tl.constexpr):
    request = tl.program_id(0)
    begin = tl.load(CU + (request - 1) * CS, mask=request > 0, other=0)
    end = tl.load(CU + request * CS)
    sequence = tl.load(SEQ + request * SS)
    offsets = tl.arange(0, BLOCK)
    for start in range(begin, end, BLOCK):
        token = start + offsets
        valid = (token < end) & (token < TOKENS)
        tl.store(OWNERS + token, request, mask=valid)
        tl.store(LENGTHS + token, sequence - end + token + 1, mask=valid)
        if WRITE_CUM:
            tl.store(QUERY_CU + token, token + 1, mask=valid)


def prepare_query_metadata(cumulative, sequence, tokens, *, need_cumulative=False):
    requests = sequence.numel()
    if (requests < 1 or tokens < requests or sequence.ndim != 1
            or cumulative.shape != sequence.shape or cumulative.device != sequence.device
            or cumulative.dtype not in (torch.int32, torch.int64)
            or sequence.dtype not in (torch.int32, torch.int64)):
        raise ValueError('Malformed packed-query metadata')
    if tokens == requests:
        cum = (torch.arange(1, tokens+1, device=sequence.device, dtype=cumulative.dtype)
               if need_cumulative else None)
        return None, sequence, cum
    if sequence.device.type == 'cpu':
        # CPU specification for routing tests; production entry points require NPU.
        starts = torch.cat((torch.zeros_like(cumulative[:1]), cumulative[:-1]))
        owners = torch.repeat_interleave(torch.arange(requests, device=sequence.device),
                                        (cumulative-starts).long(), output_size=tokens)
        lengths = sequence[owners]-cumulative[owners]+torch.arange(
            tokens, device=sequence.device, dtype=torch.promote_types(sequence.dtype, cumulative.dtype))+1
        cum = torch.arange(1, tokens+1, dtype=cumulative.dtype) if need_cumulative else None
        return owners, lengths, cum
    if sequence.device.type != 'npu':
        raise ValueError('Only NPU metadata expansion is supported')

    # A captured bucket can be larger than the live packed query on replay.
    # Unwritten padded rows must never select arbitrary KV owners or lengths.
    owners = torch.zeros(tokens, dtype=torch.int64, device=sequence.device)
    lengths = torch.zeros(tokens, dtype=torch.promote_types(sequence.dtype, cumulative.dtype), device=sequence.device)
    cum = torch.zeros(tokens, dtype=cumulative.dtype, device=sequence.device) if need_cumulative else None
    expand_metadata[(requests,)](
        cumulative, sequence, owners, lengths, cum if cum is not None else owners, tokens,
        CS=cumulative.stride(0), SS=sequence.stride(0), WRITE_CUM=need_cumulative, BLOCK=256)
    return owners, lengths, cum
