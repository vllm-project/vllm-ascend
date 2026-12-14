"""Compute a canonical chunk-aligned prompt prefix with the Ascend inference operator."""

from functools import lru_cache
from contextvars import ContextVar

import torch
from fla_npu.ops.ascendc import chunk_gated_delta_rule_fwd
from vllm_ascend.ops.triton.fused_gdn_gating import fused_gdn_gating_patch


scheduler_spans = ContextVar("q4_scheduler_prompt_spans", default=None)


def prefix_length(prompt_tokens):
    # Leave the final prompt row on the recurrent path, including one-row prompts.
    return max(0, (prompt_tokens - 1) // 32 * 32)


@lru_cache(maxsize=64)
def layout(lengths):
    offsets, chunks = [0], []
    for i, length in enumerate(lengths):
        if length <= 0 or length % 32:
            raise ValueError(f"Unaligned GDN prefix span: {length}")
        offsets.append(offsets[-1] + length)
        for j in range(length // 32):
            chunks.extend((i, j))
    return tuple(offsets), tuple(chunks)


def prefix_forward(q, k, v, a, b, alog, bias, state, lengths):
    from vllm_ascend.ops.triton.triton_utils import init_device_properties_triton

    init_device_properties_triton()
    offsets, chunks = layout(tuple(lengths))
    gate, beta = fused_gdn_gating_patch(
        alog, a.contiguous(), b.contiguous(), bias, output_head_major=False, output_raw_beta=True
    )
    out, end, *_ = chunk_gated_delta_rule_fwd(
        q.contiguous().unsqueeze(0),
        k.contiguous().unsqueeze(0),
        v.contiguous().unsqueeze(0),
        gate.reshape(1, len(q), -1).float().contiguous(),
        beta.reshape(1, len(q), -1).to(v.dtype).contiguous(),
        initial_state=state.contiguous(),
        output_final_state=True,
        chunk_size=32,
        cu_seqlens=offsets,
        chunk_indices=chunks,
        scale=k.shape[-1] ** -0.5,
        layout="BSND",
        use_exp2=False,
        use_qk_l2norm_in_kernel=True,
        use_beta_sigmoid_in_kernel=True,
        allow_neg_eigval=False,
        disable_recompute=False,
        state_v_first=True,
    )
    return out.reshape_as(v), end


def actor_prompt_tokens(batch):
    ids = batch["input_ids"]
    if len(ids.unbind()) != 1:
        raise ValueError("The phase-aware actor requires the configured single-sequence microbatch")
    if "q4_prompt_tokens" in batch:
        length = int(batch["q4_prompt_tokens"].reshape(-1)[0])
    elif "prompts" in batch and batch["prompts"].is_nested:
        length = batch["prompts"].unbind()[0].numel()
    elif (
        "attention_mask" in batch
        and not batch["attention_mask"].is_nested
        and "response_mask" in batch
        and not batch["response_mask"].is_nested
    ):
        width = batch["attention_mask"].shape[-1] - batch["response_mask"].shape[-1]
        length = int(batch["attention_mask"][0, :width].sum())
    else:
        # Response mask contains exactly the response positions (including EOS);
        # masked loss elements are still physical input rows.
        field = next(
            (
                k
                for k in ("responses", "response_mask", "loss_mask")
                if k in batch and batch[k].is_nested
            ),
            None,
        )
        if field is None:
            raise ValueError(f"Missing prompt boundary in actor fields {tuple(batch.keys())}")
        length = ids.unbind()[0].numel() - batch[field].unbind()[0].numel()
    if not 0 < length <= ids.unbind()[0].numel():
        raise ValueError("Invalid unpadded prompt boundary")
    return length


def actor_prefix(batch):
    return prefix_length(actor_prompt_tokens(batch))


def make_plan(spans, lengths, num_decodes, starts):
    if spans is None:
        return None
    bounds = [0]
    for length in lengths:
        bounds.append(bounds[-1] + length)
    rows = spans[num_decodes : num_decodes + len(lengths)]
    if len(rows) < len(lengths) and not any(lengths[len(rows) :]):
        rows = (*rows, *((0, 0, 0),) * (len(lengths) - len(rows)))
    if len(rows) != len(lengths) or any(
        count != length for (_, count, _), length in zip(rows, lengths)
    ):
        raise ValueError(f"GDN scheduler and attention layouts differ: {rows}, {lengths}")
    cuts = [max(0, min(count, end - start)) for start, count, end in rows]
    if not any(cuts):
        return None
    if any(cut and (cut % 32 or start % 32) for cut, (start, _, _) in zip(cuts, rows)):
        raise ValueError(f"A scheduled chunk crosses the agreed 32-token boundary: {rows}")

    def group(part):
        indexes, tokens, sizes = [], [], []
        for i, (begin, cut, length) in enumerate(zip(bounds, cuts, lengths)):
            lo, hi = (begin, begin + cut) if part == "prefix" else (begin + cut, begin + length)
            if hi > lo:
                indexes.append(i)
                tokens.extend(range(lo, hi))
                sizes.append(hi - lo)
        size = len(tokens)
        if size == 0:
            return None
        if size == bounds[-1]:
            selection = None
        elif tokens[-1] - tokens[0] + 1 == size:
            selection = slice(tokens[0], tokens[-1] + 1)
        else:
            selection = torch.tensor(tokens, device=starts.device, dtype=torch.long)
        states = (
            None
            if len(indexes) == len(lengths)
            else torch.tensor(indexes, device=starts.device, dtype=torch.long)
        )
        head = (tuple(sizes), selection, states)
        if part == "prefix":
            return head
        from q4_recurrent import prefill_layout

        offsets = torch.tensor([0, *sizes], device=starts.device, dtype=torch.int32).cumsum(
            0, dtype=torch.int32
        )
        return (*head, prefill_layout(offsets, size))

    return group("prefix"), group("tail")


def packet_forward(
    query, key, value, a, b, starts, slots, has_state, state, params, layer, normal_layout, plan
):
    from q4_recurrent import q4_recur_prefill

    if plan is None:
        return q4_recur_prefill(
            query, key, value, a, b, starts, slots, has_state, state, params, layer, normal_layout
        )
    from fla_npu.ops.ascendc import recurrent_gated_delta_rule
    from vllm_ascend.ops.triton.mamba.state_index import gather_ssm_states, scatter_ssm_states_

    q, k, v = (t.squeeze(0) for t in (query, key, value))
    buffers = (q, k, v, a, b)
    initial = gather_ssm_states(state, slots, has_state).contiguous()
    output = torch.empty_like(v)
    for chunk, group in enumerate(plan):
        if group is None:
            continue
        sizes, selection, states = group[:3]
        if isinstance(selection, slice):
            qq, kk, vv, aa, bb = (t[selection] for t in buffers)
        else:
            qq, kk, vv, aa, bb = (
                t.index_select(0, selection) if selection is not None else t for t in buffers
            )
        h = initial.index_select(0, states) if states is not None else initial
        if chunk == 0:
            y, new = prefix_forward(qq, kk, vv, aa, bb, layer.A_log, layer.dt_bias, h, sizes)
        else:
            scratch = torch.cat((torch.zeros_like(h[:1]), h))
            cu, ids = group[3]
            # Both phase paths consume raw gate and beta, including mixed packets.
            args = dict(
                use_qk_l2norm_in_kernel=True,
                use_gate_in_kernel=True,
                use_beta_sigmoid_in_kernel=True,
                A_log=layer.A_log.float().contiguous(),
                dt_bias=layer.dt_bias.float().contiguous(),
            )
            y = recurrent_gated_delta_rule(
                qq.contiguous(),
                kk.contiguous(),
                vv.contiguous(),
                scratch,
                g=aa.contiguous(),
                beta=bb.contiguous(),
                scale=kk.shape[-1] ** -0.5,
                actual_seq_lengths=cu,
                ssm_state_indices=ids,
                **args,
            )
            new = scratch[1:]
        if states is None:
            initial = new
        else:
            initial.index_copy_(0, states, new)
        if selection is None:
            output = y.reshape_as(v)
        elif isinstance(selection, slice):
            output[selection].copy_(y.reshape_as(vv))
        else:
            output.index_copy_(0, selection, y.reshape_as(vv))
    scatter_ssm_states_(state, slots, initial)
    return output.unsqueeze(0)
