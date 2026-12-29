import torch
import torch.nn.functional as F
from vllm.v1.attention.backends.utils import PAD_SLOT_ID


def causal_conv1d_ref(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    initial_states: torch.Tensor | None = None,
    return_final_states: bool = False,
    final_states_out: torch.Tensor | None = None,
    activation: str | None = "silu",
):
    """
    PyTorch reference implementation of causal_conv1d.

    Args:
        x: (batch, dim, seqlen)
        weight: (dim, width)
        bias: (dim,)
        initial_states: (batch, dim, width - 1)
        final_states_out: (batch, dim, width - 1)
        return_final_states: bool
        activation: str

    Returns:
        out: (batch, dim, seqlen)
        final_states_out: (batch, dim, width - 1) if return_final_states
    """
    if activation not in [None, "silu", "swish"]:
        raise NotImplementedError("activation must be None, silu, or swish")
    dtype_in = x.dtype
    x = x.to(weight.dtype)
    seqlen = x.shape[-1]
    dim, width = weight.shape

    if initial_states is None:
        out = F.conv1d(x, weight.unsqueeze(1), bias, padding=width - 1, groups=dim)
    else:
        x = torch.cat([initial_states, x], dim=-1)
        out = F.conv1d(x, weight.unsqueeze(1), bias, padding=0, groups=dim)
    out = out[..., :seqlen]

    if return_final_states:
        final_states = F.pad(x, (width - 1 - x.shape[-1], 0)).to(dtype_in)
        if final_states_out is not None:
            final_states_out.copy_(final_states)
        else:
            final_states_out = final_states
    out = (out if activation is None else F.silu(out)).to(dtype=dtype_in)
    return (out, None) if not return_final_states else (out, final_states_out)


def causal_conv1d_fn(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    activation: str | None = "silu",
    conv_states: torch.Tensor | None = None,
    has_initial_state: torch.Tensor | None = None,
    cache_indices: torch.Tensor | None = None,
    query_start_loc: torch.Tensor | None = None,
    pad_slot_id: int = PAD_SLOT_ID,
):
    """
    PyTorch implementation of causal_conv1d_fn.

    Args:
        x: (dim, cu_seq_len) for varlen
        weight: (dim, width)
        bias: (dim,)
        activation: str
        conv_states: (..., dim, width - 1)
        has_initial_state: (batch) bool
        cache_indices: (batch) int32
        query_start_loc: (batch + 1) int32
        pad_slot_id: int

    Returns:
        out: (batch, dim, seqlen)
    """

    if activation not in [None, "silu", "swish"]:
        raise NotImplementedError("activation must be None, silu, or swish")

    if query_start_loc is None:
        raise RuntimeError("causal_conv1d_fn requires query_start_loc for varlen inputs.")
    if cache_indices is None:
        raise RuntimeError("causal_conv1d_fn requires cache_indices.")
    if has_initial_state is None:
        raise RuntimeError("causal_conv1d_fn requires has_initial_state.")
    if conv_states is None:
        raise RuntimeError("causal_conv1d_fn requires conv_states.")

    if x.stride(-1) != 1:
        x = x.contiguous()
    bias = bias.contiguous() if bias is not None else None

    # Normalize x to [dim, total_tokens]
    if x.dim() == 3:
        if x.shape[0] == 1:
            x = x.squeeze(0)
        elif x.shape[1] == 1:
            x = x.squeeze(1).transpose(0, 1)
        else:
            raise RuntimeError(f"Unsupported x shape for causal_conv1d_fn: {tuple(x.shape)}")
    if x.dim() != 2:
        raise RuntimeError(f"Unsupported x ndim for causal_conv1d_fn: {x.dim()}")

    feature_dim = x.shape[0]
    if weight.shape[0] != feature_dim and weight.shape[1] == feature_dim:
        weight = weight.transpose(0, 1)
    weight = weight.contiguous()
    dim, width = weight.shape
    if dim != feature_dim:
        raise RuntimeError(
            f"causal_conv1d_fn: weight dim mismatch, x dim={feature_dim}, weight.shape={tuple(weight.shape)}"
        )

    state_len = width - 1
    if conv_states.shape[-2] != dim and conv_states.shape[-1] == dim:
        conv_states = conv_states.transpose(-1, -2)
    if conv_states.shape[-2] != dim:
        raise RuntimeError(
            f"causal_conv1d_fn: conv_states dim mismatch, "
            f"expected dim={dim}, conv_states.shape={tuple(conv_states.shape)}"
        )
    if conv_states.shape[-1] < state_len:
        raise RuntimeError(f"causal_conv1d_fn: conv_states too short, need >= {state_len}, got {conv_states.shape[-1]}")

    seqlens = (query_start_loc[1:] - query_start_loc[:-1]).tolist()
    splits = torch.split(x, seqlens, dim=-1)

    out_chunks = []
    for i, x_s in enumerate(splits):
        cache_idx = int(cache_indices[i].item())
        if cache_idx == pad_slot_id:
            continue

        state = conv_states[cache_idx]
        init_state = state[..., :state_len].unsqueeze(0) if bool(has_initial_state[i].item()) else None
        out_ref, final_state = causal_conv1d_ref(
            x_s.unsqueeze(0),
            weight,
            bias,
            activation=activation,
            return_final_states=True,
            initial_states=init_state,
        )
        state[..., :state_len].copy_(final_state.squeeze(0))
        out_chunks.append(out_ref.squeeze(0))

    if not out_chunks:
        return x.new_zeros((dim, 0))
    return torch.cat(out_chunks, dim=-1)


def _update_indexed_tokens(
    x: torch.Tensor,
    history: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    activation: str | None,
    slots: torch.Tensor,
    pad_slot_id: int,
    null_block_id: int | None,
) -> torch.Tensor:
    """Run one convolution for all rows, including ordered repeats of a slot."""
    batch, dim = x.shape
    length = weight.shape[-1] - 1
    if slots.shape[0] < batch:
        raise ValueError("causal_conv1d_update: expected a state index for each decode token")
    slots = slots[:batch]
    if slots.ndim == 2:
        slots = slots[:, 0]
    slots = slots.to(device=x.device, dtype=torch.long)
    padding = slots == pad_slot_id
    if null_block_id is not None:
        padding |= slots == null_block_id

    tokens = x.to(history.dtype)
    if length == 0:
        # A width-one filter has no history, even for repeated slots.
        out, _ = causal_conv1d_ref(tokens.unsqueeze(-1), weight, bias, activation=activation)
        return torch.where(padding[:, None], x, out.squeeze(-1).to(x.dtype))

    # Keep padding separate from live slot zero. Only the batch shape, not
    # an index value, determines whether we need to group repeated slots.
    keys = slots.masked_fill(padding, -1)
    order = None
    if batch > 1:
        # TODO: Drop the exact FP32 sort keys once stable integer argsort no longer
        # falls back to AiCPU. Page IDs below 2**24 are exactly representable.
        order = torch.argsort(keys.float() if history.shape[0] <= 2**24 else keys, stable=True)
        keys = keys.index_select(0, order)
        tokens = tokens.index_select(0, order)

    # Select pages before slicing the MTP extension to avoid a full cache copy.
    pages = keys.clamp_min(0)
    selected = history.index_select(0, pages)
    old = selected[..., :length]
    if order is None:
        window = torch.cat((old, tokens.unsqueeze(-1)), dim=-1)
    else:
        # A slot's timeline is its old history followed by its tokens in input
        # order. Row j in the group consumes the window starting at offset j.
        first = torch.searchsorted(keys, keys)
        offset = torch.arange(batch, device=x.device) - first
        columns = offset[:, None] + torch.arange(length + 1, device=x.device)
        source = torch.where(
            columns < length,
            first[:, None] * length + columns,
            batch * length + first[:, None] + columns - length,
        )
        bank = torch.cat((old.transpose(1, 2).reshape(batch * length, dim), tokens))
        window = bank.index_select(0, source.flatten()).view(batch, length + 1, dim).transpose(1, 2)

    result = F.conv1d(window.to(weight.dtype), weight.unsqueeze(1), bias, groups=dim).squeeze(-1)
    if activation is not None:
        result = F.silu(result)
    result = result.to(history.dtype).to(x.dtype)

    # All writes to a repeated page must carry its last update. Live zero
    # sorts after padding, which maps to the same page but keeps its history.
    old.copy_(torch.where((keys >= 0)[:, None, None], window[..., 1:], old))
    if order is not None:
        last = torch.searchsorted(pages, pages, right=True) - 1
        selected = selected.index_select(0, last)
        result = torch.empty_like(x).index_copy_(0, order, result)
    history.index_copy_(0, pages, selected)
    return torch.where(padding[:, None], x, result)


def causal_conv1d_update(
    x: torch.Tensor,
    conv_state: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    activation: bool | str | None = None,
    conv_state_indices: torch.Tensor | None = None,
    num_accepted_tokens: torch.Tensor | None = None,
    query_start_loc: torch.Tensor | None = None,
    pad_slot_id: int = PAD_SLOT_ID,
    *,
    null_block_id: int | None = None,
):
    """
    PyTorch implementation of causal_conv1d_update.

    Args:
        x: Input tensor
        conv_state: (..., dim, state_len)
        weight: (dim, width)
        bias: (dim,)
        activation: str
        conv_state_indices: (batch,) int32
        num_accepted_tokens: (batch,) int32
        query_start_loc: (batch + 1,) int32
        pad_slot_id: int
        null_block_id: Optional null page for indexed single-token updates.

    Returns:
        out: same shape as x
    """
    if isinstance(activation, bool):
        activation = "silu" if activation is True else None
    elif activation is not None:
        assert activation in ["silu", "swish"]

    feature_dim = x.shape[-1] if query_start_loc is None else x.shape[1]
    if weight.shape[0] != feature_dim and weight.shape[1] == feature_dim:
        weight = weight.transpose(0, 1)
    weight = weight.contiguous()
    dim, width = weight.shape
    if dim != feature_dim:
        raise RuntimeError(
            f"causal_conv1d_update: weight dim mismatch, feature_dim={feature_dim}, weight.shape={tuple(weight.shape)}"
        )

    if conv_state.shape[-2] != dim and conv_state.shape[-1] == dim:
        # Accept both (..., dim, state_len) and (..., state_len, dim) inputs.
        conv_state = conv_state.transpose(-1, -2)
    if conv_state.shape[-2] != dim:
        raise RuntimeError(
            f"causal_conv1d_update: conv_state dim mismatch, "
            f"expected dim={dim}, conv_state.shape={tuple(conv_state.shape)}"
        )

    state_len = width - 1
    if conv_state.shape[-1] < state_len:
        raise RuntimeError(
            f"causal_conv1d_update: conv_state too short, need >= {state_len}, got {conv_state.shape[-1]}"
        )

    # One index per token gives a fixed-shape update without host reads during
    # capture. Empty batches or caches, variable-length sequences and speculative
    # windows keep the existing paths below.
    if (
        x.ndim == 2
        and x.shape[0] > 0
        and conv_state.shape[0] > 0
        and query_start_loc is None
        and num_accepted_tokens is None
        and conv_state_indices is not None
    ):
        return _update_indexed_tokens(
            x, conv_state, weight, bias, activation, conv_state_indices, pad_slot_id, null_block_id
        )

    original_x_dtype = x.dtype
    x = x.to(conv_state.dtype)
    out = x.clone()

    def _select_state(i: int) -> torch.Tensor | None:
        if conv_state_indices is not None:
            idx = int(conv_state_indices[i].item())
            if idx == pad_slot_id:
                return None
            state = conv_state[idx]
        else:
            state = conv_state[i]
        return state

    def _run_one(seq_tokens: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        # seq_tokens: [L, dim] -> [1, dim, L]
        x_ref = seq_tokens.transpose(0, 1).unsqueeze(0)
        init_state = state[..., :state_len].unsqueeze(0)
        out_ref, final_state = causal_conv1d_ref(
            x_ref,
            weight,
            bias,
            initial_states=init_state,
            return_final_states=True,
            activation=activation,
        )
        state[..., :state_len].copy_(final_state.squeeze(0))
        # [1, dim, L] -> [L, dim]
        return out_ref.squeeze(0).transpose(0, 1)

    if query_start_loc is None:
        if x.dim() == 2:
            batch = x.shape[0]
            for i in range(batch):
                state = _select_state(i)
                if state is None:
                    continue
                seq_tokens = x[i : i + 1]
                if num_accepted_tokens is not None:
                    accepted = int(num_accepted_tokens[i].item())
                    if accepted <= 0:
                        continue
                    seq_tokens = seq_tokens[:accepted]
                out_i = _run_one(seq_tokens, state)
                out[i : i + out_i.shape[0]] = out_i
        else:
            batch = x.shape[0]
            for i in range(batch):
                state = _select_state(i)
                if state is None:
                    continue
                seq_tokens = x[i]
                if num_accepted_tokens is not None:
                    accepted = int(num_accepted_tokens[i].item())
                    if accepted <= 0:
                        continue
                    seq_tokens = seq_tokens[:accepted]
                out_i = _run_one(seq_tokens, state)
                out[i, : out_i.shape[0]] = out_i
    else:
        assert conv_state_indices is not None
        batch = conv_state_indices.size(0)
        for i in range(batch):
            start = int(query_start_loc[i].item())
            end = int(query_start_loc[i + 1].item())
            if end <= start:
                continue
            state = _select_state(i)
            if state is None:
                continue
            seq_tokens = x[start:end]
            if num_accepted_tokens is not None:
                accepted = int(num_accepted_tokens[i].item())
                if accepted <= 0:
                    continue
                seq_tokens = seq_tokens[:accepted]
            out_i = _run_one(seq_tokens, state)
            out[start : start + out_i.shape[0]] = out_i

    return out.to(original_x_dtype)
