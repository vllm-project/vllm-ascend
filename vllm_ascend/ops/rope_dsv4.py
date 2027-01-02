import math
from collections.abc import Iterable
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch_npu
from vllm.config import VllmConfig
from vllm.platforms import current_platform

from vllm_ascend.utils import speculator_uses_target_hidden_states

_ROPE_RUNTIME_VIEW_CACHE_SIZE = 32
# Keep table-construction scratch bounded independently of table length.  A
# block holds one FP32 angle matrix and one FP32 cos/sin matrix at a time; at
# rotary_dim=64 this allows 64527 rows, so <=32K-token tables stay a single
# pass while a 1M-position table caps its transient tensors at 16 MiB.
_ROPE_TABLE_BUILD_SCRATCH_BUDGET_BYTES = 16 * 1024 * 1024


class RopeGlobalState:
    def __init__(self):
        self.full_rope_cache: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        self.flashmla_rope_cache: dict[str, torch.Tensor] = {}
        self.runtime_buffer: dict[str, dict[str, tuple[torch.Tensor, torch.Tensor]]] = {}
        self.spec_runtime_buffer: dict[str, dict[str, tuple[list[torch.Tensor], list[torch.Tensor]]]] = {}
        self.runtime_views: dict[
            tuple[str, str, int | None],
            tuple[torch.Tensor, torch.Tensor, dict[int, tuple[torch.Tensor, torch.Tensor]]],
        ] = {}
        self.layer_info: dict[str, tuple[str, list[str]]] = {}
        self.registry_summary: dict[str, set] = {}


_ROPE_STATE = RopeGlobalState()


class RopeDataProxy:
    def __init__(self, data_map, is_cos=True):
        self._data = data_map
        self.idx = 0 if is_cos else 1

    def pad_to(self, target_len: int, dim: int = 0) -> "RopeDataProxy":
        """
        Return a new proxy whose underlying tensors are padded to ``target_len`` along ``dim``.
        """
        new_data: dict = {}
        for config_key, groups in self._data.items():
            new_data[config_key] = {}
            for group_name, (cos_t, sin_t) in groups.items():
                pad_size = target_len - cos_t.shape[dim]
                if pad_size > 0:
                    ndim = cos_t.ndim
                    pad = [0] * (2 * ndim)
                    # F.pad pads from the last dimension backward:
                    #   (dim_{N-1}_left, dim_{N-1}_right, ..., dim_0_left, dim_0_right)
                    pad[-(1 + 2 * dim)] = pad_size  # right side of the target dim
                    cos_t = F.pad(cos_t, pad)
                    sin_t = F.pad(sin_t, pad)
                new_data[config_key][group_name] = (cos_t, sin_t)
        return RopeDataProxy(new_data, is_cos=(self.idx == 0))

    def copy_to_buffers(
        self,
        buffers: dict[tuple[str, str], tuple[torch.Tensor, torch.Tensor]],
        capacity: int,
    ) -> tuple["RopeDataProxy", "RopeDataProxy"]:
        """Copy cos/sin into caller-owned buffers and return proxies viewing them.

        FULL graphs replay captured addresses, so RoPE data built into fresh
        tensors must be staged in storage that outlives the step. Missing
        buffers are allocated with room for ``capacity`` tokens.
        """
        new_data: dict = {}
        for config_key, groups in self._data.items():
            new_data[config_key] = {}
            for group_name, rope in groups.items():
                key = (config_key, group_name)
                if key not in buffers:
                    buffers[key] = tuple(t.new_empty((capacity, *t.shape[1:])) for t in rope)
                new_data[config_key][group_name] = tuple(
                    buffer[: t.shape[0]].copy_(t) for buffer, t in zip(buffers[key], rope, strict=True)
                )
        return RopeDataProxy(new_data, is_cos=True), RopeDataProxy(new_data, is_cos=False)

    def __getitem__(self, index):
        if not isinstance(index, str):
            new_map: dict = {}
            for config_k, groups_map in self._data.items():
                new_map[config_k] = {}
                for group_name, item in groups_map.items():
                    c_val = item[0][index]
                    s_val = item[1][index]
                    new_map[config_k][group_name] = (c_val, s_val)

            return RopeDataProxy(new_map, is_cos=(self.idx == 0))

        else:
            layername = index
            info = _ROPE_STATE.layer_info.get(layername)
            if info is None:
                raise KeyError(f"Layer {layername} not registered.")

            config_key, required_groups = info

            config_data = self._data.get(config_key, {})

            layer_result = {}
            for grp in required_groups:
                if grp in config_data:
                    layer_result[grp] = config_data[grp][self.idx]
                else:
                    pass
            if len(layer_result) == 1:
                return list(layer_result.values())[0]

            return layer_result


# DSpark produces all query tokens in one pass, using the first (one-based) draft slot.
DSPARK_ROPE_DRAFT_INDEX = 1


def get_dspark_rope_views(layer_names: Iterable[str], num_tokens: int) -> tuple[RopeDataProxy, RopeDataProxy]:
    """Bind SWA metadata to the draft rows that the first query layer fills."""
    data = {}
    slot = DSPARK_ROPE_DRAFT_INDEX - 1
    for name in layer_names:
        if name.endswith(".swa_cache") and name not in _ROPE_STATE.layer_info:
            name = f"{name.removesuffix('.swa_cache')}.attn"
        key, _ = _ROPE_STATE.layer_info[name]
        if key not in data:
            cos, sin = _ROPE_STATE.spec_runtime_buffer[key]["default"]
            data[key] = {"default": (cos[slot][:num_tokens], sin[slot][:num_tokens])}
    return RopeDataProxy(data, is_cos=True), RopeDataProxy(data, is_cos=False)


def get_cos_and_sin_dsa(
    positions: torch.Tensor | dict[str, torch.Tensor],
    use_cache: bool = False,
    draft_index: int | None = None,
    layer_names: str | Iterable[str] | None = None,
):
    if isinstance(positions, torch.Tensor):
        pos_map = {"default": positions}
    else:
        pos_map = positions

    requested_configs: set[str] | None = None
    if layer_names is not None:
        names = [layer_names] if isinstance(layer_names, str) else list(layer_names)
        requested_configs = set()
        for layer_name in names:
            info = _ROPE_STATE.layer_info.get(layer_name)
            if info is None and layer_name.endswith(".swa_cache"):
                info = _ROPE_STATE.layer_info.get(f"{layer_name.removesuffix('.swa_cache')}.attn")
            if info is None:
                raise KeyError(f"Layer {layer_name} not registered.")
            requested_configs.add(info[0])

    batch_result: dict[Any, Any] = {}

    for config_key, registered_groups in _ROPE_STATE.registry_summary.items():
        if requested_configs is not None and config_key not in requested_configs:
            continue
        if config_key not in _ROPE_STATE.full_rope_cache:
            continue
        full_rope_cos, full_rope_sin = _ROPE_STATE.full_rope_cache[config_key]

        batch_result[config_key] = {}

        for group_name, pos_tensor in pos_map.items():
            if group_name not in registered_groups:
                continue

            if use_cache:
                if draft_index is None:
                    target_buffers = _ROPE_STATE.runtime_buffer.get(config_key, {}).get(group_name)
                    if target_buffers is None:
                        continue
                    buf_cos, buf_sin = target_buffers
                else:
                    spec_buffers = _ROPE_STATE.spec_runtime_buffer.get(config_key, {}).get(group_name)
                    if spec_buffers is None:
                        continue
                    buf_cos = spec_buffers[0][draft_index - 1]
                    buf_sin = spec_buffers[1][draft_index - 1]
                num_tokens = pos_tensor.size(0)
                view_key = (config_key, group_name, draft_index)
                cached = _ROPE_STATE.runtime_views.get(view_key)
                if cached is None or cached[0] is not buf_cos or cached[1] is not buf_sin:
                    cached = (buf_cos, buf_sin, {})
                    _ROPE_STATE.runtime_views[view_key] = cached
                views_by_size = cached[2]
                views = views_by_size.get(num_tokens)
                if views is None:
                    # Target, draft, and multiple graph buckets can alternate row counts.
                    if len(views_by_size) == _ROPE_RUNTIME_VIEW_CACHE_SIZE:
                        del views_by_size[next(iter(views_by_size))]
                    views = (buf_cos[:num_tokens], buf_sin[:num_tokens])
                    views_by_size[num_tokens] = views

                # This is semantically equivalent to the previous
                # `full_rope_cos[pos_tensor] / full_rope_sin[pos_tensor]`
                # indexing followed by `copy_`; the change only combines the
                # indexing and the write into the preallocated output buffers.
                #
                # gather_idx is built so torch.gather picks the same rows: each
                # row contains the token index repeated along the rotary dim.
                # pos_tensor -> reshape(-1, 1, 1, 1) gives each token its own
                # row; expand() broadcasts that row across the rotary dim to
                # match full_rope_* (which is [max_pos, 1, 1, rotary_dim]),
                # so torch.gather(..., dim=0) selects row pos_tensor[i].
                gather_idx = (
                    pos_tensor.to(torch.long).reshape(-1, 1, 1, 1).expand(num_tokens, 1, 1, full_rope_cos.size(-1))
                )
                torch.gather(full_rope_cos, 0, gather_idx, out=views[0])
                torch.gather(full_rope_sin, 0, gather_idx, out=views[1])
                batch_result[config_key][group_name] = views
            else:
                curr_cos = full_rope_cos[pos_tensor]
                curr_sin = full_rope_sin[pos_tensor]
                batch_result[config_key][group_name] = (curr_cos, curr_sin)

    return RopeDataProxy(batch_result, is_cos=True), RopeDataProxy(batch_result, is_cos=False)


def get_full_cos_and_sin_dsa(group_name: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the full precomputed RoPE cache for a registered DSA RoPE group.

    Unlike get_cos_and_sin_dsa(), this does not index by token positions on
    Python side. The compressor metadata op consumes the full cache and selects
    compressed-row RoPE positions on device.
    """
    config_keys = [
        config_key
        for config_key, registered_groups in _ROPE_STATE.registry_summary.items()
        if group_name in registered_groups
    ]
    if not config_keys:
        raise KeyError(f"RoPE group {group_name} is not registered.")
    if len(config_keys) > 1:
        raise KeyError(f"RoPE group {group_name} is registered with multiple configs: {config_keys}.")

    config_key = config_keys[0]
    if config_key not in _ROPE_STATE.full_rope_cache:
        raise KeyError(f"Rope cache for group {group_name} is not initialized.")

    return _ROPE_STATE.full_rope_cache[config_key]


def get_full_cos_and_sin_dsa_for_layer(
    layer_name: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the full RoPE cache selected by one registered layer.

    A group name is not sufficient for V4.1 because pure-SWA and long-context
    layers both use the ``default`` group while registering different RoPE
    configurations.  Resolving through ``layer_info`` keeps the compressor
    metadata path tied to the exact table used by its source attention layer.
    """
    info = _ROPE_STATE.layer_info.get(layer_name)
    if info is None:
        raise KeyError(f"RoPE layer {layer_name!r} is not registered")
    config_key, _ = info
    return _ROPE_STATE.full_rope_cache[config_key]


def _rope_table_block_rows(rotary_dim: int) -> int:
    """Return rows that keep angle plus one cos/sin temporary within budget."""
    half_dim = rotary_dim // 2
    # positions, freqs, and one of cos/sin are live together.  cos and sin are
    # copied and released one at a time, so only one trig temporary is counted.
    bytes_per_row = (2 * half_dim + 1) * torch.float32.itemsize
    return max(1, _ROPE_TABLE_BUILD_SCRATCH_BUDGET_BYTES // bytes_per_row)


class ComplexExpRotaryEmbedding(nn.Module):
    def __init__(
        self,
        vllm_config: VllmConfig,
        layername: str,
        head_size: int,
        rotary_dim: int,
        max_position_embeddings: int,
        base: int,
        scaling_factor: float,
        rope_groups: list[str] | None = None,
        *,
        use_flashmla: bool = False,
        **extra_kwargs,
    ) -> None:
        super().__init__()
        if rope_groups is None:
            rope_groups = ["default"]
        self.layername = layername
        self.rotary_dim = rotary_dim
        beta_fast = extra_kwargs.get("beta_fast", 32)
        beta_slow = extra_kwargs.get("beta_slow", 1)
        original_seq_len = extra_kwargs.get("original_max_position_embeddings", max_position_embeddings)
        apply_yarn_scaling = extra_kwargs.get("apply_yarn_scaling", True)
        config_key = (
            f"rotary_dim{rotary_dim}_max_position_embeddings{max_position_embeddings}_"
            f"original_seq_len{original_seq_len}_apply_yarn{apply_yarn_scaling}_base{base}_scaling_factor{scaling_factor}_"
            f"beta_fast{beta_fast}_beta_slow{beta_slow}"
        )
        _ROPE_STATE.layer_info[layername] = (config_key, rope_groups)

        if config_key not in _ROPE_STATE.registry_summary:
            _ROPE_STATE.registry_summary[config_key] = set()
        for grp in rope_groups:
            _ROPE_STATE.registry_summary[config_key].add(grp)

        if config_key not in _ROPE_STATE.full_rope_cache:
            inv_freq = self.precompute_freqs_cis(
                rotary_dim,
                max_position_embeddings,
                original_seq_len,
                base,
                scaling_factor,
                beta_fast,
                beta_slow,
                apply_yarn_scaling=apply_yarn_scaling,
            )
            num_positions = math.ceil(max_position_embeddings * scaling_factor)
            full_rope_cos, full_rope_sin = self._build_full_rope_tables(
                num_positions,
                rotary_dim,
                inv_freq,
                current_platform.device_type,
            )

            _ROPE_STATE.full_rope_cache[config_key] = (full_rope_cos, full_rope_sin)

        # The DSA RoPE tables are built while the sleep-mode weights mem-pool is
        # active and every DSA layer reads them through the process-global
        # ``_ROPE_STATE`` cache. Own them as non-persistent buffers as well, so a
        # level-2 sleep backs up and restores their contents in place; the cache
        # keeps the same tensor objects, so the lookup path and the addresses
        # baked into captured ACL graphs are unchanged. ``named_buffers()``
        # de-duplicates shared tensors, so the layers that share a config key
        # cost a single backup entry.
        full_rope_cos, full_rope_sin = _ROPE_STATE.full_rope_cache[config_key]
        self.register_buffer("full_rope_cos", full_rope_cos, persistent=False)
        self.register_buffer("full_rope_sin", full_rope_sin, persistent=False)
        if use_flashmla:
            tables = _ROPE_STATE.flashmla_rope_cache
            if config_key not in tables:
                tables[config_key] = torch.cat(
                    (full_rope_cos[:, 0, 0, ::2], full_rope_sin[:, 0, 0, ::2]), dim=-1
                ).float()
            self.register_buffer("flashmla_rope_table", tables[config_key], persistent=False)

        spec = vllm_config.speculative_config
        num_draft_steps = (
            spec.speculator_config.num_scheduled_spec_tokens
            if spec is not None and speculator_uses_target_hidden_states(spec)
            else 0
        )
        target_buffers = _ROPE_STATE.runtime_buffer.setdefault(config_key, {})
        draft_buffers = _ROPE_STATE.spec_runtime_buffer.setdefault(config_key, {}) if num_draft_steps else {}

        target_device = current_platform.device_type
        max_batch_size = vllm_config.scheduler_config.max_num_batched_tokens
        for grp in rope_groups:
            if grp not in target_buffers:
                target_buffers[grp] = (
                    torch.ones(max_batch_size, 1, 1, rotary_dim, dtype=torch.float32, device=target_device),
                    torch.zeros(max_batch_size, 1, 1, rotary_dim, dtype=torch.float32, device=target_device),
                )
            if num_draft_steps and grp not in draft_buffers:
                cos, sin = target_buffers[grp]
                draft_buffers[grp] = (
                    [torch.ones_like(cos) for _ in range(num_draft_steps)],
                    [torch.zeros_like(sin) for _ in range(num_draft_steps)],
                )

    @staticmethod
    def _build_full_rope_tables(
        num_positions: int,
        rotary_dim: int,
        inv_freq: torch.Tensor,
        device: torch.device | str,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Build the full FP32 tables in bounded row blocks, directly in place."""
        inv_freq = inv_freq.to(device)
        half_dim = rotary_dim // 2
        table_shape = (num_positions, 1, 1, rotary_dim)
        cos = torch.empty(table_shape, dtype=torch.float32, device=device)
        sin = torch.empty(table_shape, dtype=torch.float32, device=device)
        block_rows = _rope_table_block_rows(rotary_dim)
        for start in range(0, num_positions, block_rows):
            end = min(start + block_rows, num_positions)
            rows = end - start
            positions = torch.arange(start, end, dtype=torch.float32, device=device)
            freqs = torch.einsum("i,j -> ij", positions, inv_freq)
            # Broadcast each FP32 value straight into its adjacent pair in the
            # final contiguous table.  Only this block's freqs and one trig
            # result are transient; no full-size table or repeat temp exists.
            cos[start:end].view(rows, half_dim, 2).copy_(freqs.cos().unsqueeze(-1))
            sin[start:end].view(rows, half_dim, 2).copy_(freqs.sin().unsqueeze(-1))
        return cos, sin

    @staticmethod
    def precompute_freqs_cis(
        dim, seqlen, original_seq_len, base, factor, beta_fast, beta_slow, *, apply_yarn_scaling=True
    ):
        def yarn_find_correction_dim(
            num_rotations: int,
            dim: int,
            base: float = 10000,
            max_position_embeddings: int = 2048,
        ) -> float:
            return (dim * math.log(max_position_embeddings / (num_rotations * 2 * math.pi))) / (2 * math.log(base))

        # Find dim range bounds based on rotations
        def yarn_find_correction_range(
            low_rot: int,
            high_rot: int,
            dim: int,
            base: float = 10000,
            max_position_embeddings: int = 2048,
            truncate: bool = True,
        ) -> tuple[float | int, float | int]:
            low = yarn_find_correction_dim(low_rot, dim, base, max_position_embeddings)
            high = yarn_find_correction_dim(high_rot, dim, base, max_position_embeddings)
            if truncate:
                low = math.floor(low)
                high = math.ceil(high)
            return max(low, 0), min(high, dim - 1)  # Clamp values just in case

        def yarn_linear_ramp_mask(low: float, high: float, dim: int, dtype: torch.dtype) -> torch.Tensor:
            if low == high:
                high += 0.001  # Prevent singularity

            linear_func = (torch.arange(dim, dtype=dtype) - low) / (high - low)
            ramp_func = torch.clamp(linear_func, 0, 1)
            return ramp_func

        pos_freqs = base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim)
        inv_freq_extrapolation = 1.0 / pos_freqs
        if not apply_yarn_scaling:
            return inv_freq_extrapolation
        inv_freq_interpolation = 1.0 / (factor * pos_freqs)

        low, high = yarn_find_correction_range(
            beta_fast,
            beta_slow,
            dim,
            base,
            original_seq_len,
        )
        inv_freq_mask = (1 - yarn_linear_ramp_mask(low, high, dim // 2, dtype=torch.float32)) * 1
        inv_freq = inv_freq_interpolation * (1 - inv_freq_mask) + inv_freq_extrapolation * inv_freq_mask
        return inv_freq

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        ori_shape = x.shape
        y = x

        if x.dim() == 2:
            x = x.unsqueeze(-2)
        if x.dim() == 3:
            x = x.unsqueeze(1)

        x = torch_npu.npu_rotary_mul(x, cos, sin, rotary_mode="interleave")

        y.copy_(x.view(ori_shape))
        return y

    def extra_repr(self) -> str:
        return f"layername={self.layername}, rotary_dim={self.rotary_dim}"
