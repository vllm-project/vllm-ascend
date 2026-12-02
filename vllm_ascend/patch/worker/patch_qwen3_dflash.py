import torch
import torch.nn.functional as F
from vllm.model_executor.models.qwen3_dflash import DFlashQwen3ForCausalLM, DFlashQwen3Model
from vllm.v1.attention.backends.utils import PAD_SLOT_ID

from vllm_ascend.models.qwen3_dflash2 import DFlash2Qwen3DecoderLayer

try:
    import vllm.model_executor.models.lilicorr as lilicorr_module
except ModuleNotFoundError as exc:
    if exc.name != "vllm.model_executor.models.lilicorr":
        raise
    # LiLiCorr is supplied by an upstream vLLM change. Keep this general
    # DFlash patch importable while the paired vLLM revision lacks the model.
    lilicorr_module = None

if lilicorr_module is not None:
    # LiLiCorr.__init__ assigns this imported symbol to self.decoder_layer_cls
    # when convolution is enabled, overriding any subclass-level factory.
    # Patch the worker-local binding before construction to retain the upstream
    # head/loader without duplicating its constructor. This has no hot-path cost.
    # Remove when upstream exposes a platform-selectable convolution factory.
    lilicorr_module.DFlash2Qwen3DecoderLayer = DFlash2Qwen3DecoderLayer


def _project_context_kv(
    self,
    context_states: torch.Tensor,
    num_ctx: int,
    num_layers: int,
    num_kv_heads: int,
    head_dim: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    normed_context_states = self.hidden_norm(context_states)
    if self._fused_kv_weight is not None:
        all_kv_flat = F.linear(normed_context_states, self._fused_kv_weight, self._fused_kv_bias)
        all_kv = all_kv_flat.view(num_ctx, num_layers, 2, num_kv_heads, head_dim)
    else:
        # Packed quantized weights must run through their linear method.
        layer_kv = []
        for proj, q_size in zip(self._context_qkv_projs, self._context_q_sizes, strict=True):
            qkv, _ = proj(normed_context_states)
            layer_kv.append(qkv[:, q_size:].view(num_ctx, 2, num_kv_heads, head_dim))
        all_kv = torch.stack(layer_kv, dim=1)

    all_kv = all_kv.permute(2, 1, 0, 3, 4).contiguous()
    return all_kv[0], all_kv[1]


def precompute_and_store_context_kv(
    self,
    context_states: torch.Tensor,
    context_positions: torch.Tensor,
    context_slot_mapping: torch.Tensor | list[torch.Tensor | None] | None = None,
) -> None:
    if not hasattr(self, "_num_attn_layers"):
        self._build_fused_kv_buffers()

    num_ctx = context_states.shape[0]
    L = self._num_attn_layers
    kv = self._kv_size
    hd = self._head_dim
    nkv = self._num_kv_heads
    per_layer = isinstance(context_slot_mapping, (list, tuple))
    sliding_windows = [getattr(layer.self_attn, "sliding_window", None) for layer in self.layers]

    # Evicted rows have no cache consumer when every layer uses sliding-window
    # attention. Compact them before the fused projection, but keep static shapes
    # during graph capture and preserve full/mixed-attention and profiling paths.
    if (
        context_slot_mapping is not None
        and sliding_windows
        and all(isinstance(window, int) and window > 0 for window in sliding_windows)
        and num_ctx > max(sliding_windows)
        and not torch.npu.is_current_stream_capturing()
    ):
        slot_mappings = list(context_slot_mapping) if per_layer else [context_slot_mapping]
        if all(slot_mapping is not None for slot_mapping in slot_mappings):
            valid_rows = slot_mappings[0] != PAD_SLOT_ID
            for slot_mapping in slot_mappings[1:]:
                valid_rows |= slot_mapping != PAD_SLOT_ID
            context_states = context_states[valid_rows]
            context_positions = context_positions[valid_rows]
            if per_layer:
                context_slot_mapping = [slot_mapping[valid_rows] for slot_mapping in slot_mappings]
            else:
                context_slot_mapping = slot_mappings[0][valid_rows]
            num_ctx = context_states.shape[0]
            if num_ctx == 0:
                return

    all_k, all_v = self._project_context_kv(context_states, num_ctx, L, nkv, hd)

    # --- Per-layer RMSNorm K (3D: [num_ctx, nkv, hd] per layer) ---
    all_k_normed = torch.empty_like(all_k)
    for i in range(L):
        k_norm_layer = self.layers[i].self_attn.k_norm
        all_k_normed[i] = k_norm_layer(all_k[i])

    # --- Fused RoPE across all layers ---
    # View as [L * num_ctx, kv] so RoPE sees one big batch (no copy).
    # Ascend RoPE can return a new tensor (e.g. the non-Triton path).
    # Consume its result rather than relying on an in-place update.
    all_k_flat = all_k_normed.view(L * num_ctx, kv)
    positions_repeated = context_positions.repeat(L)
    all_k_flat, _ = self.layers[0].self_attn.rotary_emb(positions_repeated, all_k_flat, None)

    if context_slot_mapping is None:
        return

    v_scale = getattr(self.layers[0].self_attn, "v_scale", None)
    if v_scale is not None:
        all_v.mul_(v_scale)

    # --- Per-layer cache insert ---
    all_k_final = all_k_flat.view(L, num_ctx, nkv, hd)
    for i in range(L):
        slot_mapping = context_slot_mapping[i] if per_layer else context_slot_mapping
        if slot_mapping is None:
            continue
        attn = self._attn_layers[i]
        kv_cache = attn.kv_cache
        attn.impl.do_kv_cache_update(
            attn,
            all_k_final[i],
            all_v[i],
            kv_cache,
            slot_mapping,
        )


DFlashQwen3Model._project_context_kv = _project_context_kv
DFlashQwen3Model.precompute_and_store_context_kv = precompute_and_store_context_kv

_orig_read_mask_embedding = DFlashQwen3ForCausalLM._read_mask_embedding


def _read_mask_embedding(self) -> torch.Tensor | None:
    try:
        return _orig_read_mask_embedding(self)
    except Exception as exc:
        # The optional override is absent in many DFlash checkpoints. The
        # ModelScope Hugging Face adapter raises NotExistError for this case,
        # while the upstream helper expects a missing file to return None.
        # Keep malformed files, missing repositories, and other errors visible.
        missing_override = (
            type(exc).__module__ == "modelscope.hub.errors"
            and type(exc).__name__ == "NotExistError"
            and str(exc).startswith("The file path: mask_embedding.pt not exist in:")
        )
        if not missing_override:
            raise
        return None


DFlashQwen3ForCausalLM._read_mask_embedding = _read_mask_embedding
