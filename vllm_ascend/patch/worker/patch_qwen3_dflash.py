import torch
from vllm.model_executor.models.qwen3_dflash import DFlashQwen3ForCausalLM, DFlashQwen3Model


_orig_normalize_context_states = DFlashQwen3Model._normalize_context_states


def _normalize_context_states(self, context_states: torch.Tensor) -> torch.Tensor:
    # The upstream helper runs vllm._custom_ops.rms_norm, which Ascend does not
    # implement. When the model owns a real RMSNorm module, dispatch through it
    # so the layer's platform override (AscendRMSNorm.forward_oot) is used.
    # Upstream unit tests build a fake model whose hidden_norm is a plain object
    # holding only a weight; keep the upstream implementation for them instead
    # of calling it.
    hidden_norm = getattr(self, "hidden_norm", None)
    if isinstance(hidden_norm, torch.nn.Module):
        return hidden_norm(context_states)
    return _orig_normalize_context_states(self, context_states)


DFlashQwen3Model._normalize_context_states = _normalize_context_states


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
    per_layer = isinstance(context_slot_mapping, (list, tuple))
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
