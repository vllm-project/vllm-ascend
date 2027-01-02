import torch
from vllm.compilation.decorators import ignore_torch_compile
from vllm.model_executor.models.qwen3_dflash import DFlashQwen3ForCausalLM, DFlashQwen3Model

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

    # Ascend SDPA can specialize the batch dimension during Dynamo tracing,
    # conflicting with the head's strict dynamic input marks. ACL Graph can
    # capture the original head ops directly for each request bucket.
    ignore_torch_compile(lilicorr_module.LiLiCorrHead)


def _normalize_context_states(self, context_states: torch.Tensor) -> torch.Tensor:
    # Upstream calls ops.rms_norm directly; route through self.hidden_norm so
    # Ascend RMSNorm dispatch applies without duplicating _project_context_kv.
    # Sunset: remove once upstream delegates _normalize_context_states to
    # self.hidden_norm (or Ascend routes ops.rms_norm equivalently) and
    # vllm-release-tag catches up.
    return self.hidden_norm(context_states)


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

    # --- Batched per-layer K RMSNorm ---
    # Stack the per-layer k_norm weights once, then apply RMSNorm to all
    # layers in a single pass instead of one launch per layer.
    if not hasattr(self, "_stacked_k_norm_weights"):
        self._stacked_k_norm_weights = torch.stack(
            [self.layers[i].self_attn.k_norm.weight.detach() for i in range(L)]
        )  # [L, hd]
        k_norm0 = self.layers[0].self_attn.k_norm
        self._k_norm_eps = getattr(k_norm0, "variance_epsilon", None)
        if self._k_norm_eps is None:
            self._k_norm_eps = k_norm0.eps

    # RMSNorm: x * rsqrt(mean(x^2) + eps) * weight, with the per-layer
    # weight broadcast over the nkv heads.
    k_flat = all_k.reshape(L, num_ctx * nkv, hd).float()
    variance = k_flat.pow(2).mean(dim=-1, keepdim=True)
    k_normed = (k_flat * torch.rsqrt(variance + self._k_norm_eps)).to(all_k.dtype)
    k_norm_weight = self._stacked_k_norm_weights.unsqueeze(1).unsqueeze(1)
    all_k_normed = k_normed.reshape(L, num_ctx, nkv, hd) * k_norm_weight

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


def context_kv_modules(self) -> list[torch.nn.Module]:
    # The NPU writer applies each layer's K norm to the upstream projection.
    # Sunset: retire alongside precompute_and_store_context_kv once Ascend
    # adopts upstream's fused K-norm/RoPE context writer or upstream exposes
    # a k_norm retention hook on DFlashQwen3Model.context_kv_modules.
    return [*_upstream_context_kv_modules(self), *(layer.self_attn.k_norm for layer in self.layers)]


_upstream_context_kv_modules = DFlashQwen3Model.context_kv_modules
DFlashQwen3Model.context_kv_modules = context_kv_modules
DFlashQwen3Model._normalize_context_states = _normalize_context_states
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
