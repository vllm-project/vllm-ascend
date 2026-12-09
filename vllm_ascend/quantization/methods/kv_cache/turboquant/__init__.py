# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import math

TURBOQUANT_CACHE_DTYPE = "turboquant_4bit_nc"
HEAD_DIM = 512
SLOT_BYTES = HEAD_DIM // 2 + 2
COMPRESS_RATIO = 4

# ---------------------------------------------------------------------------
# DeepSeek-V4.1 (compressed ratios 1/2) lane.
#
# The upstream lane above packs one 258B row per four original tokens
# (``COMPRESS_RATIO == 4``). V4.1 pools two or one original token per row, so
# the page geometry has to be derived from the layer's own ratio instead of the
# module constant. Two invariants survive unchanged:
#   * a row is always ``SLOT_BYTES`` wide (256 code bytes + one FP16 scale);
#   * a physical 4-token slot must keep PA alignment, which for 258B rows means
#     ``lcm(256, 258) == 33024`` bytes.
# ---------------------------------------------------------------------------
V41_MODEL_TYPES = frozenset({"deepseek_v41", "deepseek_v41_text"})
V41_COMPRESS_RATIOS = (1, 2)
PHYSICAL_STRIDE_ALIGNMENT = 256
V41_SLOT_ALIGNMENT = math.lcm(PHYSICAL_STRIDE_ALIGNMENT, SLOT_BYTES)


def is_turboquant(vllm_config) -> bool:
    return getattr(getattr(vllm_config, "cache_config", None), "cache_dtype", None) == TURBOQUANT_CACHE_DTYPE


def is_turboquant_v41(vllm_config) -> bool:
    """True when this engine runs the DeepSeek-V4.1 compressed TQ4 lane.

    Kept separate from :func:`is_turboquant` because the V4 lane (ratio 4) and
    the V4.1 lane (ratio 1/2) share the cache dtype but not the page layout.
    """
    if not is_turboquant(vllm_config):
        return False
    model_config = getattr(vllm_config, "model_config", None)
    hf = getattr(model_config, "hf_text_config", None) or getattr(model_config, "hf_config", None)
    return getattr(hf, "model_type", None) in V41_MODEL_TYPES


def v41_compress_ratios(hf_config) -> tuple[int, ...]:
    """Distinct compression ratios the V4.1 backbone actually materializes.

    ``compress_ratios`` is layer-indexed and uses 0 for the pure-SWA layers.
    Both 1 and 2 are pooled planes and both are stored as 258B rows.
    """
    ratios = getattr(hf_config, "compress_ratios", None) or ()
    return tuple(sorted({int(r) for r in ratios if int(r) >= 1}))


def align_v41_tq_page(page_bytes: int) -> int:
    """Round a V4.1 slot up to a whole number of 258B rows on a PA boundary."""
    return -(-int(page_bytes) // V41_SLOT_ALIGNMENT) * V41_SLOT_ALIGNMENT
