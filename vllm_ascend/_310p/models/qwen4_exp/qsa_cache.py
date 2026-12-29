# SPDX-License-Identifier: Apache-2.0
"""Paged cache access for 310P QSA."""

from vllm_ascend.ops.triton.qwen4_exp.qsa_layout import GBSA_PAGE_SIZE


def uses_qsa_pages(backend):
    return (
        getattr(backend, "uses_qsa_page_major_kv_view", False) is True
        or getattr(backend, "uses_qsa_index_cache", False) is True
    )


def _page_major_index_cache(cache):
    """Expose the physical manager page as [blocks, states, 1, dim]."""
    if cache.shape[1] == 1:
        cache = cache.transpose(1, 2)
    if cache.shape[2] != 1:
        raise ValueError(f"Expected a single QSA indexer K head, got {cache.shape}.")
    return cache


def compressed_pages(indexer, token_key):
    pages = _page_major_index_cache(indexer.compressed_key_cache.kv_cache)
    if pages.shape[2:] != token_key.shape[1:] or pages.dtype != token_key.dtype:
        raise ValueError("QSA index keys must match the compressed cache")
    return pages


def _live_slots(slots):
    live = (slots >= 0).nonzero().flatten()
    return live, slots.index_select(0, live)


def _flat_pages(cache):
    width = cache.shape[1]
    if cache.shape[0] == 1 or cache.stride(0) == width * cache.stride(1):
        return cache.view(-1, *cache.shape[2:])
    return None


def read_slots(cache, slots):
    # Flattening a gapped cache would copy every page for just a few history rows.
    flat = _flat_pages(cache)
    if flat is not None:
        return flat.index_select(0, slots)
    return cache[slots // cache.shape[1], slots % cache.shape[1]]


def _write_graph_slots(cache, slots, rows):
    """Write through physical pages, including views with gaps between pages."""
    flat = _flat_pages(cache)
    if flat is not None:
        flat.index_copy_(0, slots, rows)
    else:
        cache[slots // cache.shape[1], slots % cache.shape[1]] = rows


def _write_slots(cache, mapping, rows):
    live, slots = mapping
    _write_graph_slots(cache, slots, rows.index_select(0, live))


def write_main_kv(cache, slots, key, value, *, filter_padding=False):
    if filter_padding:
        live, slots = _live_slots(slots)
        key, value = key.index_select(0, live), value.index_select(0, live)
    _write_graph_slots(cache[0], slots, key)
    _write_graph_slots(cache[1], slots, value)


def main_pages(cache):
    """Use a logical NHD view for addressing slots in either physical layout."""
    if cache[0].shape[1] != GBSA_PAGE_SIZE and cache[0].shape[2] == GBSA_PAGE_SIZE:
        return tuple(t.transpose(1, 2) for t in cache)
    return cache
