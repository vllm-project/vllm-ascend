# SPDX-License-Identifier: Apache-2.0
"""Source-owned native BF16 Union backend, initialized before graph capture."""

from threading import RLock

from .native import NativeAssets
from .runtime import UnionCore

_LOCK = RLock()
_CORES = {}


def _decode_scope():
    from vllm.forward_context import get_forward_context

    pending = [get_forward_context().attn_metadata]
    found = False
    while pending:
        item = pending.pop()
        if isinstance(item, dict):
            pending.extend(item.values())
        elif isinstance(item, (list, tuple)):
            pending.extend(item)
        elif item is not None and hasattr(item, "num_prefills"):
            if type(item.num_prefills) is not int or item.num_prefills != 0:
                return False
            found = True
    return found


def initialize(device, package_root, *, lookahead2=False, min_rows=768):
    index = device if isinstance(device, int) else device.index
    if index is None:
        raise ValueError("Select an explicit NPU device before Union initialization")
    with _LOCK:
        if index not in _CORES:
            native = NativeAssets(package_root)
            prefill = None
            if lookahead2:
                from .prefill import Prefill

                prefill = Prefill(native, min_rows=min_rows)
            core = UnionCore(native, prefill=prefill, registry={"decode_scope": _decode_scope})
            core.initialize(index)
            if lookahead2:
                native.handle("P_Lookahead2", index)
                native.handle("P_metadata_logical_R5", index)
            _CORES[index] = core
        elif str(_CORES[index].native.root) != str(__import__("pathlib").Path(package_root).resolve()):
            raise RuntimeError("Cannot change a live Union native asset owner")
        current = _CORES[index]
        if (current.prefill is not None) != lookahead2:
            raise RuntimeError("Cannot change the Prefill reader after native initialization")
        if current.prefill is not None and current.prefill.min_rows != min_rows:
            raise RuntimeError("Cannot change the Prefill dispatch threshold in a live worker")
    return _CORES[index]


def attention_from_raw(query, key_cache, value_cache, groups, positions, owners, lengths, table, *, output):
    core = _CORES.get(query.device.index)
    if core is None:
        raise RuntimeError("Initialize the BF16 Union backend before requests/capture")
    return core.attention_from_raw(
        query, key_cache, value_cache, groups, positions, owners, lengths, table, key_cache.shape[0], output=output
    )
