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


def initialize(device, package_root):
    index = device if isinstance(device, int) else device.index
    if index is None:
        raise ValueError("Select an explicit NPU device before Union initialization")
    with _LOCK:
        if index not in _CORES:
            native = NativeAssets(package_root)
            core = UnionCore(native, registry={"decode_scope": _decode_scope})
            core.initialize(index)
            _CORES[index] = core
        elif str(_CORES[index].native.root) != str(__import__("pathlib").Path(package_root).resolve()):
            raise RuntimeError("Cannot change a live Union native asset owner")
    return _CORES[index]


def attention_from_raw(query, key_cache, value_cache, groups, positions, owners, lengths, table, *, output):
    core = _CORES.get(query.device.index)
    if core is None:
        raise RuntimeError("Initialize the BF16 Union backend before requests/capture")
    return core.attention_from_raw(
        query, key_cache, value_cache, groups, positions, owners, lengths, table, key_cache.shape[0], output=output
    )
