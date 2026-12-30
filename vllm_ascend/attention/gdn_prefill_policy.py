# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Host-metadata-only admission policy; never inspect tensor values."""


def is_exact_prefill(metadata, rows):
    pending, seen, counts = [metadata], set(), []
    while pending:
        value = pending.pop()
        if value is None or id(value) in seen:
            continue
        seen.add(id(value))
        if isinstance(value, dict):
            pending.extend(value.values())
        elif isinstance(value, (tuple, list)):
            pending.extend(value)
        else:
            common = getattr(value, "common_metadata", None)
            if common is not None:
                pending.append(common)
            if hasattr(value, "num_prefills") and hasattr(value, "num_decode_tokens"):
                prefills, decode = value.num_prefills, value.num_decode_tokens
                if type(prefills) is not int or type(decode) is not int or prefills < 1 or decode != 0:
                    return False
                sizes = [getattr(value, name, None) for name in ("num_prefill_tokens", "num_actual_tokens")]
                sizes = [size for size in sizes if type(size) is int]
                if not sizes or any(size != rows for size in sizes):
                    return False
                counts.append(prefills)
    return bool(counts) and len(set(counts)) == 1
