# SPDX-License-Identifier: Apache-2.0
"""Strict npu-smi parser for complete A3 cards, in logical device order."""

import regex as re


def usage(raw):
    rows = {}
    card = None
    for line in raw.splitlines():
        cols = [v.strip() for v in line.split("|")]
        if len(cols) != 5:
            continue
        if re.fullmatch(r"\d+\s+Ascend\S+", cols[1]):
            if card is not None or cols[2] != "OK":
                raise ValueError(line)
            card = int(cols[1].split()[0])
        elif re.fullmatch(r"[0-9A-Fa-f]{4}:\w\w:\w\w\.\d", cols[2]):
            chip, phy = map(int, cols[1].split())
            match = re.search(r"(\d+)\s*/\s*65536$", cols[3])
            if card is None or not match or chip not in (0, 1) or phy != 2 * card + chip or phy in rows:
                raise ValueError(line)
            rows[phy] = int(match[1])
            card = None
    if card is not None or not rows or any((k ^ 1) not in rows for k in rows):
        raise ValueError("incomplete A3 inventory")
    return dict(sorted(rows.items()))


def delta(baseline, current, device):
    if current.keys() != baseline.keys() or not 0 <= device < len(current):
        raise ValueError("device mapping changed")
    left = sorted(current)[device] & ~1
    return sum(max(0, current[k] - baseline[k]) for k in (left, left + 1))


def confirm_release(baseline, raw):
    current = usage(raw)
    deltas = {phy // 2: delta(baseline, current, i) for i, phy in enumerate(sorted(current)) if i % 2 == 0}
    if max(deltas.values()) > 10:
        raise RuntimeError(("HBM still in use", deltas))
    return deltas
