# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Local read-only MFlashKV codes with TP-local E8M0 scales on Ascend 950."""

import atexit
import json
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
from safetensors import safe_open

if TYPE_CHECKING:
    from vllm_ascend.ascend_config import EngramSsdConfig


def _connection(path: str, rank: int, size: int) -> dict[str, Any]:
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    if "workers" not in config:
        if size != 1:
            raise ValueError("SSD Engram requires one connection per TP rank")
        return config
    workers = config.pop("workers")
    if config.pop("format", None) != "engram_ssd_connections_v1" or not isinstance(workers, list):
        raise ValueError("Invalid SSD Engram connection manifest")
    if any(
        not isinstance(worker, dict)
        or type(worker.get("tp_rank")) is not int
        or type(worker.get("physical_device")) is not int
        or not isinstance(worker.get("endpoint"), str)
        or not worker["endpoint"].strip()
        for worker in workers
    ):
        raise ValueError("Invalid SSD Engram worker")
    if len(workers) != size or {w["tp_rank"] for w in workers} != set(range(size)):
        raise ValueError("SSD Engram connections must cover each TP rank exactly once")
    for field in ("physical_device", "endpoint"):
        if len({w[field] for w in workers}) != size:
            raise ValueError(f"SSD Engram workers must use distinct {field} values")
    selected = next(worker for worker in workers if worker["tp_rank"] == rank)
    return config | {key: value for key, value in selected.items() if key != "tp_rank"}


def _table_offsets(
    config: "EngramSsdConfig",
    layers: list[int],
    rows: list[int],
    width: int,
    dtypes: dict[int, torch.dtype],
    extent: int,
) -> list[int]:
    manifest = json.loads(Path(config.manifest).read_text(encoding="utf-8"))
    if (
        manifest.get("format") != "engram_raw_v1"
        or manifest.get("state") != "verified"
        or manifest.get("model_revision") != config.model_revision
    ):
        raise ValueError("SSD Engram requires a verified engram_raw_v1 manifest matching model_revision")
    tables = manifest["tables"]
    by_layer = {table["layer_id"]: table for table in tables}
    if len(by_layer) != len(tables) or set(by_layer) != set(layers):
        raise ValueError("SSD manifest must contain exactly one table per Engram layer")
    tags = {torch.int8: "int8", torch.float8_e4m3fn: "fp8_e4m3fn"}
    offsets = []
    spans = []
    for layer, count in zip(layers, rows, strict=True):
        table = by_layer[layer]
        offset = table["offset_bytes"]
        dtype = dtypes[layer]
        if (
            dtype not in tags
            or table["dtype"] != tags[dtype]
            or table["rows"] != count
            or table["row_bytes"] != width
            or table.get("length_bytes", count * width) != count * width
            or not 0 < width <= 8192
            or width % 32
            or type(offset) is not int
            or offset < 0
            or count <= 0
            or offset + count * width > extent
        ):
            raise ValueError(f"Invalid SSD Engram table shape, dtype or extent for layer {layer}")
        offsets.append(offset)
        spans.append((offset, offset + count * width))
    spans.sort()
    if any(left[1] > right[0] for left, right in zip(spans, spans[1:])):
        raise ValueError("Overlapping SSD Engram tables")
    return offsets


class EngramSsdPool:
    """One stream-ordered session per worker. Hash IDs are global within a layer."""

    def __init__(
        self,
        config: "EngramSsdConfig",
        layers: list[int],
        rows: list[int],
        width: int,
        dtypes: dict[int, torch.dtype],
        rank: int,
        size: int,
    ):
        connection = _connection(config.connection, rank, size)
        offsets = _table_offsets(config, layers, rows, width, dtypes, int(connection["data_bytes"]))
        try:
            from memfabric_hybrid.ssd_offload import SsdSession
        except ImportError as exc:
            raise ImportError("SSD Engram requires MemFabric ssd_offload with MFlashKV support") from exc

        self.width = width
        self.rows = rows
        self.dtypes = [dtypes[layer] for layer in layers]
        self.scales: dict[int, torch.Tensor] = {}
        self.captured = False
        self._defer_check = False
        self._pending_check = None
        self.session = SsdSession(connection)
        try:
            # Decode all E8M0 patterns once on CPU, including zero and NaN.
            # Each lookup only needs this 1 KiB device table.
            bits = torch.arange(256, device="cpu").byte()
            self.scale_lut = bits.view(torch.float8_e8m0fnu).float().to(self.session.device)
            self.tables = [
                self.session.table(offset, count, width) for offset, count in zip(offsets, rows, strict=True)
            ]
        except BaseException:
            self.session.close()
            raise
        atexit.register(self.close)

    def load_scales(
        self, slot: int, root: Path, key: str, index: dict[str, str], start: int, end: int, chunk_rows: int
    ) -> None:
        """Check codes by header only. Never copy the full table into DRAM or HBM."""
        if slot in self.scales:
            raise RuntimeError("SSD Engram tables are immutable; restart to reload weights")
        scale_key = key.removesuffix(".weight") + ".scale"
        with safe_open(root / index[key], framework="pt", device="cpu") as file:
            codes = file.get_slice(key)
            expected = ("I8", "INT8") if self.dtypes[slot] == torch.int8 else ("F8_E4M3", "F8_E4M3FN")
            if codes.get_dtype() not in expected or codes.get_shape() != [self.rows[slot], self.width]:
                raise ValueError(f"{key}: SSD Engram checkpoint codes mismatch")
        with safe_open(root / index[scale_key], framework="pt", device="cpu") as file:
            scales = file.get_slice(scale_key)
            groups = self.width // 32
            if scales.get_dtype() != "F8_E8M0" or scales.get_shape() != [self.rows[slot], groups]:
                raise ValueError(f"{scale_key}: SSD Engram requires group-32 E8M0 scales")
            target = torch.empty((end - start, groups), dtype=torch.uint8, device=self.session.device)
            for begin in range(start, end, chunk_rows):
                stop = min(begin + chunk_rows, end)
                target[begin - start : stop - start].copy_(scales[begin:stop].view(torch.uint8))
            self.scales[slot] = target

    def lookup(
        self,
        slot: int,
        indices: torch.Tensor,
        out: torch.Tensor,
        head_start: int,
        local_heads: int,
        vocab_start: int,
        vocab_end: int,
    ) -> None:
        if slot not in self.scales:
            raise RuntimeError("SSD Engram scales have not been loaded")
        if torch.npu.is_current_stream_capturing():
            self.captured = True
        ids = indices[:, head_start : head_start + local_heads].reshape(-1).long()
        output = out.view(-1, self.width)
        for offset in range(0, ids.numel(), self.session.capacity):
            chunk = ids[offset : offset + self.session.capacity]
            valid = (chunk >= vocab_start) & (chunk < vocab_end)
            # DEAD_ID and padding must never reach the native SSD address calculation.
            safe = torch.where(valid, chunk, vocab_start)
            table = self.tables[slot]
            if self._defer_check:
                # SsdTable.gather synchronizes the whole device in eager mode.
                # The native launch records the first error in session storage.
                # Reuse its buffers in stream order, after the previous decode.
                count = safe.numel()
                table.ids[:count].copy_(safe)
                table.count.fill_(count)
                table.launch()
                raw = table.output[:count]
            else:
                raw = table.gather(safe)
            codes = raw.view(self.dtypes[slot])
            exponents = self.scales[slot][safe - vocab_start].int()
            scales = self.scale_lut[exponents]
            rows = codes.float().unflatten(-1, (-1, 32)) * scales.unsqueeze(-1)
            output[offset : offset + chunk.numel()].copy_(rows.flatten(1).masked_fill_(~valid[:, None], 0))

    def prepare_step(self, prepare: Callable[[], object]) -> None:
        """Queue one status readback on the V2 producer after both tables."""
        if self._pending_check is not None or self._defer_check:
            raise RuntimeError("Previous SSD Engram step has not retired")
        if torch.npu.is_current_stream_capturing():
            prepare()
            return
        self._defer_check = True
        try:
            prepare()
        finally:
            self._defer_check = False
        self._pending_check = self.session.check_async()

    def finish_step(self) -> None:
        # FULL replay skips Python, so queue its check after joining streams.
        if self._pending_check is not None:
            check, self._pending_check = self._pending_check, None
            check.check()
        elif self.captured and not torch.npu.is_current_stream_capturing():
            self.session.check_async().check()

    def close(self) -> None:
        if self.session is not None:
            torch.npu.synchronize(self.session.device)
            self.session.close()
            self.session = None
            self.scales.clear()
            self.tables.clear()
            atexit.unregister(self.close)
