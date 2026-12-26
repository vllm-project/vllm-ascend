# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
"""Validate packed Engram table identity, logical ranges and on-disk encodings."""

import json
from dataclasses import dataclass
from pathlib import Path

ROW_BYTES = 288


class SSDManifestError(ValueError):
    """A manifest or packed table does not match the model."""


@dataclass(frozen=True)
class TableSpec:
    layer_id: int
    logical_rows: int
    packed_global_base: int
    file_path: str
    file_row_origin: int
    row_bytes: int = ROW_BYTES
    codes_dtype: str = "I8"
    scale_dtype: str = "F32"

    def row_offset(self, packed_global_id):
        return (packed_global_id - self.file_row_origin) * self.row_bytes

    @property
    def logical_interval(self):
        return self.packed_global_base, self.packed_global_base + self.logical_rows


@dataclass
class SSDManifest:
    specs: list[TableSpec]
    raw: dict
    version: str
    file_bytes: dict[str, int]

    @property
    def row_bytes(self):
        return self.specs[0].row_bytes

    @property
    def total_logical_rows(self):
        return sum(s.logical_rows for s in self.specs)

    @classmethod
    def load(cls, path, model_layout, table_paths):
        try:
            raw = json.loads(Path(path).read_text())
            expected = {int(layer): info for layer, info in model_layout["layers"].items()}
            version = str(model_layout["version"])
            if raw["complete"] is not True or not version or str(raw["version"]) != version:
                raise SSDManifestError("incomplete SSD manifest or artifact identity mismatch")
            sources, bases = raw["sources"], raw["layer_row_bases"]
            if not expected or [int(src["layer"]) for src in sources] != list(expected) or len(bases) != len(sources):
                raise SSDManifestError("manifest layer count does not match model")
            if len(table_paths) != 1 and not (len(table_paths) == len(sources) == 2):
                raise SSDManifestError("table_paths must describe one packed file or two layer files")
            files = {str(p): Path(p).stat().st_size for p in table_paths}
            specs = []
            end = 0
            for i, (src, base) in enumerate(zip(sources, bases)):
                layer, rows = int(src["layer"]), int(src["rows"])
                exp = expected.pop(layer)
                if type(base) is not int or base < end or rows != int(exp["rows"]) or rows <= 0:
                    raise SSDManifestError(f"layer {layer} invalid row count, ordering or overlapping intervals")
                weight, scale = src["weight"], src["scale"]
                dtype, scale_dtype = weight["dtype"], scale["dtype"]
                canon = {"F8_E4M3FN": "F8_E4M3", "F8_E4M3": "F8_E4M3", "I8": "I8"}
                if dtype not in canon or canon[dtype] != canon.get(exp.get("codes_dtype", "I8")):
                    raise SSDManifestError(f"layer {layer} codes dtype mismatch: {dtype}")
                if (
                    weight["shape"] != [rows, 256]
                    or int(exp.get("codes_dim", 256)) != 256
                    or scale["shape"] != [rows, 8]
                ):
                    raise SSDManifestError(f"layer {layer} invalid codes/scale shape")
                if scale_dtype not in ("F8_E8M0", "F32"):
                    raise SSDManifestError(f"layer {layer} invalid scale dtype: {scale_dtype}")
                fp8 = dtype != "I8"
                if fp8 and (raw.get("format") != "engram-fp8-e8m0-aos264-v1" or scale_dtype != "F8_E8M0"):
                    raise SSDManifestError("FP8 SSD format must preserve E8M0 scales")
                width = 264 if fp8 else ROW_BYTES
                file = str(table_paths[i if len(table_paths) == 2 else 0])
                origin = base if i and len(table_paths) == 2 else 0
                end = base + rows
                # O_DIRECT requires a full 4 KiB completion, including the last sector.
                required = ((end - origin) * width + 4095) // 4096 * 4096
                if required > files[file]:
                    raise SSDManifestError(f"table file too small for layer {layer}: {file}")
                specs.append(TableSpec(layer, rows, base, file, origin, width, dtype, "F8_E8M0" if fp8 else "F32"))
            if len({s.row_bytes for s in specs}) != 1:
                raise SSDManifestError("SSD cache requires uniform row layout across layers")
            if len(files) == 1 and raw.get("table_sample_hash") and len(table_paths) == 1:
                from vllm_ascend.model_loader.engram_ssd_artifact import _sample_hash

                if _sample_hash(Path(table_paths[0])) != raw["table_sample_hash"]:
                    raise SSDManifestError("packed table content sample differs from its manifest")
            return cls(specs, raw, version, files)
        except SSDManifestError:
            raise
        except (KeyError, ValueError, TypeError, OSError) as err:
            raise SSDManifestError(f"invalid Engram SSD manifest {path}: {err}") from err

    def intervals(self):
        return [s.logical_interval for s in self.specs]

    def engine_layer_args(self):
        return [s.logical_rows for s in self.specs], [s.packed_global_base for s in self.specs]
