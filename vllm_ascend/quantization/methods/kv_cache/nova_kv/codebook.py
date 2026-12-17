# SPDX-License-Identifier: Apache-2.0
"""Read-only vector parameters and the ModelSlim dual-VQ artifact adapter."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import torch
from vllm.logger import logger

from vllm_ascend.quantization.methods.kv_cache.nova_kv import CODEBOOK_SIZE, GROUP_SIZE

FORMAT_VERSION = 2
_GQA_FIELDS = ("key_mean", "key_transform", "key_inverse", "value_transform", "codebooks", "value_codebooks")


@dataclass(frozen=True)
class NovaCodebook:
    """One vector transform and its FP16 centers in physical head order."""

    transform: torch.Tensor
    centers: torch.Tensor
    mean: torch.Tensor | None = None
    inverse: torch.Tensor | None = None

    def __post_init__(self):
        if self.transform.ndim != 3:
            raise ValueError("Invalid NOVA-KV transform geometry")
        heads, dim, width = self.transform.shape
        if heads < 1 or dim < GROUP_SIZE or dim % GROUP_SIZE or width != dim:
            raise ValueError("Invalid NOVA-KV vector geometry")
        if self.centers.shape != (heads, dim // GROUP_SIZE, CODEBOOK_SIZE, GROUP_SIZE):
            raise ValueError("Invalid NOVA-KV codebook geometry")
        if self.centers.dtype != torch.float16:
            raise ValueError("NOVA-KV requires direct FP16 codebooks")
        if self.mean is not None and self.mean.shape != (heads, dim):
            raise ValueError("Invalid NOVA-KV mean geometry")
        if self.inverse is not None and self.inverse.shape != self.transform.shape:
            raise ValueError("Invalid NOVA-KV inverse transform geometry")


@dataclass(frozen=True)
class GQACodebooks:
    key: NovaCodebook
    value: NovaCodebook
    decode_books: torch.Tensor

    def pack_decode_planes(self) -> torch.Tensor:
        """Split each FP16 component into two byte planes without changing any bits."""
        heads = self.key.centers.shape[0]
        # Two K/V tables per layer. Each 256-byte plane fits one lookup register.
        components = self.decode_books.view(2, heads, 64, 256, 4).transpose(3, 4).contiguous()
        planes = components.view(torch.uint8).reshape(2, heads, 64, 4, 256, 2).transpose(-1, -2).contiguous()
        return planes.view(torch.float16)

    @classmethod
    def from_tensors(cls, key_mean, key_transform, key_inverse, value_transform, codebooks, value_codebooks):
        if codebooks.dtype != torch.float16 or value_codebooks.dtype != torch.float16:
            raise ValueError("NOVA-KV requires FP16 centers")
        if codebooks.shape != value_codebooks.shape or key_transform.shape != value_transform.shape:
            raise ValueError("Incompatible NOVA-KV GQA geometry")
        # The fused kernel consumes one tensor. The encoder retains only views.
        packed = torch.cat((codebooks, value_codebooks), dim=0).contiguous()
        k, v = packed.chunk(2)
        return cls(NovaCodebook(key_transform, k, key_mean, key_inverse), NovaCodebook(value_transform, v), packed)

    @classmethod
    def load(cls, path: str, device: torch.device, rank: int, tp_size: int, heads: int):
        try:
            data = torch.load(path, map_location="cpu", weights_only=True)
            return cls._from_artifact(data, device, rank, tp_size, heads)
        except (ValueError, RuntimeError) as exc:
            raise ValueError(f"Invalid NOVA-KV artifact {path}: {exc}") from exc

    @classmethod
    def _from_artifact(cls, data, device, rank, tp_size, heads):
        if not isinstance(data, dict) or data.get("format_version") != FORMAT_VERSION:
            raise ValueError("Expected a NOVA-KV v2 artifact. Recalibrate legacy scalar-value artifacts.")
        if (
            data.get("vvq_variant") != "paper_vq_us"
            or data.get("codebook_format") != "float16"
            or data.get("center_precision") != "direct_fp16"
            or "encoder_value_codebooks" in data
            or "vvq_gain" in data
        ):
            raise ValueError("Expected symmetric K/V vector quantization with direct FP16 centers")
        for name in _GQA_FIELDS:
            tensor = data.get(name)
            if not isinstance(tensor, torch.Tensor) or not tensor.is_floating_point() or tensor.ndim == 0:
                raise ValueError(f"Invalid NOVA-KV artifact tensor: {name}")
        if data["key_mean"].ndim != 2:
            raise ValueError("Invalid NOVA-KV mean geometry")
        total_heads = data["key_mean"].shape[0]
        if tp_size < 1 or not 0 <= rank < tp_size or heads < 1:
            raise ValueError("Invalid NOVA-KV tensor parallel geometry")
        if total_heads >= tp_size and total_heads == tp_size * heads:
            start = rank * heads
        elif total_heads > 0 and tp_size % total_heads == 0 and heads == 1:
            start = rank // (tp_size // total_heads)
        else:
            raise ValueError("NOVA-KV artifact does not match tensor parallel geometry")
        tensors = {}
        for name in _GQA_FIELDS:
            tensor = data[name]
            if tensor.shape[0] != total_heads or not torch.isfinite(tensor).all():
                raise ValueError(f"Invalid NOVA-KV artifact tensor: {name}")
            shard = tensor[start : start + heads]
            if name not in ("codebooks", "value_codebooks"):
                # Match the calibrated inference boundary. Keep the centers in FP16.
                shard = shard.bfloat16().float()
                if not torch.isfinite(shard).all():
                    raise ValueError(f"NOVA-KV transform exceeds BF16 range: {name}")
            tensors[name] = shard.to(device=device).contiguous()
        return cls.from_tensors(**tensors)


def weight_identity(directory: Path) -> dict:
    """Identify a ModelSlim checkpoint without reading all shards on every TP worker."""
    description = directory / "quant_model_description.json"
    if not description.is_file():
        return {}
    raw = description.read_bytes()
    recipe = json.loads(raw)
    methods = sorted({v for k, v in recipe.items() if k.endswith(".weight") and isinstance(v, str) and v != "FLOAT"})
    if not methods or not set(methods) <= {"W8A8", "W8A8_DYNAMIC"}:
        raise ValueError(f"Unsupported NOVA-KV weight quantization: {methods}")
    if recipe.get("kv_cache_type") or recipe.get("fa_quant_type"):
        raise ValueError("NOVA-KV conflicts with a main KV/FA quantization recipe")
    shards = sorted(directory.glob("*.safetensors"))
    if not shards:
        raise ValueError("Expected ModelSlim safetensors weight shards")
    # A sampled identity binds the recipe to this checkpoint, not an integrity check.
    fingerprint = hashlib.sha256()
    for shard in shards:
        size = shard.stat().st_size
        fingerprint.update(shard.name.encode())
        fingerprint.update(size.to_bytes(8, "little"))
        with shard.open("rb") as stream:
            for offset in sorted({0, size // 2, max(0, size - 65536)}):
                stream.seek(offset)
                fingerprint.update(stream.read(65536))
    return {
        "methods": methods,
        "recipe_sha256": hashlib.sha256(raw).hexdigest(),
        "sampled_weights_sha256": fingerprint.hexdigest(),
    }


def validate_artifacts(model, directory: Path, expected: set[str]) -> None:
    if not directory.is_dir():
        raise ValueError(f"NOVA-KV artifact directory does not exist: {directory}")
    found = {path.name for path in directory.glob("layer_*.pt") if path.is_file()}
    if found != expected:
        raise ValueError(
            f"NOVA-KV layer mismatch in {directory}: missing {sorted(expected - found)}, "
            f"unexpected {sorted(found - expected)}"
        )
    manifest = directory / "artifact_manifest.json"
    weights = weight_identity(Path(model.model))
    if not manifest.exists():
        if weights:
            raise ValueError("NOVA-KV W8A8 requires a matching artifact manifest")
        logger.warning_once(
            "NOVA-KV: no artifact_manifest.json in %s. Loading legacy v2 files without digests.", directory
        )
        return
    report = json.loads(manifest.read_text(encoding="utf-8"))
    if not isinstance(report, dict) or not isinstance(report.get("layers"), dict) or set(report["layers"]) != expected:
        raise ValueError(f"NOVA-KV layer mismatch in {manifest}")
    if report.get("weight_identity", {}) != weights or report.get("layout_id", "gqa_dual_v2") != "gqa_dual_v2":
        raise ValueError(f"NOVA-KV weight identity or layout mismatch for {manifest}")
    config_path = Path(model.model) / "config.json"
    if (
        not config_path.is_file()
        or report.get("model_config_sha256") != hashlib.sha256(config_path.read_bytes()).hexdigest()
    ):
        raise ValueError(f"NOVA-KV model config.json missing or checksum mismatch for {manifest}")
    for name in sorted(expected):
        info = report["layers"][name]
        if (
            not isinstance(info, dict)
            or info.get("sha256") != hashlib.sha256((directory / name).read_bytes()).hexdigest()
        ):
            raise ValueError(f"NOVA-KV checksum mismatch for {directory / name}")
