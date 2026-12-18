# SPDX-License-Identifier: Apache-2.0
"""Read-only vector parameters and the ModelSlim dual-VQ artifact adapter."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import torch
from vllm.logger import logger

from vllm_ascend.quantization.methods.kv_cache.nova_kv import CODEBOOK_SIZE, GROUP_SIZE, HEAD_DIM, NUM_GROUPS
from vllm_ascend.utils import ASCEND_QUANTIZATION_METHOD

FORMAT_VERSION = 2


@dataclass(frozen=True)
class NovaCodebook:
    """One vector transform and its FP16 centers in physical head order."""

    transform: torch.Tensor
    centers: torch.Tensor
    mean: torch.Tensor | None = None
    inverse: torch.Tensor | None = None


def _head_slice(total_heads: int, rank: int, tp_size: int, heads: int) -> slice:
    """Match vLLM KV head sharding, including replication when TP exceeds the KV head count."""
    if not 0 <= rank < tp_size or heads < 1 or total_heads < 1:
        raise ValueError("Invalid NOVA-KV tensor parallel geometry")
    if total_heads == tp_size * heads:
        start = rank * heads
    elif heads == 1 and tp_size % total_heads == 0:
        start = rank // (tp_size // total_heads)
    else:
        raise ValueError("NOVA-KV artifact does not match tensor parallel geometry")
    return slice(start, start + heads)


def _gqa_tensors(data: dict, heads: int) -> dict[str, torch.Tensor]:
    transform = (heads, HEAD_DIM, HEAD_DIM)
    centers = (heads, NUM_GROUPS, CODEBOOK_SIZE, GROUP_SIZE)
    shapes = {
        "key_mean": (heads, HEAD_DIM),
        "key_transform": transform,
        "key_inverse": transform,
        "value_transform": transform,
        "codebooks": centers,
        "value_codebooks": centers,
    }
    tensors = {}
    for name, shape in shapes.items():
        tensor = data.get(name)
        if not isinstance(tensor, torch.Tensor) or not tensor.is_floating_point() or tensor.shape != shape:
            raise ValueError(f"Expected NOVA-KV {name} to be a floating tensor with shape {shape}")
        if name in ("codebooks", "value_codebooks") and tensor.dtype != torch.float16:
            raise ValueError("NOVA-KV requires direct FP16 codebooks")
        tensors[name] = tensor
    return tensors


@dataclass(frozen=True)
class GQACodebooks:
    key: NovaCodebook
    value: NovaCodebook
    decode_books: torch.Tensor

    @classmethod
    def from_tensors(cls, key_mean, key_transform, key_inverse, value_transform, codebooks, value_codebooks):
        if key_mean.ndim != 2 or key_mean.shape[0] == 0:
            raise ValueError("Invalid NOVA-KV mean geometry")
        _gqa_tensors(
            dict(
                key_mean=key_mean,
                key_transform=key_transform,
                key_inverse=key_inverse,
                value_transform=value_transform,
                codebooks=codebooks,
                value_codebooks=value_codebooks,
            ),
            key_mean.shape[0],
        )
        # The fused kernel consumes one tensor. The encoder retains only views.
        packed = torch.cat((codebooks, value_codebooks), dim=0).contiguous()
        k, v = packed.chunk(2)
        return cls(NovaCodebook(key_transform, k, key_mean, key_inverse), NovaCodebook(value_transform, v), packed)

    @classmethod
    def load(
        cls, path: str | Path, device: torch.device | str, rank: int, tp_size: int, heads: int, *, total_heads: int
    ) -> "GQACodebooks":
        try:
            data = torch.load(path, map_location="cpu", weights_only=True)
            return cls._from_artifact(data, device, rank, tp_size, heads, total_heads)
        except (ValueError, RuntimeError) as exc:
            raise ValueError(f"Invalid NOVA-KV artifact {path}: {exc}") from exc

    @classmethod
    def _from_artifact(cls, data, device, rank, tp_size, heads, total_heads):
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
        # Check against the model's global geometry before accepting a replicated
        # TP shard. A local shape of one head alone is ambiguous.
        tensors = _gqa_tensors(data, total_heads)
        local = _head_slice(total_heads, rank, tp_size, heads)
        for name, tensor in tensors.items():
            if not torch.isfinite(tensor).all():
                raise ValueError(f"Nonfinite NOVA-KV artifact tensor: {name}")
            shard = tensor[local]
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
    if not isinstance(recipe, dict):
        raise ValueError("Invalid ModelSlim quantization description")
    methods = sorted({v for k, v in recipe.items() if k.endswith(".weight") and isinstance(v, str) and v != "FLOAT"})
    if not methods or not set(methods) <= {"W8A8", "W8A8_DYNAMIC"}:
        raise ValueError(f"Unsupported NOVA-KV weight quantization: {methods}")
    # Also check the original checkpoint when the runtime quantization
    # configuration has not been populated yet.
    if (
        recipe.get("kv_cache_type")
        or recipe.get("fa_quant_type")
        or any(
            key.endswith(".self_attn.quant_type") and value not in (None, "", "FLOAT") for key, value in recipe.items()
        )
    ):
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


def artifact_directory(model) -> Path:
    model_dir = Path(model.model)
    if not model_dir.is_dir():
        raise ValueError("NOVA-KV requires a local model directory with nova_kv/ artifacts")
    return model_dir / "nova_kv"


def layer_filename(layer_id: int) -> str:
    return f"layer_{layer_id:02d}.pt"


def full_attention_layers(text) -> set[int]:
    """The codebook directory and the registered GQA layers must cover the same layer IDs."""
    types = getattr(text, "layer_types", None)
    if types is None:
        interval = getattr(text, "full_attention_interval", 4)
        if interval < 1:
            raise ValueError("Invalid NOVA-KV full_attention_interval")
        layers = set(range(interval - 1, text.num_hidden_layers, interval))
    else:
        if len(types) != text.num_hidden_layers:
            raise ValueError("NOVA-KV requires one layer type per hidden layer")
        layers = {i for i, kind in enumerate(types) if kind == "full_attention"}
    if not layers:
        raise ValueError("NOVA-KV requires at least one full-attention layer")
    return layers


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
    if getattr(model, "quantization", None) == ASCEND_QUANTIZATION_METHOD and not weights:
        raise ValueError("NOVA-KV ModelSlim weights require quant_model_description.json")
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


def validate_model_codebooks(model) -> None:
    expected = {layer_filename(i) for i in full_attention_layers(model.hf_text_config)}
    validate_artifacts(model, artifact_directory(model), expected)
