# SPDX-License-Identifier: Apache-2.0
"""Read ModelSlim NOVA-KV artifacts during startup."""

import hashlib
import json
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import torch
from safetensors import SafetensorError, safe_open

from vllm_ascend.quantization.methods.kv_cache.nova_kv import attention_layer_types
from vllm_ascend.quantization.methods.kv_cache.nova_kv.codebook import tensor_specs
from vllm_ascend.utils import ASCEND_QUANTIZATION_METHOD

_WEIGHT_SAMPLE_BYTES = 64 * 1024
_ARTIFACT_DIR = "optional/nova_kv"
_TENSOR_FILE = "nova_kv.safetensors"
_MANIFEST_FILE = "artifact_manifest.json"
_MANIFEST_FIELDS = frozenset({"layout_id", "model_config_sha256", "weight_identity", "tensor_sha256"})


def _read_json(raw: bytes, source: str) -> dict:
    def unique_object(pairs: list[tuple[str, object]]) -> dict:
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"Duplicate {source} field: {key}")
            result[key] = value
        return result

    data = json.loads(raw, object_pairs_hook=unique_object)
    if not isinstance(data, dict):
        raise ValueError(f"Invalid {source}")
    return data


def _modelslim_identity(description: Path, *, require_registration: bool) -> dict:
    raw = description.read_bytes()
    recipe = _read_json(raw, description.name)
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
    if require_registration:
        # Compare the serialized POSIX paths exactly. Never follow arbitrary paths
        # supplied by a recipe. Other optional scopes (e.g. QuaRot) can coexist.
        optional = recipe.get("optional")
        expected = {"manifest": f"{_ARTIFACT_DIR}/{_MANIFEST_FILE}", "tensors": f"{_ARTIFACT_DIR}/{_TENSOR_FILE}"}
        if not isinstance(optional, dict) or optional.get("nova_kv") != expected:
            raise ValueError(f"{description.name} must register optional.nova_kv as {expected}")
    return {"methods": methods, "recipe_sha256": hashlib.sha256(raw).hexdigest()}


def weight_identity(directory: Path, *, require_registration: bool = False) -> dict:
    """Fingerprint a source or deployed checkpoint. Only deployment requires registered paths."""
    description = directory / "quant_model_description.json"
    identity = {}
    if description.is_file():
        identity = _modelslim_identity(description, require_registration=require_registration)
    shards = sorted(directory.glob("*.safetensors"))
    if not shards:
        raise ValueError("NOVA-KV requires safetensors weight shards in the model directory")
    # Include weight data so two checkpoints with identical configs and shard indexes can be distinguished.
    fingerprint = hashlib.sha256()
    for shard in shards:
        size = shard.stat().st_size
        fingerprint.update(shard.name.encode())
        fingerprint.update(size.to_bytes(8, "little"))
        with shard.open("rb") as stream:
            for offset in sorted({0, size // 2, max(0, size - _WEIGHT_SAMPLE_BYTES)}):
                stream.seek(offset)
                fingerprint.update(stream.read(_WEIGHT_SAMPLE_BYTES))
    identity["sampled_weights_sha256"] = fingerprint.hexdigest()
    return identity


def artifact_directory(model) -> Path:
    model_dir = Path(model.model)
    if not model_dir.is_dir():
        raise ValueError(f"NOVA-KV requires a local model directory with {_ARTIFACT_DIR}/ artifacts")
    return model_dir / _ARTIFACT_DIR


def full_attention_layers(text) -> set[int]:
    """The codebook directory and the registered GQA layers must cover the same layer IDs."""
    types = attention_layer_types(text)
    if len(types) != text.num_hidden_layers:
        raise ValueError("NOVA-KV requires one layer type per hidden layer")
    layers = {i for i, kind in enumerate(types) if kind == "full_attention"}
    if not layers:
        raise ValueError("NOVA-KV requires at least one full-attention layer")
    return layers


def _check_manifest(report: dict) -> None:
    if report.keys() != _MANIFEST_FIELDS:
        raise ValueError(f"NOVA-KV manifest requires exactly these fields: {sorted(_MANIFEST_FIELDS)}")
    if report["layout_id"] != "gqa_dual":
        raise ValueError("NOVA-KV requires layout_id=gqa_dual")


def _file_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_artifact(model) -> tuple[Path, set[int]]:
    directory = artifact_directory(model)
    if any(directory.glob("layer_*.pt")):
        raise ValueError("NOVA-KV cannot load legacy layer_*.pt files. Export to a clean directory.")
    manifest = directory / _MANIFEST_FILE
    if not manifest.is_file():
        raise ValueError(f"NOVA-KV requires {_ARTIFACT_DIR}/{_MANIFEST_FILE}")
    report = _read_json(manifest.read_bytes(), "NOVA-KV manifest")
    _check_manifest(report)
    layers = full_attention_layers(model.hf_text_config)
    model_dir = Path(model.model)
    config_path = model_dir / "config.json"
    if not config_path.is_file() or report["model_config_sha256"] != _file_digest(config_path):
        raise ValueError("NOVA-KV model config.json missing or checksum mismatch")
    weights = weight_identity(model_dir, require_registration=True)
    if getattr(model, "quantization", None) == ASCEND_QUANTIZATION_METHOD and "methods" not in weights:
        raise ValueError("NOVA-KV ModelSlim weights require quant_model_description.json")
    if report["weight_identity"] != weights:
        raise ValueError("NOVA-KV model weight identity mismatch")
    path = directory / _TENSOR_FILE
    if not path.is_file() or any(other != path for other in directory.glob("*.safetensors")):
        raise ValueError(f"NOVA-KV requires exactly one tensor file named {_TENSOR_FILE}")
    if report["tensor_sha256"] != _file_digest(path):
        raise ValueError(f"NOVA-KV checksum mismatch for {_TENSOR_FILE}")
    return path, layers


def validate_model_codebooks(model) -> None:
    """Check layer coverage against the tensor header before any worker materializes tensors."""
    with open_artifact(model):
        pass


def _prefix(index: int) -> str:
    return f"layers.{index}.self_attn.nova_kv."


@dataclass(frozen=True)
class NovaKVReader:
    """View of a single CPU safetensors mapping for the lifetime of open_artifact."""

    file: safe_open
    fields: tuple[str, ...]

    def layer(self, index: int) -> dict[str, torch.Tensor]:
        return {field: self.file.get_tensor(_prefix(index) + field) for field in self.fields}


@contextmanager
def open_artifact(model) -> Iterator[NovaKVReader]:
    """Validate the worker's local files and map all layers in one safetensors context."""
    path, layers = _validate_artifact(model)
    fields = tuple(tensor_specs(model.get_total_num_kv_heads()))
    expected = {_prefix(index) + name for index in layers for name in fields}
    try:
        with safe_open(path, framework="pt", device="cpu") as file:
            found = set(file.keys())
            if found != expected:
                raise ValueError(
                    f"NOVA-KV tensor keys mismatch for full-attention layers: missing {sorted(expected - found)}, "
                    f"unexpected {sorted(found - expected)}"
                )
            yield NovaKVReader(file, fields)
    except SafetensorError as exc:
        raise ValueError(f"Invalid NOVA-KV {_TENSOR_FILE}: {exc}") from exc
