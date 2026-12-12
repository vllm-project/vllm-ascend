# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Deterministic checkpoint payloads for weight-transfer tests.

Synthetic model sources share the seeding scheme and tensor sampler:

``FixedRandomWeightSource``
    Enumerates a Transformers meta model.  That works for every architecture
    Transformers knows, which is what makes the matrix download-free.

``DeepseekV41WeightSource``
    Derives the geometry from the published checkpoint's safetensors headers,
    because Transformers has no ``deepseek_v41`` to enumerate; see the class
    docstring and ``_dsv41_fetch_header``.

``MXFPWeightSource``
    Wraps either source above and re-exports its projections as a low-precision
    ModelSlim checkpoint.  ``MXQuantScheme`` selects the wire format, so one
    class serves the W8A8-MXFP8 (FP8) and W4A8-MXFP4 (FP4) lanes.

``Step5WeightSource``
    Generates the Step5 VL tensors from the reduced model configuration.
"""

import contextlib
import hashlib
import json
import math
import multiprocessing
import os
import shutil
import struct
import sys
import tempfile
from collections.abc import Callable, Iterator
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import cache, cached_property
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import regex as re
import torch
from transformers import AutoModelForCausalLM
from vllm import envs
from vllm.distributed.weight_transfer.base import ParamMeta, WeightSource
from vllm.transformers_utils.config import AutoConfig

from tests.e2e.common.rlhf.weight_transfer.case import WeightUpdateModelCase

# Non-weight repository assets copied alongside generated safetensors so the
# reference startup server loads the same config, tokenizer and processor files.
CHECKPOINT_ASSET_PATTERNS: tuple[str, ...] = (
    "config.json",
    "*token*.json",
    "*preprocessor*.json",
    "vocab.json",
    "merges.txt",
    "*.jinja",
    "generation_config.json",
)


def _resolve_checkpoint_asset_dir(model: str) -> Path:
    """Return a local directory holding config.json and available model assets."""
    model_dir = Path(model)
    if (model_dir / "config.json").is_file():
        return model_dir
    patterns = list(CHECKPOINT_ASSET_PATTERNS)
    if envs.VLLM_USE_MODELSCOPE:
        from modelscope import snapshot_download as ms_snapshot_download  # type: ignore[import-untyped]

        return Path(ms_snapshot_download(model, allow_file_pattern=patterns))
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(model, allow_patterns=patterns))


def _copy_checkpoint_assets(asset_dir: Path, target: Path) -> None:
    """Copy config.json and available tokenizer/processor assets without reading weights."""
    config_path = asset_dir / "config.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"{config_path} is required to build the reference checkpoint")
    copied: set[str] = set()
    for pattern in CHECKPOINT_ASSET_PATTERNS:
        for asset in sorted(asset_dir.glob(pattern)):
            if asset.is_file() and asset.name not in copied:
                shutil.copyfile(asset, target / asset.name)
                copied.add(asset.name)


def _write_sharded_safetensors(
    target: Path,
    tensors: Iterator[tuple[str, torch.Tensor]],
    shard_limit: int,
    *,
    filename_prefix: str = "model",
    required_bytes: int | None = None,
) -> None:
    """Stream tensors into size-bounded safetensors shards and write index.json."""
    from safetensors.torch import save_file

    if shard_limit <= 0:
        raise ValueError("Checkpoint shard size must be positive")
    if required_bytes is not None and shutil.disk_usage(target).free < required_bytes + shard_limit:
        raise OSError("Insufficient space for the generated reference checkpoint and shard headroom")

    state: dict[str, torch.Tensor] = {}
    weight_map: dict[str, str] = {}
    total_bytes = shard_bytes = shard_index = 0

    def flush() -> None:
        nonlocal shard_bytes, shard_index
        if not state:
            return
        shard_index += 1
        filename = f"{filename_prefix}-{shard_index:05d}.safetensors"
        save_file(state, str(target / filename), metadata={"format": "pt"})
        weight_map.update(dict.fromkeys(state, filename))
        state.clear()
        shard_bytes = 0

    for name, tensor in tensors:
        cpu_tensor = tensor.detach().to("cpu").contiguous()
        size_bytes = cpu_tensor.numel() * cpu_tensor.element_size()
        if state and shard_bytes + size_bytes > shard_limit:
            flush()
        state[name] = cpu_tensor
        shard_bytes += size_bytes
        total_bytes += size_bytes
    flush()

    (target / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": total_bytes}, "weight_map": weight_map}, indent=2) + "\n",
        encoding="utf-8",
    )


def _release_device_cache(device: torch.device, *, synchronize: bool = False) -> None:
    """Return transient trainer allocations to the NPU caching allocator."""
    if device.type != "npu":
        return
    npu = getattr(torch, "npu", None)
    if npu is None:
        return
    with npu.device(device):
        if synchronize:
            npu.synchronize()
        npu.empty_cache()


def resize_expert_shape(name: str, shape: tuple[int, ...], intermediate_size: int | None) -> tuple[int, ...]:
    """Force expert MLP tensors to the checkpoint's intermediate dimension.

    ``DeepSeek-V4`` builds routed and shared experts from ``intermediate_size``
    in HF's ``from_config`` path but stores ``moe_intermediate_size`` in the
    checkpoint, so the payload shape has to be corrected or vLLM's loader trips
    ``assert args[0].numel() == args[1].numel()`` while copying an expert shard.
    """
    if intermediate_size is None:
        return shape
    if name.endswith((".mlp.shared_experts.gate_proj.weight", ".mlp.shared_experts.up_proj.weight")):
        return (intermediate_size, shape[-1])
    if name.endswith(".mlp.shared_experts.down_proj.weight"):
        return (shape[0], intermediate_size)
    if ".mlp.experts." in name and name.endswith((".gate_proj.weight", ".up_proj.weight")):
        return (intermediate_size, shape[-1])
    if ".mlp.experts." in name and name.endswith(".down_proj.weight"):
        return (shape[0], intermediate_size)
    return shape


def _apply_hf_overrides(config, overrides: dict[str, Any]) -> None:
    for name, value in overrides.items():
        current = getattr(config, name, None)
        if isinstance(value, dict) and current is not None:
            current.update(value)
        else:
            setattr(config, name, value)


# Default seed preserves existing payloads; HCCL updates select independent seeds.
FIXED_WEIGHT_SEED = 20260915


def _parameter_seed(name: str, payload_seed: int) -> int:
    """Stable per-name seed, so a payload does not depend on iteration order."""
    digest = hashlib.sha256(f"{payload_seed}:{name}".encode()).digest()
    return int.from_bytes(digest[:8], "little") % (2**63 - 1)


def _sampled_tensor(
    name: str,
    shape: tuple[int, ...],
    dtype: torch.dtype,
    device: torch.device,
    *,
    payload_seed: int,
    num_experts: int,
    sample_on_cpu: bool,
    norm_suffixes: tuple[str, ...],
    integer_topk_names: tuple[str, ...] | None,
) -> torch.Tensor:
    """Deterministically sample one payload tensor from its name.

    ``sample_on_cpu`` is not cosmetic.  The CPU and NPU generators do not produce
    the same stream for one seed - verified on this host: ``identical=False``
    with a max absolute difference equal to the whole sampling range - so a
    source whose payload is compared against a startup load produced in another
    process has to pin *where* it samples.  Sources that only ever materialise on
    the device sample there instead, which avoids a host round trip.

    ``integer_topk_names=None`` means "every integer tensor is a (tokens, top_k)
    router table"; otherwise only tensors with one of those name suffixes are,
    and the rest get a plain bit table.
    """
    sample_device = torch.device("cpu") if sample_on_cpu else device
    generator = torch.Generator(device=sample_device).manual_seed(_parameter_seed(name, payload_seed))

    if not dtype.is_floating_point:
        assert num_experts > 0, f"{name}: integer table needs n_routed_experts"
        if integer_topk_names is None:
            assert len(shape) == 2, f"{name}: expected a (tokens, top_k) integer table, got {shape}"
            topk = True
        else:
            topk = len(shape) == 2 and name.endswith(integer_topk_names)
        if topk:
            # Token -> expert tables (DeepSeek-V4's hash router).  Values must stay
            # inside [0, n_routed_experts) *and* be unique within a row: the MC2
            # dispatch/combine kernels assume a token never routes to the same
            # expert twice, which is also why the served model initialises this
            # table duplicate-free (#16485).  Sampling top-k over per-expert
            # scores guarantees both invariants while still differing from the
            # model's own table.
            scores = torch.rand(shape[0], max(num_experts, shape[1]), device=sample_device, generator=generator)
            return scores.topk(shape[1], dim=1).indices.to(dtype).to(device)
        return torch.randint(0, 2, shape, dtype=dtype, device=sample_device, generator=generator).to(device)

    # Sample in fp32 on the CPU (one code path for every float storage dtype)
    # or directly in the storage dtype on the device.
    tensor = torch.empty(shape, dtype=torch.float32 if sample_on_cpu else dtype, device=sample_device)
    if name.endswith(norm_suffixes):
        tensor = tensor.uniform_(0.9, 1.1, generator=generator)
    else:
        tensor = tensor.uniform_(-0.02, 0.02, generator=generator)
    return tensor.to(device=device, dtype=dtype)


class FixedRandomWeightSource(WeightSource):
    """Generate every reduced-model parameter deterministically on demand.

    A meta-device Transformers model provides the complete checkpoint-facing
    name and shape set without allocating model storage. Each iteration derives
    a stable per-parameter seed and regenerates the same BF16 values, avoiding
    both checkpoint weight downloads and a persistent second model copy.

    ``write_checkpoint`` turns the same iteration into a normally-loadable
    checkpoint, which is how the startup-load reference is built: the reference
    and the transfer must see identical names, shapes, dtypes, values and
    integer tables, so they cannot be generated by two code paths.

    draft_case creates an independent draft_source and writes its checkpoint
    under draft/. Iterating this source still yields only target parameters.
    """

    def __init__(
        self,
        case: WeightUpdateModelCase,
        device: torch.device,
        *,
        seed: int = FIXED_WEIGHT_SEED,
        draft_case: WeightUpdateModelCase | None = None,
        draft_seed: int | None = None,
    ) -> None:
        config = AutoConfig.from_pretrained(case.model, trust_remote_code=case.trust_remote_code)
        _apply_hf_overrides(config, case.hf_overrides)
        self._case = case
        meta_config = getattr(config, case.meta_config_attribute) if case.meta_config_attribute else config
        with torch.device("meta"):
            meta_model = AutoModelForCausalLM.from_config(meta_config, trust_remote_code=case.trust_remote_code)

        persistent_state_names = set(meta_model.state_dict())
        self._buffer_values: dict[str, torch.Tensor] = {
            self._apply_name_map(self._checkpoint_name(name, case), case): tensor
            for name, tensor in self._fixed_buffer_values(meta_model).items()
        }

        # Two distinct steps: ``_checkpoint_name`` applies the namespace prefix
        # to the raw meta-model name (once), then the checkpoint rename map runs
        # on the *expanded* names, because the meta model exposes routed experts
        # fused and the per-expert names (gate/up/down -> w1/w3/w2) only exist
        # after the case's checkpoint parameter expander has split them.
        parameters = [
            (
                self._apply_name_map(expanded_name, case),
                resize_expert_shape(expanded_name, expanded_shape, case.expert_intermediate_size),
                torch.bfloat16,
            )
            for name, parameter in meta_model.named_parameters()
            for expanded_name, expanded_shape in case.checkpoint_param_expander(
                self._checkpoint_name(name, case), tuple(parameter.shape)
            )
        ]
        # Include persistent checkpoint state in BF16, while integer tables
        # retain their dtype even when HF marks them non-persistent.
        parameters += [
            (
                self._apply_name_map(self._checkpoint_name(name, case), case),
                tuple(buffer.shape),
                torch.bfloat16 if buffer.dtype.is_floating_point else buffer.dtype,
            )
            for name, buffer in meta_model.named_buffers()
            if name in persistent_state_names or (not buffer.dtype.is_floating_point and not buffer.dtype.is_complex)
        ]
        if case.extra_param_builder is not None:
            assert case.checkpoint_model_prefix is None, "Extra parameter names must already use checkpoint namespaces"
            parameters += case.extra_param_builder(meta_config)
        self._num_experts = int(getattr(meta_config, "n_routed_experts", 0) or 0)
        del meta_model

        if case.checkpoint_parameter_adapter is not None:
            parameters = case.checkpoint_parameter_adapter(meta_config, parameters)

        assert parameters, f"{case.id}: reduced meta model contains no parameters"
        names = [name for name, _, _ in parameters]
        assert len(set(names)) == len(names), f"{case.id}: generated checkpoint parameter names are not unique"
        self._parameters = parameters
        self._device = device
        self.seed = seed
        # Keep the two checkpoint namespaces separate. A draft session sends
        # draft_source, never a target payload with a synthetic "draft." prefix.
        self.draft_source: FixedRandomWeightSource | None = (
            FixedRandomWeightSource(draft_case, device, seed=seed + 1 if draft_seed is None else draft_seed)
            if draft_case is not None
            else None
        )

    def _fixed_buffer_values(self, meta_model: torch.nn.Module) -> dict[str, torch.Tensor]:
        """Optional fixed CPU buffers, keyed by raw meta-model names."""
        return {}

    @staticmethod
    def _checkpoint_name(name: str, case: WeightUpdateModelCase) -> str:
        """Apply the case's checkpoint namespace prefix exactly once."""
        if case.checkpoint_model_prefix is not None and name.startswith("model."):
            return case.checkpoint_model_prefix + name.removeprefix("model.")
        return name

    @staticmethod
    def _apply_name_map(name: str, case: WeightUpdateModelCase) -> str:
        """Apply the case's checkpoint rename map (idempotent per rule)."""
        if case.checkpoint_name_map is not None:
            return case.checkpoint_name_map(name)
        return name

    def _make_tensor(self, name: str, shape: tuple[int, ...], dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
        if name in self._buffer_values:
            buffer = self._buffer_values[name]
            if tuple(buffer.shape) != shape or buffer.dtype != dtype:
                raise ValueError(f"Buffer metadata mismatch: {name}")
            return buffer.to(device=self._device, dtype=dtype, copy=True)
        return _sampled_tensor(
            name,
            shape,
            dtype,
            self._device,
            payload_seed=self.seed,
            num_experts=self._num_experts,
            sample_on_cpu=False,
            norm_suffixes=("norm.weight",),
            integer_topk_names=None,
        )

    @cached_property
    def metadata(self) -> list[ParamMeta]:
        return [ParamMeta(name, dtype, shape) for name, shape, dtype in self._parameters]

    def __iter__(self):
        with torch.no_grad():
            for name, shape, dtype in self._parameters:
                yield name, self._make_tensor(name, shape, dtype)

    def iter_full(self) -> Iterator[tuple[str, torch.Tensor]]:
        """vLLM drives updates through `iter_full()`."""
        yield from self.__iter__()

    @property
    def case_id(self) -> str:
        return self._case.id

    def write_checkpoint(self, directory: str | Path) -> None:
        """Materialize this source's payload as a normally-loadable checkpoint.

        Writes the repository's *own* ``config.json`` (byte for byte) next to a
        safetensors payload holding exactly what iteration yields: the same
        checkpoint-facing names — including the language-model prefix, the
        DeepSeek-V4 rename map and the fused-expert expansion — the same
        corrected expert shapes, and the same integer tables. Nothing is
        recomputed from the published checkpoint, so a reference server started
        on this directory holds the same weights a transfer ships.

        The config is copied rather than re-serialized on purpose. The reference
        server takes the same ``--hf-overrides`` as the live-update lane, so both
        get the reduced model through vLLM's own override path, and both parse
        the very same bytes. A re-serialized config would add the derived fields
        a runtime config object carries (``layer_types`` / ``mlp_layer_types``
        for the *original* layer count, for example), which neither matches the
        published file nor survives vLLM's config validation once
        ``num_hidden_layers`` is reduced.

        The target keeps the original config and receives its case overrides
        through server arguments. The independently loaded draft config includes
        its own case overrides in the draft checkpoint directory.
        """
        from safetensors.torch import save_file

        target = Path(directory)
        target.mkdir(parents=True, exist_ok=True)
        _copy_checkpoint_assets(_resolve_checkpoint_asset_dir(self._case.model), target)
        shard_size = self._case.checkpoint_shard_size_bytes
        if shard_size is None:
            state = {name: tensor.detach().to("cpu").contiguous() for name, tensor in self}
            save_file(state, str(target / "model.safetensors"), metadata={"format": "pt"})
        else:
            required_bytes = sum(math.prod(meta.shape) * meta.dtype.itemsize for meta in self.metadata)
            _write_sharded_safetensors(
                target,
                self.iter_full(),
                shard_size,
                filename_prefix="generated",
                required_bytes=required_bytes,
            )
            # Release transient trainer tensors before the reference server measures
            # free memory on the same chips. Parameters are regenerated for IPC.
            _release_device_cache(self._device, synchronize=True)
        if self.draft_source is not None:
            draft_directory = target / "draft"
            self.draft_source.write_checkpoint(draft_directory)
            overrides = self.draft_source._case.hf_overrides
            if overrides:
                config_path = draft_directory / "config.json"
                config = json.loads(config_path.read_text())
                config.update(overrides)
                config_path.write_text(json.dumps(config))


class Qwen38WeightSource(FixedRandomWeightSource):
    """Fixed-seed Qwen3.8-Flash-Next source with initialized PLE hash buffers."""

    def _fixed_buffer_values(self, meta_model: torch.nn.Module) -> dict[str, torch.Tensor]:
        """Materialize only PLE hash constants; learned parameters stay on meta."""
        # Each trainer process loads the optional PLE implementation when it builds
        # this case's source. Reuse its hash initialization instead of duplicating it.
        from transformers.models.qwen4_exp.modeling_qwen4_exp import (
            Qwen4ExpTextNGramEmbedding,
            _build_layer_multipliers,
        )

        values: dict[str, torch.Tensor] = {}
        with torch.device("cpu"):
            for module_name, module in meta_model.named_modules():
                if not isinstance(module, Qwen4ExpTextNGramEmbedding):
                    continue
                buffers = {
                    "layer_multipliers": _build_layer_multipliers(
                        module.unigram_vocab_size, module.ngram_size, module.ple_layer_index, module.seed
                    ),
                    "ngram_heads_vocab_sizes": torch.tensor(module.head_vocab_sizes, dtype=torch.int64),
                    "ngram_heads_offsets": torch.tensor(module.head_offsets, dtype=torch.int64),
                }
                for leaf, tensor in buffers.items():
                    values[f"{module_name}.{leaf}"] = tensor
        return values


MX_GROUP_SIZE = 32
QUANT_DESCRIPTION_FILENAME = "quant_model_description.json"


def _mxfp8_dynamic_quant(tensor: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize along the input dimension to FP8, one E8M0 scale per group."""
    import torch_npu

    return torch_npu.npu_dynamic_mx_quant(tensor, axis=-1, dst_type=torch.float8_e4m3fn)


def _mxfp4_dynamic_quant(tensor: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize to FP4, which packs two values into every byte of the input dimension."""
    import torch_npu

    return torch_npu.npu_dynamic_mx_quant(tensor, axis=-1, dst_type=torch_npu.float4_e2m1fn_x2)


@dataclass(frozen=True)
class MXQuantScheme:
    """One low-precision (microscaling) weight export a trainer can ship.

    Both schemes pair the weight with one E8M0 scale per ``MX_GROUP_SIZE`` input
    elements; only the weight's storage differs. W8A8 keeps one FP8 value per
    element, while W4A8 packs two FP4 values into one byte and therefore halves
    the checkpoint's input dimension. Everything that depends on the choice
    (metadata dtypes, checkpoint shapes, quantization op) is derived from here,
    so a lane cannot mix a W8A8 recipe with W4A8 payload shapes.
    """

    name: str
    """Short identifier for diagnostics, e.g. ``w4a8-mxfp4``."""

    quant_type: str
    """ModelSlim ``model_quant_type`` the synthetic recipe declares."""

    weight_dtype: torch.dtype
    """Storage dtype of the exported weight tensor."""

    weight_pack_factor: int
    """Weight elements stored per element of ``weight_dtype``."""

    quantize: Callable[[torch.Tensor], tuple[torch.Tensor, torch.Tensor]]
    """Quantize one BF16 projection into ``(packed weight, E8M0 scales)``."""


MXFP8_SCHEME = MXQuantScheme(
    name="w8a8-mxfp8",
    quant_type="W8A8_MXFP8",
    weight_dtype=torch.float8_e4m3fn,
    weight_pack_factor=1,
    quantize=_mxfp8_dynamic_quant,
)


MXFP4_SCHEME = MXQuantScheme(
    name="w4a8-mxfp4",
    quant_type="W4A8_MXFP",
    weight_dtype=torch.uint8,
    weight_pack_factor=2,
    quantize=_mxfp4_dynamic_quant,
)


def write_msmodelslim_quant_config(
    case: WeightUpdateModelCase,
    directory: str | Path,
    *,
    source: FixedRandomWeightSource | None = None,
    scheme: MXQuantScheme = MXFP8_SCHEME,
) -> Path:
    """Write a synthetic ModelSlim recipe beside a temporary random checkpoint.

    ``scheme`` selects the export format: the recipe declares the scheme's
    ``model_quant_type`` for the checkpoint as a whole and for every projection
    weight, so one builder describes both a W8A8-MXFP8 and a W4A8-MXFP4
    checkpoint.

    The source applies hf_overrides before constructing a meta model and
    expanding experts. Reading metadata never materializes random weights.
    This is a test recipe, not a calibrated ModelSlim export.
    """
    if source is None:
        source = FixedRandomWeightSource(case, torch.device("cpu"))
    description = {
        "quant_method": "ascend",
        "model_quant_type": scheme.quant_type,
        "group_size": MX_GROUP_SIZE,
    }
    float_modules = {
        "embed_tokens",
        "embedding",
        "lm_head",
        "gate",
        "router",
        "shared_expert_gate",
    }
    for param in source.metadata:
        if not param.name.endswith(".weight"):
            continue
        module = param.name.removesuffix(".weight").rsplit(".", 1)[-1]
        quantized = len(param.shape) == 2 and module not in float_modules and "norm" not in module
        description[param.name] = scheme.quant_type if quantized else "FLOAT"
    if not any(name.endswith(".weight") and value == scheme.quant_type for name, value in description.items()):
        raise ValueError(f"{case.id}: no projection weights selected for {scheme.quant_type}")
    path = Path(directory) / QUANT_DESCRIPTION_FILENAME
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(description, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path


class MXFPWeightSource(WeightSource):
    """Simulate a trainer exporting BF16 master weights as MX weights/scales.

    ``scheme`` selects the export format (``MXFP8_SCHEME`` / ``MXFP4_SCHEME``),
    so one class carries both a W8A8-MXFP8 and a W4A8-MXFP4 lane. Metadata
    describes the wire representation. The exact same iterator writes the
    fresh-load checkpoint and supplies HCCL. No rollout quantizer is used.
    """

    def __init__(
        self,
        case: WeightUpdateModelCase,
        device: torch.device,
        *,
        seed: int = FIXED_WEIGHT_SEED,
        scheme: MXQuantScheme = MXFP8_SCHEME,
        weight_multiplier: float = 1.0,
    ) -> None:
        self._source = FixedRandomWeightSource(case, device, seed=seed)
        self._case = case
        self._scheme = scheme
        self._weight_multiplier = weight_multiplier
        with tempfile.TemporaryDirectory(prefix=f"mx-recipe-{scheme.name}-") as directory:
            path = write_msmodelslim_quant_config(case, directory, source=self._source, scheme=scheme)
            self.quant_description = json.loads(path.read_text())

    @property
    def case_id(self) -> str:
        return self._case.id

    @property
    def seed(self) -> int:
        return self._source.seed

    @cached_property
    def metadata(self) -> list[ParamMeta]:
        result = []
        for param in self._source.metadata:
            if self.quant_description.get(param.name) != self._scheme.quant_type:
                result.append(param)
                continue
            if param.shape[-1] % self._scheme.weight_pack_factor:
                raise ValueError(f"{param.name}: input dimension is not divisible by {self._scheme.weight_pack_factor}")
            groups = math.ceil(param.shape[-1] / MX_GROUP_SIZE)
            shape = (*param.shape[:-1], param.shape[-1] // self._scheme.weight_pack_factor)
            result.append(ParamMeta(param.name, self._scheme.weight_dtype, shape))
            result.append(ParamMeta(param.name + "_scale", torch.uint8, (*param.shape[:-1], groups)))
        return result

    def __iter__(self) -> Iterator[tuple[str, torch.Tensor]]:
        with torch.no_grad():
            for name, tensor in self._source:
                if self.quant_description.get(name) != self._scheme.quant_type:
                    yield name, tensor
                    continue
                # The constructor fixes this source's payload; HCCL selects
                # independent sources rather than mutating a revision counter.
                if self._weight_multiplier != 1.0:
                    tensor = tensor * self._weight_multiplier
                weight, scale = self._scheme.quantize(tensor.to(torch.bfloat16).contiguous())
                groups = math.ceil(tensor.shape[-1] / MX_GROUP_SIZE)
                shape = (*tensor.shape[:-1], tensor.shape[-1] // self._scheme.weight_pack_factor)
                # FP4 packs two values per byte, so its weight arrives as a
                # packed tensor that the checkpoint stores as plain uint8.
                yield name, weight.view(self._scheme.weight_dtype).reshape(shape).contiguous()
                yield name + "_scale", scale.view(torch.uint8).flatten(-2, -1)[..., :groups].contiguous()

    def iter_full(self) -> Iterator[tuple[str, torch.Tensor]]:
        yield from self

    def write_checkpoint(self, directory: str | Path) -> None:
        from huggingface_hub import hf_hub_download
        from safetensors.torch import save_file

        target = Path(directory)
        target.mkdir(parents=True, exist_ok=True)
        local_config = Path(self._case.model) / "config.json"
        config = local_config if local_config.is_file() else hf_hub_download(self._case.model, "config.json")
        shutil.copyfile(config, target / "config.json")
        (target / QUANT_DESCRIPTION_FILENAME).write_text(json.dumps(self.quant_description), encoding="utf-8")
        state = {name: tensor.detach().cpu().contiguous() for name, tensor in self}
        save_file(state, str(target / "model.safetensors"), metadata={"format": "pt"})


# ---------------------------------------------------------------------------
# DeepSeek-V4.1: geometry from the published checkpoint's safetensors headers
# ---------------------------------------------------------------------------

# Header cache and the checkpoint it is read from.  The readers below never
# hardcode one host: ``HF_ENDPOINT`` (a mirror or an offline proxy) comes first,
# then the public mirror, then huggingface.co.
_DSV41_HEADER_CACHE = Path(os.environ.get("DSV41_HEADER_CACHE", "/tmp/dsv41_safetensors_headers"))
_DSV41_HF_REPO = os.environ.get("DSV41_HF_REPO", "deepseek-ai/DeepSeek-V4.1-Flash")
# The layout comes from the V4.1 export the cluster already synced, resolved the way
# `kv_pool/test_deepseek_v41_flash_kv_pool_ab_a2.py` resolves its model: a local
# directory (DSV41_HF_REPO pointing at one, or the shared export), else the released
# ModelScope id (whose snapshot the runner caches offline), else the published repo.
# The export is quantized; only its index and shard headers are read - the payload is
# generated in bf16 and the quantization companions are filtered out.
_DSV41_SHARE_DIR = "/mnt/share/weight/DeepSeek-V4.1-Flash-1017-w4a8"
_DSV41_LAYOUT_REPO = "Eco-Tech/DeepSeek-V4.1-Flash-w4a8"


def _dsv41_layout_model() -> str:
    """The checkpoint directory (or id) the layout is read from."""

    if os.path.isdir(_DSV41_HF_REPO):
        return _DSV41_HF_REPO
    if os.path.isdir(_DSV41_SHARE_DIR):
        return _DSV41_SHARE_DIR
    try:
        from modelscope import snapshot_download  # type: ignore[import-untyped]

        return str(snapshot_download(_DSV41_LAYOUT_REPO, local_files_only=True))
    except Exception:  # noqa: BLE001 - fall back to the published bf16 repository
        return _DSV41_HF_REPO


# Ascend's released quantized checkpoints (``Eco-Tech/DeepSeek-V4.1-Flash-*``) ship
# ``quant_model_weights.safetensors.index.json``; the bf16 repo uses the plain name.
_DSV41_INDEX_FILES = (
    "quant_model_weights.safetensors.index.json",
    "model.safetensors.index.json",
)

# Target size of one checkpoint shard written by the V4.1 ``write_checkpoint``.
_DSV41_SHARD_BYTES = 4 << 30

_DSV41_TORCH_DTYPES = {
    "F64": torch.float64,
    "F32": torch.float32,
    "F16": torch.float16,
    "BF16": torch.bfloat16,
    "F8_E4M3": torch.float8_e4m3fn,
    "F8_E5M2": torch.float8_e5m2,
    "I64": torch.int64,
    "I32": torch.int32,
    "I16": torch.int16,
    "I8": torch.int8,
    "U8": torch.uint8,
    "BOOL": torch.bool,
}

_DSV41_GATE_TENSOR = re.compile(r"^layers\.\d+\.ffn\.gate\.(weight|bias|bias_vl)$")
_DSV41_LAYER_INDEX = re.compile(r"^layers\.(\d+)\.")
_DSV41_VISION_BLOCK = re.compile(r"^vision\.blocks\.(\d+)\.")
_DSV41_ENGRAM_EMBED = re.compile(r"^layers\.(\d+)\.engram\.embed\.weight$")


@dataclass(frozen=True)
class TensorSpec:
    """One payload tensor: checkpoint-facing name, torch dtype, logical shape."""

    name: str
    dtype: torch.dtype
    shape: tuple[int, ...]


def _modelscope_cache_dirs(model: str) -> list[Path]:
    """Where the ModelScope SDK may already have a downloaded snapshot.

    ``MODELSCOPE_CACHE`` can be the cache root itself, and the SDK nests it under
    ``hub/`` or ``hub/models/`` depending on version; it also encodes ``.`` in the
    model name as ``___``. Covering all of these keeps an already-synced checkpoint
    reachable without another override.
    """
    names = [model]
    if "." in model:
        names.append(model.replace(".", "___"))
    roots: list[Path] = []
    scope_cache = os.environ.get("MODELSCOPE_CACHE")
    if scope_cache:
        roots.append(Path(scope_cache))
    roots.append(Path.home() / ".cache" / "modelscope")
    dirs: list[Path] = []
    for root in roots:
        for name in names:
            dirs.append(root / name)
            dirs.append(root / "hub" / name)
            dirs.append(root / "hub" / "models" / name)
    return dirs


def _dsv41_local_dirs(model: str) -> list[Path]:
    """Local directories that may already hold the checkpoint, most specific first.

    ``model`` is the released repository, or a directory when ``DSV41_HF_REPO``
    names the copy CI synced.  A local path and the ModelScope snapshot cache are
    the other fallbacks.  Reading the index and the shard headers from there keeps
    the lane off the network when the weights are already on disk.
    """
    dirs: list[Path] = []
    model_path = Path(model)
    if model_path.is_dir():
        dirs.append(model_path)
    dirs.extend(_modelscope_cache_dirs(model))
    return list(dict.fromkeys(dirs))


def _model_file(model: str, name: str, *, download: bool = True) -> Path | None:
    """One of the model's own files, from a local directory or the hub cache.

    ``download=False`` only looks at local directories and the HF cache, which is
    what a shard header needs: reading a header must never start a shard download.
    """
    for directory in _dsv41_local_dirs(model):
        candidate = directory / name
        if candidate.is_file():
            return candidate
    try:
        from huggingface_hub import try_to_load_from_cache

        cached = try_to_load_from_cache(model, name)
    except Exception:  # noqa: BLE001 - no cache entry is a normal miss
        cached = None
    if isinstance(cached, str) and (not download or not envs.VLLM_USE_MODELSCOPE):
        return Path(cached)
    if not download:
        return None
    try:
        if envs.VLLM_USE_MODELSCOPE:
            from modelscope import model_file_download  # type: ignore[import-untyped]

            return Path(model_file_download(model, name))
        from huggingface_hub import hf_hub_download

        return Path(hf_hub_download(model, name))
    except Exception:  # noqa: BLE001 - the caller decides whether it is required
        return None


def _read_safetensors_header(path: Path) -> dict:
    """Parse a local shard's JSON header, without touching the tensor bytes."""
    with path.open("rb") as handle:
        raw_len = handle.read(8)
        if len(raw_len) < 8:
            raise RuntimeError(f"{path.name}: short safetensors header")
        header_len = struct.unpack("<Q", raw_len)[0]
        raw_header = handle.read(header_len)
    if len(raw_header) < header_len:
        raise RuntimeError(f"{path.name}: truncated safetensors header")
    header = json.loads(raw_header)
    header.pop("__metadata__", None)
    return header


@cache
def _read_model_config(model: str) -> dict[str, Any]:
    """The model's ``config.json`` as a dict, read once per model."""
    path = _model_file(model, "config.json")
    if path is None:
        # Reuse the V4 asset resolution: ModelScope or HF ``snapshot_download`` with
        # the asset-only patterns, so resolving a config never pulls weights.
        path = _resolve_checkpoint_asset_dir(model) / "config.json"
    if not path.is_file():
        raise FileNotFoundError(f"could not read config.json from {model!r}")
    return json.loads(path.read_text())


def _dsv41_text_config(case: Any) -> dict[str, Any]:
    """The case's effective ``text_config``: the released one, then its overrides.

    Overrides are flat because ``DeepseekV41Config`` flattens ``text_config`` before
    ``get_config`` applies them; a nested override would replace the sub-config.
    """
    text = dict(_read_model_config(case.model).get("text_config") or {})
    for key, value in (case.hf_overrides or {}).items():
        if key in text:
            text[key] = value
    return text


def _dsv41_engram_table_shapes(text_config: dict[str, Any]) -> dict[str, tuple[int, int]]:
    """Exact engram table shapes for the reduced config.

    ``EngramLayout`` draws one prime near ``engram_vocab_size`` per (n-gram size,
    head) pair and never reuses a prime, so the row count is driven by
    ``engram_vocab_size`` and only bounded by ``engram_num_embeddings``
    (``assert sum(head_sizes) <= num_embeddings``).  Asking the real layout is
    the only way to stay in step with ``find_next_prime``.
    """
    from vllm.models.deepseek_v41.common.engram import EngramLayout

    layout = EngramLayout.from_config(SimpleNamespace(**text_config))
    if layout is None:
        return {}
    shapes: dict[str, tuple[int, int]] = {}
    for slot, layer_id in enumerate(layout.layer_ids):
        rows = sum(size for order in layout.primes[slot] for size in order)
        shapes[f"layers.{layer_id}.engram.embed.weight"] = (rows, layout.head_dim)
    return shapes


def _dsv41_endpoints() -> list[str]:
    """Base URLs to read the checkpoint from, in the order they are tried.

    ``HF_ENDPOINT`` wins when it is set, because that is where the caller wants
    the bytes to come from.  ``hf-mirror.com`` comes before ``huggingface.co``:
    CI runners reach the mirror but not the primary, and a 5xx from the primary
    there is what turned this lane red.
    """
    configured = os.environ.get("HF_ENDPOINT", "").rstrip("/")
    candidates = [configured] if configured else []
    candidates += ["https://hf-mirror.com", "https://huggingface.co"]
    endpoints: list[str] = []
    for candidate in candidates:
        if candidate and candidate not in endpoints:
            endpoints.append(candidate)
    return endpoints


def _checkpoint_http_get(
    path: str,
    *,
    endpoints: list[str] | None = None,
    headers: dict[str, str] | None = None,
    timeout: int = 180,
    limit: int | None = None,
) -> bytes:
    """GET ``path`` from the first endpoint that answers.

    ``stream=True`` matters even though a range request is what we send: a mirror
    that ignores ``Range`` answers 200 with the whole shard, and a non-streaming
    ``response.content`` would then pull a multi-gigabyte file into memory.

    Each endpoint gets one attempt. The failures are collected so a lane that
    cannot reach any of them reports which hosts were tried and why each failed,
    instead of only the last error.
    """
    import requests

    failures: list[str] = []
    for endpoint in endpoints or _dsv41_endpoints():
        url = f"{endpoint}/{path}"
        try:
            with requests.get(url, headers=headers, timeout=timeout, stream=True) as response:
                response.raise_for_status()
                if limit is None:
                    return response.content
                chunks: list[bytes] = []
                read = 0
                for chunk in response.iter_content(chunk_size=1 << 16):
                    chunks.append(chunk)
                    read += len(chunk)
                    if read >= limit:
                        break
                return b"".join(chunks)
        except Exception as exc:  # noqa: BLE001 - reported after every endpoint failed
            failures.append(f"{endpoint}: {type(exc).__name__}: {exc}")
    raise RuntimeError(f"could not read {path!r} from any checkpoint host: " + "; ".join(failures))


def _dsv41_fetch_weight_map(model: str) -> dict[str, str]:
    """The checkpoint's ``weight_map`` (tensor name -> shard file)."""
    _DSV41_HEADER_CACHE.mkdir(parents=True, exist_ok=True)
    cached = _DSV41_HEADER_CACHE / "weight_map.json"
    if cached.exists():
        return json.loads(cached.read_text())

    root = Path(model)
    for name in _DSV41_INDEX_FILES:
        # The lane may point at the synced checkpoint directly (the way the SIT cases
        # pass a local directory) or name the repository; read a local index when one
        # exists so the lane stays off the network. The index is a few MiB and may
        # still be fetched through the hub when the cache misses; shard headers never
        # are.
        local = root / name if root.is_dir() else _model_file(model, name)
        if local is not None and local.is_file():
            weight_map = json.loads(local.read_text())["weight_map"]
            cached.write_text(json.dumps(weight_map))
            return weight_map
    if root.is_dir():
        raise FileNotFoundError(f"{model}: no checkpoint index ({' or '.join(_DSV41_INDEX_FILES)}) in the directory")

    failures: list[str] = []
    for name in _DSV41_INDEX_FILES:
        path = f"{model}/resolve/main/{name}"
        try:
            weight_map = json.loads(_checkpoint_http_get(path))["weight_map"]
        except Exception as exc:  # noqa: BLE001 - reported after every name failed
            failures.append(f"{name}: {type(exc).__name__}: {exc}")
            continue
        cached.write_text(json.dumps(weight_map))
        return weight_map
    raise RuntimeError("could not read the checkpoint index from any source: " + "; ".join(failures))


def _dsv41_fetch_header(shard: str, model: str) -> dict:
    """Read one shard's header; never the weights.

    A shard starts with a ``<u64 header_len>`` followed by a JSON blob of
    ``name -> dtype, shape``, so only the leading bytes are needed.

    The smallest range that usually fits is requested first and only grown when
    the header genuinely is bigger — asking for a fixed 8 MiB per shard would
    waste hundreds of MiB across a 48-shard checkpoint whose headers are tens of
    KiB.
    """
    _DSV41_HEADER_CACHE.mkdir(parents=True, exist_ok=True)
    cached = _DSV41_HEADER_CACHE / f"{shard}.json"
    if cached.exists():
        return json.loads(cached.read_text())

    local = _model_file(model, shard, download=False)
    if local is not None:
        header = _read_safetensors_header(local)
        cached.write_text(json.dumps(header))
        return header
    if Path(model).is_dir():
        raise FileNotFoundError(f"{model}: shard {shard} is missing from the checkpoint directory")

    path = f"{model}/resolve/main/{shard}"
    header_len = 0
    for limit in (1 << 20, 8 << 20, 64 << 20):
        raw = _checkpoint_http_get(path, headers={"Range": f"bytes=0-{limit - 1}"}, limit=limit)
        if len(raw) < 8:
            raise RuntimeError(f"{shard}: short range response ({len(raw)} bytes)")
        header_len = struct.unpack("<Q", raw[:8])[0]
        if 8 + header_len <= len(raw):
            break
    else:
        raise RuntimeError(f"{shard}: header claims {header_len} bytes, more than the largest range fetched")

    header = json.loads(raw[8 : 8 + header_len])
    header.pop("__metadata__", None)
    cached.write_text(json.dumps(header))
    return header


class DeepseekV41WeightSource(WeightSource):
    """Generate the reduced V4.1 payload's tensors deterministically on demand.

    Same contract as ``FixedRandomWeightSource`` — stable per name, regenerated
    rather than stored, and able to materialise itself as a normal checkpoint for
    the startup-load oracle — but the layout comes from the published
    checkpoint's safetensors headers instead of a Transformers meta model, which
    V4.1 does not have.

    The lane keeps every layer and the released ``hidden_size`` / ``head_dim`` /
    ``moe_intermediate_size``, so a surviving tensor has the shape the checkpoint
    gives it; only counts shrink (experts, Engram vocabulary, MTP stages, vision
    blocks), and that reduction travels as the case's flat ``hf_overrides`` (see
    ``_dsv41_text_config``).
    Two deliberate exceptions to "headers are the truth":

    * the Engram table's row count is derived from the real ``EngramLayout``
      (primes near ``engram_vocab_size``), not from ``engram_num_embeddings``;
    * the lane is bf16 while the checkpoint is FP8/FP4 with block scales, so
      ``_payload_spec`` maps dtypes and packed shapes instead of copying them.

    No rename map is needed: the header names *are* the checkpoint-facing names,
    because nothing is synthesised through an HF model first.
    """

    def __init__(self, case: Any, device: torch.device, *, seed: int = FIXED_WEIGHT_SEED) -> None:
        text = _dsv41_text_config(case)
        self._case = case
        self._device = device
        self.seed = seed
        self._num_layers = int(text.get("num_hidden_layers", 40))
        self._num_experts = int(text.get("n_routed_experts", 384))
        self._num_nextn = int(text.get("num_nextn_predict_layers", 0))
        self._engram_layer_ids = tuple(text.get("engram_layer_ids") or ())
        self._engram_shapes = _dsv41_engram_table_shapes(text) if self._engram_layer_ids else {}
        self._num_vision_blocks = int(
            _read_model_config(case.model).get("vision_config", {}).get("num_hidden_layers", 2)
        )
        self._specs = self._read_layout()

    # -- layout -------------------------------------------------------------

    def _in_reduced_lane(self, name: str) -> bool:
        """Keep only what the reduced case actually instantiates.

        The three exclusions are config-driven on purpose: the lane keeps all
        ``num_hidden_layers`` layers, so anything the config still turns on has
        to reach ``load_weights``.
        """
        if name.endswith((".scale", "weight_scale", "weight_offset", "scale_bias")):
            # Block scales have no counterpart in a bf16 model.  This has to be
            # tested *before* the engram branch: an ``engram.embed.scale`` that
            # slips through gets rewritten to ``...embed_tokens.weight_scale_inv``
            # by the model's name mapper, and a bf16 engram table has no such
            # parameter, so ``params_dict[name]`` raises ``KeyError``.  The Ascend
            # quantized checkpoints add ``weight_scale``/``weight_offset``/
            # ``scale_bias`` companions for every quantized linear.
            # ``hc_attn_scale`` ends in ``_scale``, not ``.scale``, and is real.
            return False
        if name.startswith("mtp."):
            # num_nextn_predict_layers == 0 turns the MTP / dSpark stages off.
            return self._num_nextn > 0
        if ".engram." in name:
            # The tables themselves are kept (CPU-offloaded by the server), but
            # only for the layers the config still lists.
            match = _DSV41_ENGRAM_EMBED.match(name) or re.match(r"^layers\.(\d+)\.engram\.", name)
            if match is None:
                return False
            return int(match.group(1)) in self._engram_layer_ids

        if name.startswith("vision.blocks."):
            match = _DSV41_VISION_BLOCK.match(name)
            return match is not None and int(match.group(1)) < self._num_vision_blocks

        if not name.startswith("layers."):
            # embed / norm / head / vision.norm / vision.patch_embed / aligner.*
            return True

        match = _DSV41_LAYER_INDEX.match(name)
        if match is None or int(match.group(1)) >= self._num_layers:
            return False

        parts = name.split(".")
        if "experts" in parts:  # layers.N.ffn.experts.E.<...>
            idx = parts.index("experts")
            if idx + 1 < len(parts) and parts[idx + 1].isdigit():
                return int(parts[idx + 1]) < self._num_experts
        return True

    def _payload_spec(
        self, name: str, dtype: str, shape: tuple[int, ...], dense_quant: bool
    ) -> tuple[torch.dtype, tuple[int, ...]]:
        """Map one checkpoint tensor onto the bf16 model's expectation."""
        if name in self._engram_shapes:
            # The reduced engram_vocab_size moved the row count away from the
            # published header; the layout is the authority here.
            return torch.bfloat16, self._engram_shapes[name]
        if dtype == "I8":
            if dense_quant:
                # Ascend's W4A8/W8A8 export keeps the dense [out, in] shape and
                # carries the scaling factors as companion tensors.
                return torch.bfloat16, shape
            # The packed FP4 export only quantizes the routed experts and halves
            # the last dimension; anything else being int8 means the assumption is
            # wrong.
            assert ".experts." in name, f"{name}: unexpected int8 tensor outside the experts"
            return torch.bfloat16, (*shape[:-1], shape[-1] * 2)
        if dtype.startswith("F8_"):
            return torch.bfloat16, shape
        if _DSV41_GATE_TENSOR.match(name):
            # The router is shaped by the expert count.
            return _DSV41_TORCH_DTYPES[dtype], (self._num_experts, *shape[1:])
        return _DSV41_TORCH_DTYPES[dtype], shape

    def _read_layout(self) -> list[TensorSpec]:
        model = _dsv41_layout_model()
        weight_map = _dsv41_fetch_weight_map(model)
        # ``weight_offset``/``scale_bias`` belong to an Ascend quantized export; the
        # packed-FP4 bf16 export has neither, so their presence identifies the
        # storage format without guessing from shapes.
        dense_quant = any(name.endswith(".weight_offset") for name in weight_map)
        # The index already names every tensor, so the reduced filter runs before any
        # header is read and only the shards that kept a tensor are fetched. The
        # quantized releases spread 187k tensors (scales, offsets, layers the case
        # drops) over 85 shards, most of which the lane never needs.
        needed: dict[str, set[str]] = {}
        for name, shard in weight_map.items():
            if self._in_reduced_lane(name):
                needed.setdefault(shard, set()).add(name)
        specs: list[TensorSpec] = []
        for shard, names in sorted(needed.items()):
            for name, entry in _dsv41_fetch_header(shard, model).items():
                if name not in names:
                    continue
                dtype, shape = self._payload_spec(name, entry["dtype"], tuple(entry["shape"]), dense_quant)
                specs.append(TensorSpec(name, dtype, shape))
        specs.sort(key=lambda spec: spec.name)
        assert specs, (
            f"{self._case.id}: no tensors survived the reduced filter "
            f"(layers<{self._num_layers}, experts<{self._num_experts})"
        )
        return specs

    # -- WeightSource -------------------------------------------------------

    # ``WeightSource.__init_subclass__`` rejects a plain method here: engines
    # read the metadata repeatedly and plan from it, so it must be computed once
    # and never change. Same contract as ``FixedRandomWeightSource``.
    @cached_property
    def metadata(self) -> list[ParamMeta]:
        return [ParamMeta(spec.name, spec.dtype, spec.shape) for spec in self._specs]

    def _make_tensor(self, spec: TensorSpec) -> torch.Tensor:
        return _sampled_tensor(
            spec.name,
            spec.shape,
            spec.dtype,
            self._device,
            payload_seed=self.seed,
            num_experts=self._num_experts,
            sample_on_cpu=True,
            norm_suffixes=("norm.weight", "attn_sink"),
            integer_topk_names=("tid2eid", "eid2tid"),
        )

    def __iter__(self) -> Iterator[tuple[str, torch.Tensor]]:
        with torch.no_grad():
            for spec in self._specs:
                yield spec.name, self._make_tensor(spec)

    def iter_full(self) -> Iterator[tuple[str, torch.Tensor]]:
        """vLLM drives weight updates through ``iter_full()``."""
        yield from self.__iter__()

    @property
    def case_id(self) -> str:
        return self._case.id

    def max_tensor_bytes(self) -> int:
        return max(int(torch.tensor(spec.shape).prod()) * spec.dtype.itemsize for spec in self._specs)

    def write_checkpoint(self, directory: str | Path) -> None:
        """Materialise this source's payload as a normally-loadable checkpoint.

        Unlike ``FixedRandomWeightSource`` this shards the tensors behind a
        ``model.safetensors.index.json``: the config and tokenizer come from the
        lane's own model (a directory, or the HuggingFace cache), and a single
        ``model.safetensors`` is not
        enough once engram is enabled, because the engram preflight rejects
        anything that is not an *indexed* checkpoint — "Engram table
        'layers.N.engram.embed.weight' is not in an indexed safetensors
        checkpoint ... (found: no index)".

        The config is copied rather than re-serialised on purpose: a
        re-serialised config would carry the derived fields a runtime config
        object holds, which matches neither the published file nor survives
        validation once the layer count is reduced.
        """
        target = Path(directory)
        target.mkdir(parents=True, exist_ok=True)
        _copy_checkpoint_assets(_resolve_checkpoint_asset_dir(self._case.model), target)
        # A few GiB per shard, so the 49 GiB payload never has to sit in host
        # memory all at once.
        _write_sharded_safetensors(target, iter(self), _DSV41_SHARD_BYTES, filename_prefix="model")
        # Every tensor above was materialised on the NPU and then copied to CPU.
        # The caching allocator keeps those blocks, and at 40 layers the retained
        # total is enough to starve the server that starts next on the same chip
        # ("Free memory on device ... is less than desired GPU memory
        # utilization"), so hand the memory back explicitly.
        _release_device_cache(self._device)


def _update_checkpoint_config(config: dict, overrides: dict) -> None:
    """Apply nested HF overrides to config.json, preserving sibling fields."""
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(config.get(key), dict):
            _update_checkpoint_config(config[key], value)
        else:
            config[key] = value


def _step5_meta_layout(backbone_dir: Path, reduced_config: dict) -> list[tuple[str, tuple[int, ...], str]]:
    # The official scripts use absolute sibling imports (model, kernel and vision_encoder).
    sys.path.insert(0, str(backbone_dir))
    backbone = import_module("model")
    # TP1 gives the full checkpoint shapes. state_dict includes the persistent FP32 ssmax_s buffer.
    config = backbone.Step5VLConfig(**(reduced_config | {"tp_size": 1}))
    with torch.device("meta"):
        state = backbone.Step5ForConditionalGeneration(config).state_dict()
    return [(name, tuple(t.shape), str(t.dtype).removeprefix("torch.")) for name, t in sorted(state.items())]


class Step5WeightSource(WeightSource):
    """Generate identical CPU-sampled weights for startup loading and IPC."""

    seed = FIXED_WEIGHT_SEED

    def __init__(self, case: WeightUpdateModelCase, device: torch.device, *, seed: int = FIXED_WEIGHT_SEED) -> None:
        from modelscope import snapshot_download

        self.case_id = case.id
        self.device = device
        self.seed = seed
        # ModelScope 1.37 restricts mixed patterns to inference/ and skips root tokenizer files.
        self.asset_dir = Path(snapshot_download(case.model, allow_file_pattern=list(CHECKPOINT_ASSET_PATTERNS)))
        backbone_files = ["inference/model.py", "inference/vision_encoder.py", "inference/kernel.py"]
        backbone_dir = Path(snapshot_download(case.model, allow_file_pattern=backbone_files)) / "inference"
        self.config = json.loads((self.asset_dir / "config.json").read_text())
        _update_checkpoint_config(self.config, case.hf_overrides)
        # Isolate the reference implementation's absolute sibling imports from the trainer.
        with ProcessPoolExecutor(max_workers=1, mp_context=multiprocessing.get_context("spawn")) as pool:
            metadata = pool.submit(_step5_meta_layout, backbone_dir, self.config).result()
        self.specs = [TensorSpec(name, getattr(torch, dtype), tuple(shape)) for name, shape, dtype in metadata]

    @cached_property
    def metadata(self) -> list[ParamMeta]:
        return [ParamMeta(spec.name, spec.dtype, spec.shape) for spec in self.specs]

    def _make_tensor(self, spec: TensorSpec) -> torch.Tensor:
        cpu = torch.device("cpu")
        for suffix, value in ((".gamma", 0.1), (".ssmax_s", 1.0), (".bias", 0.0)):
            if spec.name.endswith(suffix):
                return torch.full(spec.shape, value, dtype=spec.dtype, device=cpu)
        return _sampled_tensor(
            spec.name,
            spec.shape,
            spec.dtype,
            cpu,
            payload_seed=self.seed,
            num_experts=0,
            sample_on_cpu=True,
            norm_suffixes=("norm.weight", "ln_pre.weight", "ln_1.weight", "ln_2.weight"),
            integer_topk_names=None,
        )

    def _cpu_tensors(self) -> Iterator[tuple[str, torch.Tensor]]:
        for spec in self.specs:
            yield spec.name, self._make_tensor(spec)

    def iter_full(self) -> Iterator[tuple[str, torch.Tensor]]:
        for name, tensor in self._cpu_tensors():
            yield name, tensor.to(self.device)

    def write_checkpoint(self, directory: str | Path) -> None:
        target = Path(directory)
        target.mkdir(parents=True, exist_ok=True)
        _copy_checkpoint_assets(self.asset_dir, target)
        (target / "config.json").write_text(json.dumps(self.config))
        _write_sharded_safetensors(target, self._cpu_tensors(), shard_limit=256 << 20)


def packed_buffer_size_for(source: WeightSource) -> int:
    """Size a packed transfer buffer so every single tensor fits.

    Both engines default to 1 GiB, which is smaller than the largest tensor of
    some reduced cases (GLM-5.1's embedding is ~1.9 GB), and the producer then
    raises ``ValueError: Tensor ... exceeds buffer_size_bytes``. Keep the 1 GiB
    floor and add 128 MiB of headroom above the largest tensor.
    """
    metadata = source.metadata
    max_tensor_bytes = max(math.prod(meta.shape) * meta.dtype.itemsize for meta in metadata)
    return max(max_tensor_bytes + 128 * 2**20, 2**30)


def make_weight_source(
    case: WeightUpdateModelCase,
    device: torch.device,
    *,
    seed: int = FIXED_WEIGHT_SEED,
) -> WeightSource:
    """Build the payload source a case declares, or the default random one.

    A case factory owns format conversion or architecture-specific enumeration
    and receives the seed for independent A/B payloads. Cases without a factory
    use BF16 ``FixedRandomWeightSource``. Every implementation supplies the same
    ``WeightSource`` metadata/iterator contract to the transport.
    """
    if case.weight_source_factory is not None:
        return case.weight_source_factory(case, device, seed=seed)
    return FixedRandomWeightSource(case, device, seed=seed)


@contextlib.contextmanager
def fixed_startup_checkpoint(source: WeightSource) -> Iterator[str]:
    """Expose the source's payload as a throwaway startup-load checkpoint."""
    with tempfile.TemporaryDirectory(prefix=f"fixed-startup-{source.case_id}-") as directory:
        source.write_checkpoint(directory)
        yield directory
