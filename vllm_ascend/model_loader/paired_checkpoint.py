# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from collections.abc import Iterable, Iterator
from contextlib import ExitStack, contextmanager
from copy import copy

import torch
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.model_executor.model_loader.base_loader import BaseModelLoader


def _text_weight_name(name: str) -> str:
    # The GLM multimodal wrapper and EAGLE checkpoints use different text prefixes.
    while name.startswith(("model.", "language_model.")):
        name = name.split(".", 1)[1]
    return name


def _shared_checkpoint_names(model: torch.nn.Module, shared: set[torch.nn.Parameter]) -> dict[str, torch.nn.Parameter]:
    names = {
        _text_weight_name(name): param
        for name, param in model.named_parameters(remove_duplicate=False)
        if param in shared
    }
    # GLM MTP can export its local embedding under the predictor layer.
    predictor = getattr(model, "model", None)
    start = getattr(predictor, "mtp_start_layer_idx", None)
    embedding = names.get("embed_tokens.weight")
    if start is not None and embedding is not None:
        for layer in range(start, start + predictor.num_mtp_layers):
            names[f"layers.{layer}.embed_tokens.weight"] = embedding
    return names


def _checkpoint_weights(
    config: VllmConfig, model: torch.nn.Module, path: str | None
) -> Iterator[tuple[str, torch.Tensor]]:
    # Use the same loader and source resolution as the actual checkpoint reload.
    from vllm.model_executor.model_loader.reload.inplace import _get_reload_loader

    config = copy(config)
    model_config = config.model_config = copy(config.model_config)
    if path is not None:
        model_config.model = path
        model_config.model_weights = ""
        model_config.revision = None
    with set_current_vllm_config(config):
        loader = _get_reload_loader(model, config.load_config)
        if type(loader).reload_model is not BaseModelLoader.reload_model:
            raise ValueError("Paired reload with shared parameters requires a checkpoint-streaming loader")
        yield from loader.get_all_weights(model_config, model)


def _read_shared_weights(
    model: torch.nn.Module,
    names: dict[str, torch.nn.Parameter],
    weights: Iterable[tuple[str, torch.Tensor]],
) -> tuple[dict[torch.nn.Parameter, torch.Tensor], set[str]]:
    tensors: dict[torch.nn.Parameter, torch.Tensor] = {}
    checkpoint_names: set[str] = set()
    mapper = getattr(model, "hf_to_vllm_mapper", None)
    for name, tensor in weights:
        mapped = mapper.apply_list([name]) if mapper is not None else [name]
        param = names.get(_text_weight_name(mapped[0])) if mapped else None
        if param is None:
            continue
        previous = tensors.setdefault(param, tensor)
        if previous is not tensor and not torch.equal(previous, tensor):
            raise ValueError(f"Checkpoint contains conflicting values for shared parameter {name!r}")
        checkpoint_names.add(name)
    return tensors, checkpoint_names


def prepare_shared_draft_weights(
    target_config: VllmConfig,
    target: torch.nn.Module,
    target_weights: Iterable[tuple[str, torch.Tensor]] | None,
    target_path: str | None,
    draft_config: VllmConfig,
    draft: torch.nn.Module,
    draft_path: str,
) -> Iterator[tuple[str, torch.Tensor]] | None:
    """Check aliased parameters before either load and omit their draft writes."""
    shared = set(target.parameters()) & set(draft.parameters())
    if not shared:
        return None

    draft_tensors, draft_keys = _read_shared_weights(
        draft, _shared_checkpoint_names(draft, shared), _checkpoint_weights(draft_config, draft, draft_path)
    )
    if draft_keys:
        if target_weights is None:
            target_weights = _checkpoint_weights(target_config, target, target_path)
        elif iter(target_weights) is target_weights:
            raise ValueError(
                "Paired reload with shared parameters requires a target checkpoint path or reusable iterator"
            )
        target_tensors, _ = _read_shared_weights(target, _shared_checkpoint_names(target, shared), target_weights)
        for name, param in draft.named_parameters(remove_duplicate=False):
            if param in draft_tensors and (
                param not in target_tensors or not torch.equal(target_tensors[param], draft_tensors[param])
            ):
                raise ValueError(
                    f"Target and draft checkpoints disagree on shared parameter {name!r}. "
                    "Reload would require splitting its existing alias."
                )

    draft_config.model_config.model = draft_path
    draft_config.model_config.model_weights = ""
    draft_config.model_config.revision = None
    shared_draft_names = [name for name, param in draft.named_parameters(remove_duplicate=False) if param in shared]

    def draft_weights() -> Iterator[tuple[str, torch.Tensor]]:
        # The older verified main direct loader counts the names loaded at cold start.
        # These names are supplied by the target load in this same joint update.
        from vllm.model_executor.model_loader.reload.direct import mark_loaded

        for name in shared_draft_names:
            mark_loaded(draft, name)
        for name, weight in _checkpoint_weights(draft_config, draft, None):
            if name not in draft_keys:
                yield name, weight

    return draft_weights()


@contextmanager
def keep_target_owned_weights(target: torch.nn.Module, draft: torch.nn.Module) -> Iterator[None]:
    """Avoid reinitializing shared layers and reject unexpected draft writes."""
    missing = object()

    def restore_attribute(obj, name, previous):
        if previous is missing:
            delattr(obj, name)
        else:
            setattr(obj, name, previous)

    def refuse_write(*args, **kwargs):
        raise ValueError("Draft checkpoint attempted to write a target-owned shared parameter")

    with ExitStack() as restore:
        for layer in set(target.modules()) & set(draft.modules()):
            restore.callback(
                restore_attribute, layer, "_skip_layerwise_reload", getattr(layer, "_skip_layerwise_reload", missing)
            )
            layer._skip_layerwise_reload = True
        for param in set(target.parameters()) & set(draft.parameters()):
            restore.callback(restore_attribute, param, "weight_loader", getattr(param, "weight_loader", missing))
            param.weight_loader = refuse_write
        yield
