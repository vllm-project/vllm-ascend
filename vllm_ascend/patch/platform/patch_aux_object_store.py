#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
#
"""Shared-object delivery for auxiliary outputs (routed experts).

This is the Ascend port of the upstream vLLM object-store delivery
(vllm-project/vllm#57968) for the vLLM release shipped with the Ascend images.
vLLM 0.34 already owns the block-keyed row store and the scheduler/worker
connectors; this patch adds the external object plane:

* the output worker writes each complete routed-experts block to
  ``<VLLM_ASCEND_AUX_OBJECT_STORE>/<prefix>/objects/<key>.safetensors``, and
* the scheduler connector writes a per-request manifest
  ``<...>/manifests/<request_id>.json`` listing ``[key, start, end]`` once the
  request finishes, so a trainer can read the rows from the store.

Enable with ``VLLM_ASCEND_AUX_OBJECT_STORE`` (and optionally
``VLLM_ASCEND_AUX_OBJECT_PREFIX``); disabled otherwise.  The inline path is
unchanged, so both outputs can be compared in one run.
"""

from __future__ import annotations

import functools
import time
from typing import Any

from vllm_ascend.aux_output.config import AuxObjectStoreConfig
from vllm_ascend.aux_output.object_store import FileSystemAuxObjectStore
from vllm_ascend.logger import init_logger_ascend

logger = init_logger_ascend(__name__)

_PATCH_FLAG = "_vllm_ascend_aux_object_store_patched"


def _config() -> AuxObjectStoreConfig | None:
    try:
        return AuxObjectStoreConfig.from_env()
    except ValueError as exc:
        logger.warning("Ignoring shared-object auxiliary outputs: %s", exc)
        return None


def _write_blocks(connector: Any, batches: Any, config: AuxObjectStoreConfig) -> None:
    """Write every complete block of the step to the external store."""
    buffer = getattr(connector, "_buffer", None)
    if buffer is None:
        return
    block_size = buffer.block_size
    store = FileSystemAuxObjectStore(config.base)
    for state, completed in batches:
        keys = state.aux_output_keys
        if not keys:
            continue
        keyed_end = len(keys) * block_size
        for start, rows in state.pending_blocks + completed:
            if start < 0 or start >= keyed_end or len(rows) != block_size:
                continue
            index = start // block_size
            if index >= len(keys):
                continue
            try:
                store.put(
                    keys[index],
                    {"routed_experts": rows},
                    {
                        "field": "routed_experts",
                        "start": str(start),
                        "block_size": str(block_size),
                    },
                )
            except OSError as exc:
                logger.warning("Failed to write auxiliary-output object %s: %s", keys[index], exc)


def _write_manifest(connector: Any, request: Any) -> None:
    config = _config()
    if config is None:
        return
    block_hashes = list(getattr(request, "block_hashes", None) or [])
    block_size = connector._hash_block_size
    num_hashes = min(len(block_hashes), request.num_computed_tokens // block_size)
    from vllm.distributed.aux_output_connector.routed_experts import (
        routed_experts_keys,
    )

    keys = routed_experts_keys(block_hashes[:num_hashes], str(connector._generation))
    manifest: dict[str, Any] = {
        "request_id": request.request_id,
        "block_size": block_size,
        "generation": connector._generation,
        "num_tokens": request.num_tokens,
        "num_computed_tokens": request.num_computed_tokens,
        "objects": [[key, index * block_size, (index + 1) * block_size] for index, key in enumerate(keys)],
    }
    try:
        FileSystemAuxObjectStore(config.base).put_manifest(manifest)
    except OSError as exc:
        logger.warning(
            "Failed to write auxiliary-output manifest for %s: %s",
            request.request_id,
            exc,
        )


def _patch_worker() -> None:
    try:
        from vllm.distributed.aux_output_connector.worker import (
            AuxOutputWorkerConnector,
        )
    except ImportError:
        return
    original = getattr(AuxOutputWorkerConnector, "_publish_blocks", None)
    if original is None or getattr(original, _PATCH_FLAG, False):
        return

    @functools.wraps(original)
    def _publish_blocks(self, batches, retain_keys=(), release_keys=()):
        config = _config()
        if config is not None:
            try:
                _write_blocks(self, batches, config)
            except Exception:  # never fail a step for an optional output
                logger.warning("Failed to write auxiliary-output objects", exc_info=True)
        return original(self, batches, retain_keys, release_keys)

    setattr(_publish_blocks, _PATCH_FLAG, True)
    AuxOutputWorkerConnector._publish_blocks = _publish_blocks


def _patch_scheduler() -> None:
    try:
        from vllm.distributed.aux_output_connector.connector import (
            AuxOutputSchedulerConnector,
        )
    except ImportError:
        return
    original = getattr(AuxOutputSchedulerConnector, "request_finished", None)
    if original is None or getattr(original, _PATCH_FLAG, False):
        return

    @functools.wraps(original)
    def request_finished(self, request):
        result = original(self, request)
        try:
            _write_manifest(self, request)
        except Exception:  # never fail a request for an optional output
            logger.warning(
                "Failed to write auxiliary-output manifest for %s",
                getattr(request, "request_id", "?"),
                exc_info=True,
            )
        return result

    setattr(request_finished, _PATCH_FLAG, True)
    AuxOutputSchedulerConnector.request_finished = request_finished


def _patch_frontend() -> None:
    """Expose the manifest listing on offline `RequestOutput.aux_objects`."""
    try:
        from vllm.entrypoints.llm import LLM
    except ImportError:
        return
    original = getattr(LLM, "generate", None)
    if original is None or getattr(original, _PATCH_FLAG, False):
        return

    @functools.wraps(original)
    def generate(self, *args, **kwargs):
        outputs = original(self, *args, **kwargs)
        config = _config()
        if config is None:
            return outputs
        store = FileSystemAuxObjectStore(config.base)
        for output in outputs:
            manifest = None
            # The scheduler writes the manifest in the same step that emits the
            # final output; poll briefly for a cross-process frontend.
            for _ in range(20):
                try:
                    manifest = store.get_manifest(output.request_id)
                except Exception:
                    manifest = None
                if manifest is not None:
                    break
                time.sleep(0.1)
            if manifest is not None:
                output.aux_objects = manifest["objects"]
        return outputs

    setattr(generate, _PATCH_FLAG, True)
    LLM.generate = generate


def _patch_generate_route() -> None:
    """Add the object listing to `/inference/v1/generate` responses.

    The image does not build the Rust frontend, so the equivalent of upstream
    #73040 is applied to the Python token-in/token-out route: non-streaming
    responses (and the final streaming chunk) of an engine with a store carry
    the request's `[key, start, end]` listing as `aux_objects`.
    """
    try:
        from vllm.entrypoints.scale_out.token_in_token_out.protocol import (
            GenerateResponseBase,
        )
    except ImportError:
        return
    original = getattr(GenerateResponseBase, "model_dump", None)
    if original is None or getattr(original, _PATCH_FLAG, False):
        return

    @functools.wraps(original)
    def model_dump(self, *args, **kwargs):
        data = original(self, *args, **kwargs)
        config = _config()
        if config is None:
            return data
        choices = data.get("choices") or []
        if choices and all(choice.get("finish_reason") is None for choice in choices):
            return data
        store = FileSystemAuxObjectStore(config.base)
        manifest = None
        for _ in range(10):
            try:
                manifest = store.get_manifest(self.request_id)
            except Exception:
                manifest = None
            if manifest is not None:
                break
            time.sleep(0.05)
        if manifest is not None:
            data["aux_objects"] = manifest["objects"]
        return data

    setattr(model_dump, _PATCH_FLAG, True)
    GenerateResponseBase.model_dump = model_dump


def install() -> None:
    _patch_worker()
    _patch_scheduler()
    _patch_frontend()
    _patch_generate_route()


install()
