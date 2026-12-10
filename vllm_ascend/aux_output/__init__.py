#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
#
"""Shared-object delivery for auxiliary outputs on Ascend.

This package ports the upstream vLLM design of delivering routed experts (and
future auxiliary outputs) through an external, immutable object store instead
of returning every row inline in the response.  The vLLM release shipped with
the Ascend images (0.34.0) already owns the block-keyed row store and the
worker/scheduler connectors; this package adds the object-store data plane on
top of them:

* the output worker writes every complete routed-experts block to
  ``<store>/objects/<key>.safetensors`` (first write wins), and
* the scheduler connector writes a per-request manifest listing the object
  keys of the request once it finishes, so consumers can read the rows from
  the store by key.

The feature is enabled per engine with two environment variables:

``VLLM_ASCEND_AUX_OBJECT_STORE``
    Directory of the shared filesystem store.  A new directory must be used
    for every engine start (objects are write-once).
``VLLM_ASCEND_AUX_OBJECT_PREFIX``
    Optional sub-directory below ``VLLM_ASCEND_AUX_OBJECT_STORE``, one per
    run/deployment (default: ``aux``).
"""

from vllm_ascend.aux_output.object_store import (
    AuxObjectStoreError,
    AuxSampleReleaser,
    FileSystemAuxObjectStore,
    read_aux_manifest,
    read_aux_rows,
)

__all__ = [
    "AuxObjectStoreError",
    "AuxSampleReleaser",
    "FileSystemAuxObjectStore",
    "read_aux_manifest",
    "read_aux_rows",
]
