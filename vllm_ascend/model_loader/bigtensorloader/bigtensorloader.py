# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import collections
import contextlib
import dataclasses
import gc
import hashlib
import itertools
import json
import mmap
import os
import tempfile
import threading
import time
from typing import Any

import torch
import torch.nn as nn
import torch_npu
from vllm.config import LoadConfig, ModelConfig, VllmConfig, get_current_vllm_config_or_none
from vllm.logger import logger
from vllm.model_executor.model_loader import register_model_loader
from vllm.model_executor.model_loader.utils import initialize_model, process_weights_after_loading
from vllm.utils.torch_utils import set_default_torch_dtype

from vllm_ascend.model_loader.weight_state import decode_path_key, iter_module_weight_states
from vllm_ascend.models.host_offload import HostOffloadOwner, track_host_offload_owners
from vllm_ascend.quantization.nz import bf16_nz, fp4_packed_nz, mxfp8_nz
from vllm_ascend.utils import is_internal_npu_format

from .bigtensordefaultloader import BigTensorDefaultLoader
from .config import BigTensorConfig, unknown_extra_config_keys

# torch_npu exposes the ACL ND format as the raw id 2 and Fractal NZ as 29
# (there are no stable named symbols to import). Manifest "format" entries
# and npu_format_cast calls go through these constants.
ACL_FORMAT_FRACTAL_ND = 2
ACL_FORMAT_FRACTAL_NZ = 29
# Upper bound for the dynamically sized bulk H2D chunk. The size used to be
# derived from free NPU memory alone, which produced single aclrtMemcpy calls
# of tens of GB; the driver fails those with an internal error. 1GiB keeps a
# single transfer well inside driver limits while still amortizing per-tensor
# overhead. An explicit bulk_chunk_mb still overrides this.
_BULK_CHUNK_MAX_BYTES = 1 << 30
# npu_format_cast reports a C0=16 tiling instead of plain NZ when it was given
# customize_dtype/input_dtype. Rebuilding such a weight from ND needs the same
# parameters; the manifest's dtype selects which recipe (see quantization/nz.py).
ACL_FORMAT_FRACTAL_NZ_C0_16 = 50
# Host bytes allowed to queue up between the serializer (D2H) and the disk
# writer. Serialization used to accumulate the whole blob in host memory, so a
# 47GB model needed 47GB of free RAM on top of the weights. The write still
# overlaps the D2H copies, so startup is not slowed down by disk latency.
_SNAPSHOT_BUFFER_BYTES = 512 << 20
# Blobs superseded by a newer manifest are deleted once they are this old, so
# a reader that picked up the previous manifest just before it was replaced
# still finds its blob.
_STALE_SNAPSHOT_SECONDS = 600


def _owns_host_offload(module: nn.Module) -> bool:
    """``HostOffloadOwner`` protocol (models/host_offload.py): the module owns host-offloaded memory."""
    return callable(getattr(module, "close_host_offload", None))


def _is_host_offloaded_param(name: str, tensor: torch.Tensor, modules_by_name: dict[str, nn.Module]) -> bool:
    """A CPU param of a host-offload owner aliases its host memory (e.g. the
    Engram dp-shared tables): the owning subsystem streams it from the
    checkpoint on every start, so the snapshot neither persists it (206GiB
    per rank for DSV4.1 on A5, 8x that on a shared path) nor requires it
    for coverage. Tables kept on the device are ordinary weights."""
    if tensor.device.type != "cpu":
        return False
    owner = modules_by_name.get(name.rpartition(".")[0])
    return owner is not None and _owns_host_offload(owner)


# Files that carry a checkpoint's weights. Their size and modification time
# identify a revision of a local checkpoint in the snapshot fingerprint.
_WEIGHT_FILE_SUFFIXES = (".safetensors", ".bin", ".pt", ".pth", ".index.json")


def _checkpoint_revision(model_config: ModelConfig) -> str | None:
    """Identify the weights a snapshot was built from.

    Two revisions of one model repository share architecture, dtype and
    loader role, so no config field tells them apart; without this key a
    snapshot saved from revision A would be restored for revision B. A local
    checkpoint is identified by the size and modification time of its weight
    files, a Hub repository by the commit its config was resolved to.
    ``None`` means the revision could not be determined.
    """
    model = model_config.model
    try:
        if os.path.isdir(model):
            names = sorted(name for name in os.listdir(model) if name.endswith(_WEIGHT_FILE_SUFFIXES))
            entries = []
            for name in names:
                weight_stat = os.stat(os.path.join(model, name))
                entries.append((name, weight_stat.st_size, weight_stat.st_mtime_ns))
        elif os.path.isfile(model):
            weight_stat = os.stat(model)
            entries = [(os.path.basename(model), weight_stat.st_size, weight_stat.st_mtime_ns)]
        else:
            commit = getattr(getattr(model_config, "hf_config", None), "_commit_hash", None)
            return commit or getattr(model_config, "revision", None)
    except OSError:
        logger.warning(
            "bigtensorloader: could not read checkpoint %r; its snapshots are not separated by revision", model
        )
        return None
    return hashlib.sha256(json.dumps(entries).encode("utf-8")).hexdigest()


class _SnapshotBlobWriter:
    """Bounded hand-off between weight serialization and the background writer.

    The producer (``save_snapshot``, which does the D2H copies) appends chunks;
    a daemon thread drains them into the snapshot file. The producer blocks once
    ``_SNAPSHOT_BUFFER_BYTES`` are waiting, keeping host memory bounded no matter
    how large the model is, while the disk write runs in parallel instead of
    after the serialization.
    """

    def __init__(self, write_blob, publish) -> None:
        # write_blob(chunks) streams the blob and returns its temporary path;
        # publish(tmp_path, manifest) renames the blob and writes the manifest.
        # Both raise on failure so the producer can fail fast (a read-only
        # checkpoint path then costs no gigabytes of needless D2H copies).
        self._write_blob = write_blob
        self._publish = publish
        self._cv = threading.Condition()
        self._chunks: collections.deque[bytes] = collections.deque()
        self._pending = 0
        self._closed = False
        self._error: BaseException | None = None
        self._digest = hashlib.sha256()
        self._manifest: dict | None = None
        self._thread = threading.Thread(target=self._run, name="snapshot-write", daemon=True)
        self._thread.start()

    # ---- producer side ----
    def append(self, raw: bytes) -> None:
        with self._cv:
            while self._pending and self._pending + len(raw) > _SNAPSHOT_BUFFER_BYTES:
                if self._error is not None:
                    raise RuntimeError(f"snapshot: disk writer stopped: {self._error}") from self._error
                self._cv.wait()
            if self._error is not None:
                raise RuntimeError(f"snapshot: disk writer stopped: {self._error}") from self._error
            self._chunks.append(raw)
            self._pending += len(raw)
            self._digest.update(raw)
            self._cv.notify_all()

    def hexdigest(self) -> str:
        return self._digest.hexdigest()

    def finish(self, manifest: dict) -> None:
        with self._cv:
            self._manifest = manifest
            self._closed = True
            self._cv.notify_all()

    def abort(self, reason: str = "serialization failed") -> None:
        with self._cv:
            self._closed = True
            if self._error is None:
                self._error = RuntimeError(reason)
            self._chunks.clear()
            self._pending = 0
            self._cv.notify_all()

    def wait(self) -> None:
        """Block until the writer has published (or given up). Sync helper only."""
        self._thread.join()

    # ---- writer side ----
    def _iter_chunks(self):
        while True:
            with self._cv:
                while not self._chunks and not self._closed:
                    self._cv.wait()
                if not self._chunks:
                    return
                raw = self._chunks.popleft()
                self._pending -= len(raw)
                self._cv.notify_all()
            yield raw

    def _run(self) -> None:
        tmp_blob = None
        try:
            tmp_blob = self._write_blob(self._iter_chunks())
            with self._cv:
                while self._manifest is None and not self._closed:
                    self._cv.wait()
                manifest = self._manifest
            if manifest is None:
                return  # aborted: leave no partial snapshot behind
            self._publish(tmp_blob, manifest)
            tmp_blob = None
        except Exception as exc:  # surfaced to the producer through _error
            with self._cv:
                if self._error is None:
                    self._error = exc
                self._chunks.clear()
                self._pending = 0
                self._cv.notify_all()
            logger.exception(
                "snapshot background disk write FAILED; the loaded model is unaffected. "
                "Next startup uses a valid existing snapshot or falls back to fresh load+process. "
                "Tip: check disk space (df -h), write permissions, and inode limits on the checkpoint path."
            )
        finally:
            if tmp_blob is not None:
                try:
                    os.remove(tmp_blob)
                except FileNotFoundError:
                    pass
                except OSError:
                    logger.warning("snapshot writer: failed to clean temporary file %s", tmp_blob)


@register_model_loader("bigtensorloader")
class BigTensorLoader(BigTensorDefaultLoader):
    def __init__(self, load_config: LoadConfig):
        super().__init__(load_config)
        self._config = BigTensorConfig.from_extra_config(load_config.model_loader_extra_config)
        unknown_keys = unknown_extra_config_keys(load_config.model_loader_extra_config)
        if unknown_keys:
            logger.warning(
                "bigtensorloader ignored unknown model_loader_extra_config keys: %s; check the spelling.",
                ", ".join(unknown_keys),
            )
        logger.debug(
            "Initializing bigtensorloader with config: fast_restore=%s, checkpoint_path=%s, "
            "verify=%s, bulk_h2d=%s, bulk_chunk_mb=%s",
            self._config.fast_restore,
            self._config.checkpoint_path,
            self._config.verify,
            self._config.bulk_h2d,
            self._config.bulk_chunk_mb,
        )

    # Manifest schema this loader writes and restores. v3 adds: container
    # capture (module/attr/path chains + container defs), alias dedup
    # (alias_of) so tied weights persist once, and per-tensor spot hashes
    # for small tensors. v4 adds: parameter lifecycle metadata (same_param,
    # retired, runtime_name) and keeps empty parameters (data_ptr() == 0)
    # distinct so pre-change snapshots that dropped renamed/consumed params
    # are invalidated. Older snapshots are rejected and regenerated.
    _SCHEMA_VERSION = 4

    # Tensors up to this size get a per-tensor sha256 in the manifest, checked
    # on restore even in "size" verify mode. Small tensors are exactly the
    # scale/bias weights whose silent corruption is hardest to notice.
    _SPOT_HASH_MAX_BYTES = 4 * 1024 * 1024

    # dtype string <-> torch.dtype mapping
    _DTYPE_MAP: dict[str, torch.dtype] = {
        "F32": torch.float32,
        "F64": torch.float64,
        "F16": torch.float16,
        "BF16": torch.bfloat16,
        "I8": torch.int8,
        "I16": torch.int16,
        "I32": torch.int32,
        "I64": torch.int64,
        "U8": torch.uint8,
        "BOOL": torch.bool,
        "F8_E4M3": torch.float8_e4m3fn,
        "F8_E5M2": torch.float8_e5m2,
        "F8_E8M0": torch.float8_e8m0fnu,  # MXFP8 block-scale dtype
    }

    _DTYPE_KEY: dict[torch.dtype, str] = {
        torch.float32: "F32",
        torch.float64: "F64",
        torch.float16: "F16",
        torch.bfloat16: "BF16",
        torch.int8: "I8",
        torch.int16: "I16",
        torch.int32: "I32",
        torch.int64: "I64",
        torch.uint8: "U8",
        torch.bool: "BOOL",
        torch.float8_e4m3fn: "F8_E4M3",
        torch.float8_e5m2: "F8_E5M2",
        torch.float8_e8m0fnu: "F8_E8M0",
    }

    @staticmethod
    def _nz_cast_kwargs(fmt: int, dtype: torch.dtype | None) -> dict:
        """``npu_format_cast`` parameters that rebuild ``fmt`` from a plain ND tensor.

        The manifest already records the format and dtype of every weight, so
        restore can repeat the cast the quant method performed without storing
        anything extra. Only C0 variants carry non-default parameters, and the
        storage dtype picks the recipe.
        """
        if fmt in (0, ACL_FORMAT_FRACTAL_ND, ACL_FORMAT_FRACTAL_NZ):
            return {}
        if fmt == ACL_FORMAT_FRACTAL_NZ_C0_16:
            if dtype == torch.bfloat16:
                return bf16_nz().cast_kwargs()
            if dtype == torch.float8_e4m3fn:
                return mxfp8_nz().cast_kwargs()
            if dtype in (torch.int8, torch.uint8):
                return fp4_packed_nz().cast_kwargs()
        raise RuntimeError(
            f"snapshot: NZ format {fmt} for dtype {dtype} has no known ND->NZ cast; the snapshot cannot be rebuilt."
        )

    @classmethod
    def _restore_saved_format(cls, tensor: torch.Tensor, entry: dict) -> torch.Tensor:
        fmt = int(entry.get("format", 0))
        if fmt in (0, ACL_FORMAT_FRACTAL_ND):
            return tensor
        storage_dtype = getattr(torch, entry.get("save_dtype", entry["dtype"]), None)
        restored = torch_npu.npu_format_cast(
            tensor,
            ACL_FORMAT_FRACTAL_NZ,
            **cls._nz_cast_kwargs(fmt, storage_dtype),
        )
        # Plain NZ is left unverified for compatibility with the previously
        # released path; C0 variants must come back in the exact layout, or the
        # operator would read garbage.
        if fmt != ACL_FORMAT_FRACTAL_NZ and int(torch_npu.get_npu_format(restored)) != fmt:
            raise RuntimeError(
                f"snapshot: restore rebuilt NZ format {int(torch_npu.get_npu_format(restored))} "
                f"but the manifest recorded {fmt}."
            )
        return restored

    @staticmethod
    def _fingerprint(vllm_config: VllmConfig, model_config: ModelConfig) -> dict:
        """Config fingerprint to reject snapshot/model config mismatch."""
        pc = vllm_config.parallel_config
        additional_config = getattr(vllm_config, "additional_config", {}) or {}
        weight_nz_mode = additional_config.get("weight_nz_mode", 1)
        hf_config = getattr(model_config, "hf_text_config", None)
        if hf_config is None:
            hf_config = getattr(model_config, "hf_config", None)
        architectures = getattr(hf_config, "architectures", None)
        if isinstance(architectures, tuple):
            architectures = list(architectures)
        kv_transfer_config = getattr(vllm_config, "kv_transfer_config", None)
        kv_role = getattr(kv_transfer_config, "kv_role", None)
        if kv_role is None:
            is_kv_producer = bool(getattr(kv_transfer_config, "is_kv_producer", False))
            is_kv_consumer = bool(getattr(kv_transfer_config, "is_kv_consumer", False))
            if is_kv_producer and is_kv_consumer:
                kv_role = "kv_both"
            elif is_kv_producer:
                kv_role = "kv_producer"
            elif is_kv_consumer:
                kv_role = "kv_consumer"
        return {
            "model": model_config.model,
            "dtype": str(model_config.dtype).replace("torch.", ""),
            "quantization": model_config.quantization,
            "tp": pc.tensor_parallel_size,
            "pp": pc.pipeline_parallel_size,
            "dp": getattr(pc, "data_parallel_size", 1),
            "ep": pc.enable_expert_parallel,
            # Context parallelism changes how post-processed weights are
            # sharded and switched, so a snapshot taken under one layout is
            # unusable under another.
            "pcp": getattr(pc, "prefill_context_parallel_size", 1),
            "dcp": getattr(pc, "decode_context_parallel_size", 1),
            "world_size": torch.distributed.get_world_size(),
            "weight_nz_mode": weight_nz_mode,
            # P/D and target/draft loaders may share one rank and checkpoint
            # root while producing different post-process weights. Keep their
            # snapshots in separate namespaces even when model paths match.
            "kv_role": str(kv_role) if kv_role is not None else None,
            "model_role": "draft" if getattr(model_config, "runner_type", None) == "draft" else "target",
            "model_type": getattr(hf_config, "model_type", None),
            "architectures": architectures,
            "num_hidden_layers": getattr(hf_config, "num_hidden_layers", None),
            "num_nextn_predict_layers": getattr(hf_config, "num_nextn_predict_layers", None),
            # Two revisions of one model share every field above.
            "checkpoint_revision": _checkpoint_revision(model_config),
        }

    def _resolve_param(
        self, name: str, param_dict: dict, name_to_module: dict, target_device: torch.device, dtype_str: str
    ):
        """Resolve or dynamically register a parameter for a snapshot entry."""
        param = param_dict.get(name)
        if param is not None:
            return param
        module_name, _, local_weight_name = name.rpartition(".")
        if not local_weight_name:
            raise RuntimeError(
                f"snapshot resolve: snapshot entry {name!r} has no module prefix "
                f"(expected 'module.weight' form); the snapshot is stale or "
                f"corrupt -- re-run convert."
            )
        layer = name_to_module.get(module_name)
        if layer is None:
            return None
        dtype = self._DTYPE_MAP.get(dtype_str, torch.float32)
        if hasattr(layer, local_weight_name):
            return getattr(layer, local_weight_name)
        # Attribute is missing -> register a placeholder.
        # requires_grad=False: non-float dtypes crash on default True.
        placeholder = nn.Parameter(torch.empty(0, dtype=dtype, device=target_device), requires_grad=False)
        layer.register_parameter(local_weight_name, placeholder)
        logger.debug("snapshot resolve: registered placeholder param %r on module %r", name, module_name)
        return placeholder

    def _snapshot_paths(self, fingerprint: dict | None = None) -> tuple:
        rank = torch.distributed.get_rank()
        path = self._config.checkpoint_path
        if not path:
            raise RuntimeError(
                "bigtensorloader: snapshot paths requested but checkpoint_path is not "
                "configured; set it via --model-loader-extra-config "
                '\'{"checkpoint_path": "/path/to/snapshot_dir"}\' when enabling '
                "fast_restore."
            )
        if os.path.exists(path) and not os.path.isdir(path):
            raise RuntimeError(
                f"checkpoint_path={path!r} is not a directory; "
                f"bigtensorloader needs a writable directory to store "
                f"snapshot files. Point it to a directory instead."
            )
        path = path.rstrip("/")
        if fingerprint is not None:
            descriptor = json.dumps(fingerprint, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
            namespace = hashlib.sha256(descriptor.encode("utf-8")).hexdigest()
            path = os.path.join(path, namespace)
        # The blob name is only the fixed legacy name; new blobs are named
        # after their content by _publish_snapshot.
        return os.path.join(path, f"{rank}.json"), os.path.join(path, f"{rank}.snapshot")

    def _all_ranks_have_snapshot(self, fingerprint: dict | None, target_device: torch.device) -> bool:
        """Restore must be a group-wide decision.

        Every rank of the engine must take the same load path: mixing restored
        (already-processed) weights on some ranks with freshly loaded and
        reprocessed weights on others desynchronizes collective ops -- for
        example PCP weight-switch all-gathers fail with an OpType mismatch
        (HCCL EI0005) when dtypes or shapes differ across ranks. A rank whose
        snapshot is missing or unreadable therefore forces the whole group
        onto the fresh path.
        """
        local = self._has_snapshot(fingerprint)
        agreed = self._group_agrees(local, target_device)
        if local and not agreed:
            logger.warning(
                "bigtensorloader: another rank of this engine has no usable snapshot; "
                "every rank falls back to a fresh load + process so the group stays "
                "consistent"
            )
        return agreed

    @staticmethod
    def _group_agrees(local_ok: bool, target_device: torch.device) -> bool:
        """True only when every rank of the engine reports ``local_ok``.

        Startup only: reading the flag back synchronizes the device once.
        """
        if not (torch.distributed.is_available() and torch.distributed.is_initialized()):
            return local_ok
        # The flag must live where the backend can reach it: a gloo group
        # all-reduces on CPU, hccl and nccl on the accelerator.
        backend = torch.distributed.get_backend()
        device = torch.device("cpu") if "gloo" in backend else target_device
        flag = torch.tensor(1 if local_ok else 0, dtype=torch.int32, device=device)
        torch.distributed.all_reduce(flag, op=torch.distributed.ReduceOp.MIN)
        return bool(flag.item())

    def _all_ranks_restored(self, restored: bool, target_device: torch.device) -> bool:
        """Second half of the group-wide decision: agree on the restore result.

        The existence check above cannot see a snapshot that is present but
        fails validation or restore. A rank that did restore must not return
        while a peer falls back to the fresh path: the collectives there (for
        example the PCP weight-switch all-gathers) would run without the
        restored ranks. Any failure therefore moves the whole group to the
        fresh path.
        """
        agreed = self._group_agrees(restored, target_device)
        if restored and not agreed:
            logger.warning(
                "bigtensorloader: another rank of this engine failed to restore its snapshot; "
                "every rank falls back to a fresh load + process so the group stays consistent"
            )
        return agreed

    def _has_snapshot(self, fingerprint: dict | None = None) -> bool:
        if not self._config.checkpoint_path:
            return False
        manifest_path, _ = self._snapshot_paths(fingerprint)
        try:
            with open(manifest_path) as f:
                manifest = json.load(f)
            return (
                isinstance(manifest, dict)
                # A manifest that dropped unencodable slots is not restorable;
                # its keys are served by a fresh load instead.
                and not manifest.get("unencodable_slots")
                and os.path.exists(self._snapshot_blob_path(manifest_path, manifest))
            )
        except (OSError, ValueError, TypeError, RuntimeError):
            # No manifest, or one that is unreadable, not JSON, or names a
            # blob that is not a plain file name in its own directory. A rank
            # with such a snapshot still joins the group-wide decision below
            # instead of exiting before the collective.
            return False

    @staticmethod
    def _snapshot_blob_path(manifest_path: str, manifest: dict) -> str:
        """Path of the blob a manifest describes.

        Blob files are named after their content; manifests written before that
        name the fixed ``<rank>.snapshot`` file.
        """
        stem = os.path.basename(manifest_path)[: -len(".json")]
        name = manifest.get("blob") or f"{stem}.snapshot"
        if not isinstance(name, str) or os.path.basename(name) != name:
            raise RuntimeError(
                f"snapshot restore: manifest {manifest_path} names blob {name!r}, "
                f"which is not a plain file name in its own directory; "
                f"the snapshot is invalid and will be regenerated from a fresh load."
            )
        return os.path.join(os.path.dirname(manifest_path), name)

    @staticmethod
    def _is_packed_nz(t: torch.Tensor) -> bool:
        """Check if t is a packed low-bit NZ weight (int8 NZ viewed as int32)."""
        return t.dtype == torch.int32 and is_internal_npu_format(t)

    @staticmethod
    def _is_npu_nz(t: torch.Tensor) -> bool:
        """True for every NPU internal layout, including NZ C0 variants."""
        return is_internal_npu_format(t)

    # Bound the permutation search: 3-D expert weights are the realistic case
    # (6 orders), 4-D MX scales are 24. Deeper tensors fall back to a plain
    # strided copy instead of scanning factorially.
    _MAX_PERMUTE_DIMS = 4

    @classmethod
    def _base_permutation(cls, t: torch.Tensor) -> tuple[int, ...] | None:
        """Dims whose permutation turns a non-contiguous view back into its base.

        Quant methods keep some expert weights as ``cast(...).transpose(-1, -2)``:
        a single swap for 2-D shapes, a full permutation for higher-rank ones
        such as ``(E, H, 2I) -> (E, 2I, H)``. Returns the order to apply to
        ``t`` so the result is contiguous, or None when the tensor is not a
        permutation of a contiguous base.
        """
        if t.dim() <= cls._MAX_PERMUTE_DIMS:
            identity = tuple(range(t.dim()))
            for perm in itertools.permutations(identity):
                if perm != identity and t.permute(perm).is_contiguous():
                    return perm
        return None

    @staticmethod
    def _invert_permutation(perm: tuple[int, ...]) -> tuple[int, ...]:
        inverse = [0] * len(perm)
        for index, dim in enumerate(perm):
            inverse[dim] = index
        return tuple(inverse)

    def _append_tensor(self, t: torch.Tensor, blob_parts: list, offset: int, name: str = "") -> tuple[dict, int]:
        """Serialize one tensor into blob_parts (16B-aligned), return entry + new offset."""
        fmt = int(torch_npu.get_npu_format(t)) if t.device.type == "npu" else 0
        logical_shape = list(t.shape)
        t = t.detach()
        transpose = None
        permute = None
        if not t.is_contiguous():
            # Two CANN limits make a strided operand unusable for the snapshot:
            #   1. aclnn rejects a NZ->ND format cast on a non-contiguous
            #      internal layout;
            #   2. torch_npu's strided D2H runs an aicpu Transpose kernel, which
            #      faults for float8_e8m0fnu (the MXFP8 block scales).
            # Both are avoided by taking the metadata-only permutation back to
            # the contiguous base, copying that, and re-applying the view after
            # restore. Falls through to the plain strided copy when the tensor
            # is not a permutation of a contiguous base (e.g. a slice).
            perm = self._base_permutation(t)
            if perm is None and self._is_npu_nz(t):
                raise RuntimeError(
                    f"snapshot: weight {name or '<unnamed>'}: NZ tensor of shape {tuple(t.shape)} "
                    f"stride {tuple(t.stride())} has a layout CANN cannot format-cast to ND, "
                    f"so it cannot be snapshotted."
                )
            if perm is not None:
                t = t.permute(perm)
                if t.dim() == 2:
                    # Legacy manifest key; a 2-D swap is its own inverse.
                    transpose = (0, 1)
                else:
                    permute = self._invert_permutation(perm)
        save_dtype = save_shape = None
        d2h = t
        if self._is_packed_nz(t):
            save_dtype = "int8"
            save_shape = list(t.view(torch.int8).shape)
            d2h = t.view(torch.int8)
        elif permute is not None:
            # Higher-rank view: the blob holds the permuted base, so the restore
            # needs its shape before the permutation is re-applied.
            save_shape = list(t.shape)
        # Refuse to write a layout the restore path cannot rebuild: a snapshot
        # that saves fine but cannot come back would fail every startup after.
        self._nz_cast_kwargs(fmt, torch.int8 if save_dtype is not None else t.dtype)
        # NZ internal-format tensors cannot take the direct D2H path:
        #   1. .contiguous() delegates to clone(), and CANN's
        #      NPUNativeFunctions::clone rejects internal formats outright.
        #   2. .to("cpu") runs an implicit NZ->ND cast, and aclnn rejects it for
        #      non-contiguous operands.
        # A standalone npu_format_cast(NZ -> ND) is the operator CANN exposes
        # for this, and it only accepts contiguous NZ operands -- which is why a
        # permuted view is taken back to its base first. After the cast the
        # layout is AFORMAT, so the host copy is plain. Restore is symmetric:
        # bytes -> ND -> npu_format_cast(ND -> NZ) -> re-apply the recorded view.
        if self._is_npu_nz(d2h):
            try:
                d2h = torch_npu.npu_format_cast(d2h, ACL_FORMAT_FRACTAL_ND)
            except Exception as exc:
                raise RuntimeError(
                    f"snapshot: weight {name or '<unnamed>'}: NZ->ND format cast failed "
                    f"(format={fmt} dtype={d2h.dtype} shape={tuple(d2h.shape)} "
                    f"stride={tuple(d2h.stride())}): {exc}"
                ) from exc
        # Copy to CPU first; then force contiguity on the host. The blob bytes
        # follow the (possibly permuted) contiguous layout, and restore's
        # .view(save_shape) + recorded view rebuilds the original strides.
        try:
            cpu_t = d2h.to("cpu")
        except Exception as exc:
            raise RuntimeError(
                f"snapshot: weight {name or '<unnamed>'}: D2H copy failed "
                f"(format={fmt} dtype={d2h.dtype} shape={tuple(d2h.shape)} "
                f"stride={tuple(d2h.stride())}): {exc}"
            ) from exc
        if not cpu_t.is_contiguous():
            cpu_t = cpu_t.contiguous()
        raw = cpu_t.reshape(-1).view(torch.uint8).numpy().tobytes()
        pad = (-offset) % 16  # 16B-align every tensor start (elem_size <= 8)
        if pad:
            blob_parts.append(b"\x00" * pad)
            offset += pad
        entry = {
            "dtype": str(t.dtype).replace("torch.", ""),
            "shape": logical_shape,
            "format": fmt,
            "offset": offset,
            "nbytes": len(raw),
        }
        if transpose is not None:
            entry["transpose"] = list(transpose)
        if permute is not None:
            entry["permute"] = list(permute)
        if save_dtype is not None:
            entry["save_dtype"] = save_dtype
            entry["save_shape"] = save_shape
        elif permute is not None:
            # Unpacked higher-rank view: the blob is the permuted base, so the
            # restore needs that shape before re-applying the permutation.
            entry["save_shape"] = save_shape
        if len(raw) <= self._SPOT_HASH_MAX_BYTES:
            # Content check for small tensors even in "size" verify mode;
            # cheap here because raw is already a contiguous host copy.
            entry["sha256"] = hashlib.sha256(raw).hexdigest()
        blob_parts.append(raw)
        return entry, offset + len(raw)

    def save_snapshot(
        self,
        model: nn.Module,
        fingerprint: dict | None = None,
        removed_params: list | None = None,
        scalar_attrs: dict | None = None,
        blob_parts=None,
    ):
        """Serialize post-process weights to blob_parts + manifest.

        D2H runs synchronously (before graph capture); disk write is async.
        ``blob_parts`` is a list by default (tests keep the whole blob) or a
        _SnapshotBlobWriter, which streams it to disk as tensors arrive so host
        memory stays bounded. Captures params/buffers, the full non-state_dict
        weight state (plain tensor attrs, containers, carrier objects -- via the
        shared weight_state walker also used by netloader/rfork), alias dedup for
        tied weights, null attrs, removed params, and scalar side effects.
        Model-agnostic: integrity is enforced by blob sha256 + per-tensor
        spot hashes + descriptor self-consistency + fingerprint.
        """
        rank = torch.distributed.get_rank()
        entries: dict[str, dict] = {}
        if blob_parts is None:
            blob_parts = []
        offset = 0
        # (data_ptr, dtype, shape, format) -> name of the primary entry.
        # Tied weights / re-referenced tensors are stored once and installed
        # as aliases at restore, so tying survives and the blob stays small.
        alias_primaries: dict[tuple, str] = {}
        # (module, attr, path) of every attr slot already stored.
        stored_slots: set[tuple] = set()
        n_aliases = 0
        # meta-device placeholders (e.g. engram host-shared tables: the param
        # carries shape metadata only while the bytes live in host shared
        # memory and are loaded by that subsystem). Snapshotting them would
        # persist uninitialized memory and restoring them would try to stage
        # the whole table on the NPU, so they are skipped entirely.
        skipped_meta_bytes = 0

        def dedup_key(t: torch.Tensor) -> tuple:
            fmt = int(torch_npu.get_npu_format(t)) if t.device.type == "npu" else 0
            # Stride is part of the identity: a transposed view of a square
            # weight shares ptr/dtype/shape/format with its base but holds
            # different values, so it must be stored as its own entry, not
            # installed as an alias of the base.
            return (t.data_ptr(), t.dtype, tuple(t.shape), fmt, tuple(t.stride()))

        # (1) params/buffers in state_dict
        # Track identical nn.Parameter objects separately from data_ptr() dedup:
        # independent empty tensors all report data_ptr() == 0 and must not collapse
        # into aliases, while move_parameter() aliases register the exact same
        # nn.Parameter object under multiple names (even if later emptied or sharing
        # storage with another parameter/buffer).
        param_obj_primaries: dict[int, str] = {}
        param_objects = dict(model.named_parameters(remove_duplicate=False))

        def _record_param_meta(target_entry: dict, p_obj: nn.Parameter) -> None:
            if getattr(p_obj, "retired", False):
                target_entry["retired"] = True
            runtime_name = getattr(p_obj, "runtime_name", None)
            if isinstance(runtime_name, str):
                target_entry["runtime_name"] = runtime_name

        modules_by_name = dict(model.named_modules())
        skipped_host_bytes = 0
        for name, t in model.state_dict().items():
            if t.device.type == "meta":
                skipped_meta_bytes += t.numel() * t.element_size()
                continue
            if _is_host_offloaded_param(name, t, modules_by_name):
                skipped_host_bytes += t.numel() * t.element_size()
                continue
            param_obj = param_objects.get(name)
            obj_primary = param_obj_primaries.get(id(param_obj)) if param_obj is not None else None
            key = dedup_key(t)
            if obj_primary is not None:
                entries[name] = {
                    "kind": "param",
                    "alias_of": obj_primary,
                    "same_param": True,
                    "dtype": str(t.dtype).replace("torch.", ""),
                    "shape": list(t.shape),
                    "format": key[3],
                    "nbytes": 0,
                }
                n_aliases += 1
                continue
            primary = alias_primaries.get(key) if t.numel() > 0 and key[0] != 0 else None
            if primary is not None:
                alias_entry: dict[str, Any] = {
                    "kind": "param",
                    "alias_of": primary,
                    "dtype": str(t.dtype).replace("torch.", ""),
                    "shape": list(t.shape),
                    "format": key[3],
                    "nbytes": 0,
                    "device": t.device.type,
                }
                if param_obj is not None:
                    _record_param_meta(alias_entry, param_obj)
                    param_obj_primaries[id(param_obj)] = name
                entries[name] = alias_entry
                n_aliases += 1
                continue
            entry, offset = self._append_tensor(t, blob_parts, offset, name)
            entry["kind"] = "param"
            entry["device"] = t.device.type
            if param_obj is not None:
                _record_param_meta(entry, param_obj)
                param_obj_primaries[id(param_obj)] = name
            entries[name] = entry
            if t.numel() > 0 and key[0] != 0:
                alias_primaries[key] = name

        # (2) full non-state_dict weight state via the shared walker:
        # plain tensor attrs, list/tuple/dict containers (recorded as
        # module+attr+path chains plus container defs), and carrier-object
        # tensors (e.g. MLA impl W_UV / W_UK_T). Same enumeration policy as
        # netloader's field-tested P2P transfer, incl. cycle protection and
        # skipping private runtime attrs.
        containers: dict[str, dict] = {}
        skipped_keys: list[str] = []

        def _note_unserializable_key(prefix: str, key: Any) -> None:
            key_type = type(key)
            skipped_keys.append(f"{prefix} (key type {key_type.__module__}.{key_type.__qualname__})")

        # Enumerate the whole graph before copying anything: the walk only
        # holds references, so a slot the walker cannot address is reported
        # seconds after load instead of after the D2H of a large model.
        records = list(
            iter_module_weight_states(
                model,
                deep_scan_all_objects=True,
                container_defs=containers,
                on_unserializable_key=_note_unserializable_key,
            )
        )
        if skipped_keys:
            # Restore copies post-process tensors so process can be skipped;
            # a slot under an unencodable key keeps its fresh-load value, so
            # the owner must know the snapshot does not cover it.
            logger.warning(
                "save_snapshot rank=%d skipped %d tensor slot(s) under dict keys that "
                "cannot be written to the snapshot; they are restored by fresh load "
                "only: %s",
                rank,
                len(skipped_keys),
                "; ".join(skipped_keys[:20]),
            )
        for rec in records:
            t = rec.tensor
            if t.numel() == 0:
                continue  # runtime placeholder, no data to persist
            if t.device.type == "meta":
                skipped_meta_bytes += t.numel() * t.element_size()
                continue  # metadata-only placeholder; bytes owned elsewhere
            slot = (rec.module, rec.attr, json.dumps(rec.path))
            if slot in stored_slots:
                continue  # same slot reached twice (shared graph); already stored
            # A dotted name stringifies every key on the path, so the keys 1
            # and "1" of one dict give two different slots the same name.
            name = rec.name
            suffix = 0
            while name in entries:
                suffix += 1
                name = f"{rec.name}#{suffix}"
            stored_slots.add(slot)
            key = dedup_key(t)
            primary = alias_primaries.get(key)
            if primary is not None:
                entries[name] = {
                    "kind": "attr",
                    "alias_of": primary,
                    "module": rec.module,
                    "attr": rec.attr,
                    "path": [dict(step) for step in rec.path],
                    "dtype": str(t.dtype).replace("torch.", ""),
                    "shape": list(t.shape),
                    "format": key[3],
                    "nbytes": 0,
                    "device": t.device.type,
                }
                n_aliases += 1
                continue
            entry, offset = self._append_tensor(t, blob_parts, offset, name)
            entry.update(
                {
                    "kind": "attr",
                    "module": rec.module,
                    "attr": rec.attr,
                    "path": [dict(step) for step in rec.path],
                    "device": t.device.type,
                }
            )
            entries[name] = entry
            alias_primaries[key] = name

        # (3) Attrs nulled by process (recorded for restore to replay)
        null_attrs = []
        for mod_name, mod in model.named_modules(remove_duplicate=False):
            for attr, v in mod.__dict__.items():
                if v is None:
                    null_attrs.append(f"{mod_name}.{attr}" if mod_name else attr)

        digest = getattr(blob_parts, "hexdigest", None)
        if digest is not None:
            sha256 = digest()
        else:
            h = hashlib.sha256()
            for raw in blob_parts:
                h.update(raw)
            sha256 = h.hexdigest()
        manifest = {
            "schema_version": self._SCHEMA_VERSION,
            "format_note": "Model-agnostic: integrity by sha256 + spot hashes + descriptor + fingerprint",
            "world_rank": rank,
            "world_size": torch.distributed.get_world_size(),
            "fingerprint": fingerprint,
            "sha256": sha256,
            "tensors": entries,
            "containers": containers,
            "null_attrs": null_attrs,
            "removed_params": removed_params or [],
            "scalar_attrs": scalar_attrs or {},
        }
        if skipped_keys:
            # Slots the walker cannot address keep their fresh-load value after
            # a restore, so a manifest that dropped them must never be
            # published as restorable; save's caller aborts the publish.
            manifest["unencodable_slots"] = len(skipped_keys)
        n_spot = sum(1 for e in entries.values() if "sha256" in e)
        if skipped_host_bytes:
            logger.info(
                "save_snapshot rank=%d skipped host-offloaded table params (%.2fGB): "
                "CPU params aliasing host memory owned by their subsystem (e.g. engram "
                "dp-shared tables), streamed from the checkpoint on every start",
                rank,
                skipped_host_bytes / (1024**3),
            )
        if skipped_meta_bytes:
            logger.info(
                "save_snapshot rank=%d skipped meta-device placeholders "
                "(%.2fGB): metadata-only tensors whose bytes are owned "
                "elsewhere (e.g. engram host-shared tables)",
                rank,
                skipped_meta_bytes / (1024**3),
            )
        logger.info(
            "save_snapshot rank=%d tensors=%d (aliases=%d spot_hashed=%d) "
            "containers=%d bytes=%d sha256=%s (serialized, awaiting disk write)",
            rank,
            len(entries),
            n_aliases,
            n_spot,
            len(containers),
            offset,
            manifest["sha256"][:16],
        )
        return blob_parts, manifest

    def _write_snapshot_blob(self, blob_path: str, manifest_path: str, chunks) -> str:
        """Stream chunks into a unique temporary file, return its path."""
        directory = os.path.dirname(blob_path) or "."
        os.makedirs(directory, exist_ok=True)
        # Best-effort cleanup of fixed-name tmp residue left by older versions.
        # Current writers use unique mkstemp names, so these legacy paths can
        # never belong to a live concurrent writer.
        for legacy_tmp in (blob_path + ".tmp", manifest_path + ".tmp"):
            try:
                os.remove(legacy_tmp)
            except FileNotFoundError:
                pass
            except OSError:
                logger.warning("snapshot writer: failed to remove legacy temporary file %s", legacy_tmp)
        # Identically configured engines may reuse the same final paths.
        # Never let one writer remove or rename another writer's tmp file.
        blob_fd, tmp_blob = tempfile.mkstemp(prefix=".bigtensor-", suffix=".snapshot.tmp", dir=directory)
        try:
            with os.fdopen(blob_fd, "wb") as f:
                for raw in chunks:
                    f.write(raw)
                f.flush()
                os.fsync(f.fileno())
        except BaseException:
            with contextlib.suppress(OSError):
                os.remove(tmp_blob)
            raise
        return tmp_blob

    def _publish_snapshot(self, manifest_path: str, tmp_blob: str, manifest: dict) -> None:
        """Install the blob and its manifest so a manifest always fits its blob.

        Blob files are named after their content, so two engines saving the same
        rank never overwrite each other's data: equal content lands on the same
        name, different content on different ones. Both files are written and
        fsynced under temporary names and then renamed. The manifest, the only
        file a reader starts from, is replaced last in one atomic step, so a
        failed or interrupted publish leaves either the previous pair or the
        new one. Pairing a new blob with the offsets of a stale manifest would
        silently corrupt weights at the next restore.
        """
        directory = os.path.dirname(manifest_path) or "."
        stem = os.path.basename(manifest_path)[: -len(".json")]
        manifest = {**manifest, "blob": f"{stem}.{manifest['sha256'][:16]}.snapshot"}
        blob_path = os.path.join(directory, manifest["blob"])
        manifest_fd, tmp_manifest = tempfile.mkstemp(prefix=".bigtensor-", suffix=".json.tmp", dir=directory)
        try:
            with os.fdopen(manifest_fd, "w") as f:
                json.dump(manifest, f)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp_blob, blob_path)
            os.replace(tmp_manifest, manifest_path)
        except BaseException:
            with contextlib.suppress(OSError):
                os.remove(tmp_manifest)
            raise
        self._remove_stale_blobs(directory, stem, blob_path)
        logger.info(
            "save_snapshot disk write complete rank=%d tensors=%d sha256=%s",
            manifest["world_rank"],
            len(manifest["tensors"]),
            manifest["sha256"][:16],
        )

    @staticmethod
    def _remove_stale_blobs(directory: str, stem: str, keep: str) -> None:
        """Delete this rank's blobs that the manifest no longer names.

        A reader may still be restoring from the previous blob: it read the old
        manifest just before this publish replaced it. Unlinking does not
        disturb a file that is already open, and one that is not open yet is
        at least this old, so a fresh file is never taken away from a reader.
        """
        cutoff = time.time() - _STALE_SNAPSHOT_SECONDS
        keep_name = os.path.basename(keep)
        try:
            names = os.listdir(directory)
        except OSError:
            return
        for name in names:
            if name == keep_name or not (name.startswith(stem + ".") and name.endswith(".snapshot")):
                continue
            path = os.path.join(directory, name)
            try:
                if os.path.getmtime(path) <= cutoff:
                    os.remove(path)
            except OSError:
                logger.warning("snapshot writer: failed to remove stale blob %s", path)

    def _make_snapshot_writer(self, fingerprint: dict | None) -> _SnapshotBlobWriter:
        manifest_path, legacy_blob_path = self._snapshot_paths(fingerprint)
        return _SnapshotBlobWriter(
            write_blob=lambda chunks: self._write_snapshot_blob(legacy_blob_path, manifest_path, chunks),
            publish=lambda tmp_blob, manifest: self._publish_snapshot(manifest_path, tmp_blob, manifest),
        )

    def _write_snapshot_async(self, blob_parts: list, manifest: dict):
        """Write an already materialized blob and its manifest (sync helper)."""
        writer = self._make_snapshot_writer(manifest.get("fingerprint"))
        for raw in blob_parts:
            writer.append(raw)
        writer.finish(manifest)
        writer.wait()

    def _save_snapshot_async(
        self,
        model: nn.Module,
        fingerprint: dict | None = None,
        removed_params: list | None = None,
        scalar_attrs: dict | None = None,
    ):
        """Sync wrapper for tests: save_snapshot + _write_snapshot_async."""
        try:
            blob_parts, manifest = self.save_snapshot(model, fingerprint, removed_params, scalar_attrs)
            self._write_snapshot_async(blob_parts, manifest)
        except Exception:
            logger.exception(
                "snapshot background save FAILED; no snapshot written, next startup falls back to fresh load+process"
            )

    @staticmethod
    def _capture_scalar_state(model: nn.Module) -> dict[str, Any]:
        """Capture scalar attrs for pre/post diff during restore."""
        state: dict[str, Any] = {}
        for mod_name, mod in model.named_modules(remove_duplicate=False):
            for attr, v in mod.__dict__.items():
                if attr.startswith("_"):
                    continue
                if isinstance(v, (int, float, str, bool)):
                    key = f"{mod_name}.{attr}" if mod_name else attr
                    state[key] = v
        return state

    @staticmethod
    def _check_fingerprint(saved_fp: dict | None, fingerprint: dict | None, manifest_path: str) -> None:
        """Refuse to restore a snapshot converted under a different config
        (model/dtype/quant/parallel layout)."""
        if saved_fp is None:
            logger.warning(
                "snapshot restore: snapshot predates config fingerprinting; skipping (model/parallel layout) validation"
            )
            return
        if fingerprint is None:
            return
        mismatched = {
            k: (saved_fp.get(k), fingerprint.get(k))
            for k in set(saved_fp) | set(fingerprint)
            if saved_fp.get(k) != fingerprint.get(k)
        }
        if mismatched:
            raise RuntimeError(
                f"snapshot restore: snapshot fingerprint mismatch {mismatched}; "
                f"the snapshot at {os.path.dirname(manifest_path)} was converted "
                f"under a different config -- use a fresh checkpoint_path and "
                f"re-run convert"
            )

    @staticmethod
    def _bulk_h2d_allowed(vllm_config) -> bool:
        """Bulk H2D restores every weight as a view of a few huge device
        chunks. Under prefill-context parallelism the weight-switch all-gathers
        must register those weights with HCCL, and the driver rejects mapping
        the shared bulk storage (AclrtMapMem 507899, probed on A5). Restore
        per tensor there instead."""
        parallel_config = getattr(vllm_config, "parallel_config", None)
        pcp_size = getattr(parallel_config, "prefill_context_parallel_size", 1) or 1
        return pcp_size <= 1

    def _plan_bulk(self, tensors: dict[str, dict], blob_len: int) -> tuple[bool, int, int, int]:
        """Decide bulk H2D chunk size. Returns (bulk, chunk_size, dev_bytes, nz_bytes)."""
        if not self._config.bulk_h2d:
            return False, 0, 0, 0
        dev_entries = [e for e in tensors.values() if e.get("device") != "cpu"]
        dev_bytes = sum(e["nbytes"] for e in dev_entries)
        nz_bytes = sum(e["nbytes"] for e in dev_entries if e["format"] not in (0, ACL_FORMAT_FRACTAL_ND))
        if self._config.bulk_chunk_mb is not None:
            chunk_size = self._config.bulk_chunk_mb * 1024 * 1024
        else:
            free_b, _ = torch.npu.mem_get_info()
            # free_b already excludes model params (allocated by
            # initialize_model before restore); only keep a safety margin.
            margin = max(4 * 1024**3, free_b // 10) + nz_bytes // 4
            budget = free_b - margin
            if budget < 1024**3:
                logger.warning(
                    "snapshot bulk: dynamic chunk budget %.2fGB "
                    "(free %.2fGB - margin %.2fGB) "
                    "< 1GB, falling back to per-tensor restore",
                    budget / 1024**3,
                    free_b / 1024**3,
                    margin / 1024**3,
                )
                return False, 0, dev_bytes, nz_bytes
            chunk_size = min(budget, blob_len, _BULK_CHUNK_MAX_BYTES)
        logger.info(
            "snapshot bulk: weights=%.2fGB(n_nz=%.2fGB) chunk=%.2fGB",
            dev_bytes / 1024**3,
            nz_bytes / 1024**3,
            chunk_size / 1024**3,
        )
        return True, chunk_size, dev_bytes, nz_bytes

    def _resolve_target(self, name: str, e: dict, param_dict: dict, name_to_module: dict, target_device) -> Any:
        """Resolve a manifest 'param' entry to its model parameter (or None if stale)."""
        dtype = getattr(torch, e["dtype"], None)
        dtype_key = self._DTYPE_KEY.get(dtype) if dtype is not None else None
        if dtype_key is None:
            raise RuntimeError(f"snapshot restore: dtype {e['dtype']} not in _DTYPE_MAP for {name}")
        param = self._resolve_param(name, param_dict, name_to_module, target_device, dtype_key)
        if param is None:
            return None  # stale, coverage check will report
        return param

    @staticmethod
    def _reload_host_offload_tables(model: nn.Module) -> None:
        """Stream the host-offloaded tables (e.g. Engram) that the snapshot skipped.

        The fresh path fills them through the param weight loader; restore
        never calls ``load_weights``, so the owner is asked directly, like
        RFork's ``load_local_weights``. Owners served by an external pool or a
        remote reader return early from ``load_checkpoint`` themselves."""
        for module in model.modules():
            if not _owns_host_offload(module):
                continue
            load = getattr(module, "load_checkpoint", None)
            path = getattr(module, "_checkpoint_path", None)
            key = getattr(module, "_checkpoint_key", None)
            if callable(load) and path is not None and key is not None:
                load(path, key)

    @staticmethod
    def _check_coverage(
        model: nn.Module, tensors: dict, null_attrs: set[str], name_to_module: dict, removed_params: set[str]
    ) -> None:
        """Verify all materialized params are in snapshot, and replay null/deleted attrs."""
        model_state = model.state_dict()
        model_keys = set(model_state)
        missing = [n for n in model_keys if n not in tensors]
        exempt = null_attrs | removed_params
        # Meta tensors carry no bytes and host-offloaded tables are streamed
        # by their owning subsystem; both are deliberately absent from the
        # snapshot and materialized independently of it.
        modules_by_name = dict(model.named_modules())
        unexpected = [
            n
            for n in missing
            if n not in exempt
            and model_state[n].device.type != "meta"
            and not _is_host_offloaded_param(n, model_state[n], modules_by_name)
        ]
        if unexpected:
            raise RuntimeError(
                f"snapshot restore: {len(unexpected)} model params not in snapshot, "
                f"first few: {unexpected[:5]} (re-run convert)"
            )
        # reverse: snapshot "param" entries not in model (structure drift)
        stale = [n for n, e in tensors.items() if n not in model_keys and e.get("kind") == "param" and n not in exempt]
        if stale:
            raise RuntimeError(
                f"snapshot restore: {len(stale)} snapshot params not found in "
                f"model, first few: {stale[:5]}. The snapshot was generated "
                f"for a different model structure -- re-run convert."
            )
        for n in missing:
            mod_name, _, attr_name = n.rpartition(".")
            module = name_to_module.get(mod_name)
            if module is None:
                continue
            if n in removed_params and hasattr(module, attr_name):
                delattr(module, attr_name)
            elif n in null_attrs:
                setattr(module, attr_name, None)

    @staticmethod
    def _container_def_key(module_name: str, attr: str, chain: tuple[dict, ...]) -> str:
        """Key into manifest["containers"] for the container at ``chain``.

        Must mirror weight_state.iter_module_weight_states: root attr as first
        step, module prefix scoping."""
        return f"{module_name}|{json.dumps(({'a': attr}, *chain))}"

    def _step_into(
        self,
        name: str,
        module_name: str,
        attr: str,
        parent: Any,
        step: dict,
        next_step: dict,
        chain: tuple[dict, ...],
        container_defs: dict[str, dict],
        created: list,
    ) -> Any:
        """Descend one path step, creating the child container when missing.

        ``chain`` is the steps taken so far *excluding* ``step``; the child's
        own def key includes ``step``. The declared container type comes from
        the recorded def (a dict child must not be reborn as a list);
        ``next_step`` only backfills when no def was recorded.
        """
        if "a" in step:
            child = getattr(parent, step["a"], None)
            if child is None:
                raise RuntimeError(
                    f"snapshot restore: object attribute {step['a']!r} on the way "
                    f"to {name} is missing on the model; the snapshot is stale "
                    f"or the carrier is created during process -- re-run convert."
                )
            return child
        child_key = self._container_def_key(module_name, attr, (*chain, step))
        d = container_defs.get(child_key)
        child_type = d.get("type") if d else ("dict" if "k" in next_step else "list")
        is_tuple = child_type == "tuple"
        length = d.get("len", 0) if d else 0

        def _new_child(container_index: int) -> Any:
            if child_type == "dict":
                return {}
            return [None] * max(length, container_index + 1)

        if "k" in step:
            key = decode_path_key(step["k"])
            if not isinstance(parent, dict):
                raise RuntimeError(
                    f"snapshot restore: slot for {name} is a {type(parent).__name__}, "
                    f"manifest expects dict; re-run convert."
                )
            if key in parent:
                return parent[key]
            child = _new_child(0)
            parent[key] = child
            created.append((parent, ("k", key), is_tuple, child))
            return child
        index = step["i"]
        if isinstance(parent, dict):
            if index in parent:
                return parent[index]
            child = _new_child(0)
            parent[index] = child
            created.append((parent, ("k", index), is_tuple, child))
            return child
        if not isinstance(parent, list):
            raise RuntimeError(
                f"snapshot restore: slot for {name} is a {type(parent).__name__}, "
                f"manifest expects list; re-run convert."
            )
        while len(parent) <= index:
            parent.append(None)
        slot = parent[index]
        if slot is None:
            slot = _new_child(index)
            parent[index] = slot
            created.append((parent, ("i", index), is_tuple, slot))
        return slot

    def _install_attr_tensor(
        self,
        name: str,
        e: dict,
        tensor: torch.Tensor,
        name_to_module: dict,
        container_defs: dict[str, dict],
        created: list,
    ) -> None:
        """Install a restored tensor into the model via its access chain.

        Plain attr (empty path) -> setattr. Containers/carriers -> walk the
        tagged chain from the walker's save, creating missing containers from
        the recorded defs. Existing slots are drift-checked (shape/dtype)."""
        module = name_to_module.get(e.get("module", ""))
        if module is None:
            raise RuntimeError(
                f"snapshot restore: module {e.get('module')!r} for {name} not found; "
                f"the snapshot is stale -- re-run convert."
            )
        attr = e["attr"]
        path = e.get("path") or []

        if not path:
            current = getattr(module, attr, None)
            if isinstance(current, torch.Tensor) and (current.shape != tensor.shape or current.dtype != tensor.dtype):
                raise RuntimeError(
                    f"snapshot restore: shape/dtype mismatch for {name}: model has "
                    f"{tuple(current.shape)}/{current.dtype}, snapshot has "
                    f"{tuple(tensor.shape)}/{tensor.dtype}. Re-run convert."
                )
            setattr(module, attr, tensor)
            return

        parent = getattr(module, attr, None)
        if parent is None:
            # Root container attr (e.g. module.caches = [..]) missing on the
            # freshly initialized model: recreate it from the recorded def.
            first = path[0]
            if not ("i" in first or "k" in first):
                raise RuntimeError(
                    f"snapshot restore: carrier attr {attr!r} for {name} is missing "
                    f"on the model; the snapshot is stale -- re-run convert."
                )
            d = container_defs.get(self._container_def_key(e.get("module", ""), attr, ()))
            root_type = d.get("type") if d else ("dict" if "k" in first else "list")
            is_tuple = root_type == "tuple"
            length = d.get("len", 0) if d else 0
            parent = {} if root_type == "dict" else [None] * max(length, 1)
            setattr(module, attr, parent)
            created.append((module, ("a", attr), is_tuple, parent))
        for depth, step in enumerate(path[:-1]):
            parent = self._step_into(
                name,
                e.get("module", ""),
                attr,
                parent,
                step,
                path[depth + 1],
                tuple(path[:depth]),
                container_defs,
                created,
            )

        last = path[-1]
        if "a" in last:
            sub = last["a"]
            current = getattr(parent, sub, None)
            if isinstance(current, torch.Tensor) and (current.shape != tensor.shape or current.dtype != tensor.dtype):
                raise RuntimeError(
                    f"snapshot restore: shape/dtype mismatch for {name}: model has "
                    f"{tuple(current.shape)}/{current.dtype}, snapshot has "
                    f"{tuple(tensor.shape)}/{tensor.dtype}. Re-run convert."
                )
            setattr(parent, sub, tensor)
        elif "k" in last:
            key = decode_path_key(last["k"])
            if not isinstance(parent, dict):
                raise RuntimeError(
                    f"snapshot restore: slot for {name} is a {type(parent).__name__}, "
                    f"manifest expects dict; re-run convert."
                )
            current = parent.get(key)
            if isinstance(current, torch.Tensor) and (current.shape != tensor.shape or current.dtype != tensor.dtype):
                raise RuntimeError(
                    f"snapshot restore: shape/dtype mismatch for {name}: model has "
                    f"{tuple(current.shape)}/{current.dtype}, snapshot has "
                    f"{tuple(tensor.shape)}/{tensor.dtype}. Re-run convert."
                )
            parent[key] = tensor
        else:
            index = last["i"]
            if isinstance(parent, tuple):
                # Tuples are immutable: rebuild the container and rebind it.
                # Only supported when the tuple is the root attr itself;
                # nested immutable containers cannot be mutated in place.
                if len(path) != 1:
                    raise RuntimeError(
                        f"snapshot restore: {name} lives inside a nested immutable tuple; re-run convert."
                    )
                parent = tuple(tensor if i == index else v for i, v in enumerate(parent))
                setattr(module, attr, parent)
                return
            if isinstance(parent, dict):
                current = parent.get(index)
            elif isinstance(parent, list):
                while len(parent) <= index:
                    parent.append(None)
                current = parent[index]
            else:
                raise RuntimeError(
                    f"snapshot restore: slot for {name} is a {type(parent).__name__}, "
                    f"manifest expects list; re-run convert."
                )
            if isinstance(current, torch.Tensor) and (current.shape != tensor.shape or current.dtype != tensor.dtype):
                raise RuntimeError(
                    f"snapshot restore: shape/dtype mismatch for {name}: model has "
                    f"{tuple(current.shape)}/{current.dtype}, snapshot has "
                    f"{tuple(tensor.shape)}/{tensor.dtype}. Re-run convert."
                )
            parent[index] = tensor

    @staticmethod
    def _seal_created_containers(created: list) -> None:
        """Convert containers we recreated to tuples where the save recorded tuples.

        Sealed in reverse creation order: nested containers are created before
        their parents, so sealing children first lets the parent's ``tuple(child)``
        pick up already-sealed (tuple) children instead of re-wrapping the
        unsealed list and orphaning the inner seal.
        """
        for parent, how, is_tuple, child in reversed(created):
            if not is_tuple:
                continue
            sealed = tuple(child)
            if how[0] == "a":
                setattr(parent, how[1], sealed)
            else:
                parent[how[1]] = sealed

    @staticmethod
    def _iter_static_contexts(vllm_config: VllmConfig):
        """Yield unique (compilation_config, forward_context, moe_layers) triples.

        Covers both the passed config and the thread-current vllm config: layer
        registration goes through the current config context, which in
        same-process multi-model setups (e.g. speculative-decoding drafts) is
        not necessarily the config passed to load_model.
        """
        candidates = [vllm_config]
        current_vllm_config = get_current_vllm_config_or_none()
        if current_vllm_config is not None:
            candidates.append(current_vllm_config)
        seen_compilation: set[int] = set()
        for config in candidates:
            compilation_config = getattr(config, "compilation_config", None)
            if compilation_config is None or id(compilation_config) in seen_compilation:
                continue
            seen_compilation.add(id(compilation_config))
            forward_context = getattr(compilation_config, "static_forward_context", None)
            moe_layers = getattr(compilation_config, "static_all_moe_layers", None)
            if not isinstance(forward_context, dict):
                continue
            yield compilation_config, forward_context, moe_layers

    @classmethod
    def _snapshot_forward_context(cls, vllm_config: VllmConfig) -> dict:
        """Baseline keys/MoE lists before initialize_model, for precise fallback cleanup."""
        baseline: dict = {"ctx_keys": {}, "moe_layers": {}}
        for _, forward_context, moe_layers in cls._iter_static_contexts(vllm_config):
            if id(forward_context) not in baseline["ctx_keys"]:
                try:
                    baseline["ctx_keys"][id(forward_context)] = set(forward_context.keys())
                except TypeError:
                    baseline["ctx_keys"][id(forward_context)] = set()
            if isinstance(moe_layers, list) and id(moe_layers) not in baseline["moe_layers"]:
                baseline["moe_layers"][id(moe_layers)] = (moe_layers, list(moe_layers))
        return baseline

    @classmethod
    def _reset_forward_context(
        cls,
        vllm_config: VllmConfig,
        failed_model: nn.Module | None = None,
        baseline: dict | None = None,
    ) -> None:
        """Drop the abandoned model's registrations so a second
        initialize_model(vllm_config) does not hit 'Duplicate layer name'.

        Attention/MoE/MLA layers register themselves by prefix into
        ``static_forward_context`` (and MoE appends to ``static_all_moe_layers``).
        The abandoned model instance is discarded on fallback, so only the
        entries it added must go; the fresh model re-registers itself as it is
        built. Removal is precise (new keys + keys owned by the failed model's
        modules; MoE lists rolled back to the pre-load baseline) so that, in a
        same-process multi-model setup, a failed restore of one model does not
        wipe the live registrations of another. Mirrors the netloader cleanup.
        """
        if baseline is None:
            baseline = cls._snapshot_forward_context(vllm_config)
        stale_module_ids = {id(m) for m in failed_model.modules()} if failed_model is not None else set()
        for _, forward_context, moe_layers in cls._iter_static_contexts(vllm_config):
            keep_keys = baseline["ctx_keys"].get(id(forward_context), set())
            stale_keys = [
                key
                for key, module in list(forward_context.items())
                if key not in keep_keys or id(module) in stale_module_ids
            ]
            for key in stale_keys:
                del forward_context[key]
            if isinstance(moe_layers, list):
                rollback = baseline["moe_layers"].get(id(moe_layers))
                if rollback is not None:
                    moe_layers[:] = rollback[1]

    def _verify_blob(self, mm: "mmap.mmap", manifest: dict, manifest_path: str) -> float:
        """Pre-restore integrity gate. Returns elapsed time.

        Modes (BigTensorConfig.verify, validated at loader init):
        - size (default): per-entry bounds, sub-ms
        - sha256: bounds + whole-blob hash, ~tens of seconds on 31GB
        - none: skip
        """
        verify_mode = self._config.verify
        if verify_mode == "none":
            logger.info("snapshot restore: blob verification disabled (verify=none)")
            return 0.0

        blob_len = len(mm)
        t0 = time.perf_counter()

        # (1) per-entry bounds validation
        n_entries = 0
        for name, e in manifest["tensors"].items():
            if e["nbytes"] == 0:
                continue
            n_entries += 1
            end = e["offset"] + e["nbytes"]
            if e["offset"] < 0 or end > blob_len:
                raise RuntimeError(
                    f"snapshot restore: snapshot blob is truncated or corrupt -- "
                    f"tensor '{name}' spans bytes [{e['offset']}, {end}) but "
                    f"the blob is only {blob_len} bytes. Delete the snapshot "
                    f"at {os.path.dirname(manifest_path)} and re-run convert."
                )

        if verify_mode == "size":
            # Spot content check for small tensors (scales/biases): bounds
            # checks cannot detect in-place tampering of a same-size tensor,
            # but a corrupted norm weight silently poisons every output.
            n_spot = 0
            for name, e in manifest["tensors"].items():
                if "sha256" not in e or e["nbytes"] == 0:
                    continue
                digest = hashlib.sha256(mm[e["offset"] : e["offset"] + e["nbytes"]]).hexdigest()
                if digest != e["sha256"]:
                    raise RuntimeError(
                        f"snapshot restore: spot hash mismatch for '{name}' -- "
                        f"manifest records {e['sha256'][:16]}... but the blob holds "
                        f"{digest[:16]}...; the snapshot at "
                        f"{os.path.dirname(manifest_path)} is corrupt or was "
                        f"tampered with. Re-run convert."
                    )
                n_spot += 1
            logger.info(
                "snapshot restore: blob bounds verified (%d tensors, %d spot-hashed, %.3fs)",
                n_entries,
                n_spot,
                time.perf_counter() - t0,
            )
            return time.perf_counter() - t0

        # (2) whole-blob sha256
        saved_sha = manifest.get("sha256")
        if not saved_sha:
            logger.warning(
                "snapshot restore: verify=sha256 but "
                "manifest has no sha256 field (pre-checksum snapshot); "
                "skipping sha256"
            )
            return time.perf_counter() - t0
        h = hashlib.sha256()
        chunk_size = 128 * 1024 * 1024  # 128 MiB
        for pos in range(0, blob_len, chunk_size):
            h.update(mm[pos : pos + chunk_size])
        actual_sha = h.hexdigest()
        if actual_sha != saved_sha:
            raise RuntimeError(
                f"snapshot restore: blob sha256 mismatch -- manifest records "
                f"{saved_sha[:16]}... but actual is {actual_sha[:16]}...; "
                f"the snapshot at {os.path.dirname(manifest_path)} is corrupt "
                f"or was only partially written. Delete it and re-run convert "
                f"rather than restoring corrupt weights."
            )
        logger.info(
            "snapshot restore: blob integrity verified (sha256=%s, %.2fs)", actual_sha[:16], time.perf_counter() - t0
        )
        return time.perf_counter() - t0

    def restore_snapshot(self, model: nn.Module, target_device, fingerprint: dict | None = None) -> None:
        """Restore post-process weights from snapshot, skip process entirely.

        Each tensor is cloned into standalone offset-0 storage (aclnn rejects
        nonzero-offset views). Aliased tensors (tied weights, re-referenced
        derived tensors) are installed once and re-shared, so tying survives.
        Bulk H2D (BigTensorConfig bulk_h2d=true) chunks the blob to keep
        peak memory at weights + one chunk.

        Raises on any integrity/staleness problem; the caller (load_model)
        catches and falls back to a fresh load without deleting shared files.
        """
        manifest_path, _ = self._snapshot_paths(fingerprint)
        with open(manifest_path) as f:
            manifest = json.load(f)
        blob_path = self._snapshot_blob_path(manifest_path, manifest)
        rank = torch.distributed.get_rank()
        schema = manifest.get("schema_version", 0)
        if schema != self._SCHEMA_VERSION:
            raise RuntimeError(
                f"snapshot restore: unsupported manifest schema_version={schema} "
                f"(expected {self._SCHEMA_VERSION}). The snapshot at "
                f"{os.path.dirname(manifest_path)} predates the current schema "
                f"(container capture, alias dedup, and parameter lifecycle "
                f"metadata); it will be deleted and regenerated from a fresh "
                f"load."
            )
        self._check_fingerprint(manifest.get("fingerprint"), fingerprint, manifest_path)

        container_defs = manifest.get("containers", {})
        with open(blob_path, "rb") as bf, mmap.mmap(bf.fileno(), 0, access=mmap.ACCESS_READ) as mm:
            verify_time = self._verify_blob(mm, manifest, manifest_path)
            h2d_start = time.perf_counter()
            bulk, chunk_size, _, _ = self._plan_bulk(manifest["tensors"], len(mm))
            # Alias entries carry no blob bytes; consume blobs in offset order
            # for the real entries, then install aliases from the registry.
            real_items = [(n, e) for n, e in manifest["tensors"].items() if "alias_of" not in e]
            tensor_items = sorted(real_items, key=lambda kv: kv[1]["offset"]) if bulk else real_items
            param_dict = dict(model.named_parameters(remove_duplicate=False))
            param_dict.update(dict(model.named_buffers(remove_duplicate=False)))
            name_to_module = dict(model.named_modules(remove_duplicate=False))
            registry: dict[str, torch.Tensor] = {}  # name -> restored standalone tensor
            param_registry: dict[str, torch.Tensor] = {}  # name -> restored Parameter/Buffer object
            created_containers: list = []  # containers recreated by install, sealed to tuples at the end
            dev_chunk = None  # current device-side bulk buffer
            host_stage = None  # reusable anonymous host buffer for bulk H2D
            chunk_base = 0  # blob offset where dev_chunk starts
            chunk_end = 0  # blob offset where dev_chunk ends
            bulk_h2d = 0.0
            n_chunks = 0
            n_nd = n_nz = 0

            for name, e in tensor_items:
                kind = e.get("kind")
                if kind == "param":
                    param = self._resolve_target(name, e, param_dict, name_to_module, target_device)
                    if param is None:
                        continue  # stale, coverage check will report
                else:
                    param = None
                dtype = getattr(torch, e["dtype"], None)
                if dtype is None:
                    raise RuntimeError(f"snapshot restore: unsupported dtype {e['dtype']} for {name}")
                shape = tuple(e["shape"])
                elem_size = torch.empty((), dtype=dtype).element_size()
                if e["offset"] % elem_size != 0:
                    raise RuntimeError(f"snapshot restore: unaligned offset for {name}")
                # Descriptor self-consistency: nbytes must match shape*elem_size
                if e["nbytes"] != 0:
                    if "save_dtype" in e:
                        sd = getattr(torch, e["save_dtype"])
                        ss = tuple(e["save_shape"])
                        n_elems = 1
                        for d in ss:
                            n_elems *= int(d)
                        expected = n_elems * torch.empty((), dtype=sd).element_size()
                    else:
                        n_elems = 1
                        for d in shape:
                            n_elems *= int(d)
                        expected = n_elems * elem_size
                    if e["nbytes"] != expected:
                        raise RuntimeError(
                            f"snapshot restore: descriptor inconsistency for "
                            f"{name}: nbytes={e['nbytes']} but "
                            f"shape {shape} dtype {e['dtype']} implies "
                            f"{expected} bytes. Manifest may be corrupt "
                            f"or tampered -- re-run convert."
                        )

                with torch.no_grad():
                    # Packed NZ: build int8 tensor, view back to int32 after NZ cast
                    save_dtype = getattr(torch, e.get("save_dtype", e["dtype"]))
                    save_shape = tuple(e.get("save_shape", e["shape"]))
                    if "save_shape" not in e and e.get("transpose"):
                        # The blob holds the contiguous base; the view is
                        # re-applied once the schedule's layout is back.
                        save_shape = tuple(reversed(save_shape))
                    if e["nbytes"] == 0:
                        # Empty placeholder: reconstruct from manifest
                        tensor = torch.empty(save_shape, dtype=save_dtype)
                        if e.get("device") != "cpu":
                            tensor = tensor.to(target_device)
                            if e["format"] not in (0, ACL_FORMAT_FRACTAL_ND):
                                tensor = self._restore_saved_format(tensor, e)
                                n_nz += 1
                            else:
                                n_nd += 1
                    elif bulk and e.get("device") != "cpu":
                        if dev_chunk is None or e["offset"] + e["nbytes"] > chunk_end:
                            dev_chunk = None  # release before realloc
                            chunk_base = e["offset"]
                            # chunk covers at least the current tensor
                            chunk_end = min(max(chunk_base + chunk_size, e["offset"] + e["nbytes"]), len(mm))
                            t0 = time.perf_counter()
                            src = torch.frombuffer(
                                mm, dtype=torch.uint8, count=chunk_end - chunk_base, offset=chunk_base
                            )
                            dev_chunk = torch.empty(chunk_end - chunk_base, dtype=torch.uint8, device=target_device)
                            # Never hand a file-backed mmap page to
                            # aclrtMemcpy: the driver rejects pages from
                            # NFS/overlay mappings with an internal error.
                            # Stage through a reusable anonymous host buffer so
                            # the restore behaves the same on any checkpoint
                            # storage and the host footprint stays at one chunk.
                            n_stage = chunk_end - chunk_base
                            if host_stage is None or host_stage.numel() < n_stage:
                                host_stage = torch.empty(n_stage, dtype=torch.uint8)
                            stage = host_stage[:n_stage]
                            stage.copy_(src)
                            dev_chunk.copy_(stage)
                            bulk_h2d += time.perf_counter() - t0
                            n_chunks += 1
                        view = (
                            dev_chunk.narrow(0, e["offset"] - chunk_base, e["nbytes"]).view(save_dtype).view(save_shape)
                        )
                        if e["format"] not in (0, ACL_FORMAT_FRACTAL_ND):
                            tensor = self._restore_saved_format(view.clone(), e)
                            n_nz += 1
                        else:
                            tensor = view.clone()  # offset-0 standalone
                            n_nd += 1
                    else:
                        cpu_bytes = torch.frombuffer(mm, dtype=torch.uint8, count=e["nbytes"], offset=e["offset"])
                        if e.get("device") == "cpu":
                            tensor = cpu_bytes.view(save_dtype).view(save_shape).clone()
                        else:
                            # Copy through anonymous host memory like the bulk
                            # path, instead of handing the mmap'd file pages to
                            # the device copy.
                            if host_stage is None or host_stage.numel() < e["nbytes"]:
                                host_stage = torch.empty(e["nbytes"], dtype=torch.uint8)
                            host_stage[: e["nbytes"]].copy_(cpu_bytes)
                            tensor = host_stage[: e["nbytes"]].view(save_dtype).view(save_shape)
                            tensor = tensor.to(target_device)
                            if e["format"] not in (0, ACL_FORMAT_FRACTAL_ND):
                                tensor = self._restore_saved_format(tensor, e)
                                n_nz += 1
                            else:
                                n_nd += 1
                    if "save_dtype" in e:
                        # Packed: view back to logical int32
                        tensor = tensor.view(dtype).contiguous()
                    if e.get("transpose"):
                        tensor = tensor.transpose(*e["transpose"])
                    elif e.get("permute"):
                        # Re-apply the higher-rank view recorded by the save.
                        tensor = tensor.permute(*e["permute"])
                    if "save_dtype" in e and (
                        tuple(tensor.shape) != shape or tensor.numel() * elem_size != e["nbytes"]
                    ):
                        # Logical anchor: shape/nbytes must match manifest
                        raise RuntimeError(
                            f"snapshot restore: packed logical mismatch "
                            f"for {name}: decoded "
                            f"{tuple(tensor.shape)}/{tensor.dtype} "
                            f"!= manifest {shape}/{e['dtype']} "
                            f"(nbytes {e['nbytes']}). "
                            f"Re-run convert."
                        )
                    registry[name] = tensor
                    if param is not None:
                        if "save_dtype" in e or dtype != param.dtype or e.get("transpose") or e.get("permute"):
                            # Packed/dtype-changing/view: use .data (set_ rejects
                            # dtype changes and would drop the view's strides)
                            param.data = tensor
                        else:
                            # Standard: set_ preserves NZ metadata; .data for shape-changing
                            if param.numel() != 0 and tensor.shape != param.shape:
                                param.data = tensor
                            else:
                                param.set_(tensor)
                        if isinstance(param, nn.Parameter):
                            if e.get("retired"):
                                param.__dict__["retired"] = True
                            if "runtime_name" in e:
                                param.__dict__["runtime_name"] = e["runtime_name"]
                        param_registry[name] = param
                    else:
                        self._install_attr_tensor(name, e, tensor, name_to_module, container_defs, created_containers)

            # Alias pass: first install storage-sharing aliases (populating
            # param_registry and parameter lifecycle metadata), then bind
            # same-object nn.Parameter aliases (e.g. move_parameter) onto their
            # primary Parameter regardless of manifest order.
            n_aliases = 0
            same_param_aliases: list[tuple[str, dict]] = []
            for name, e in manifest["tensors"].items():
                alias_of = e.get("alias_of")
                if alias_of is None:
                    continue
                if e.get("kind") == "param" and e.get("same_param"):
                    same_param_aliases.append((name, e))
                    continue
                primary = registry.get(alias_of)
                if primary is None:
                    raise RuntimeError(
                        f"snapshot restore: alias {name!r} references {alias_of!r} "
                        f"which was not restored -- the manifest is corrupt; "
                        f"re-run convert."
                    )
                with torch.no_grad():
                    if e.get("kind") == "param":
                        param = self._resolve_target(name, e, param_dict, name_to_module, target_device)
                        if param is None:
                            continue  # stale alias target, coverage check reports
                        if tuple(param.shape) != tuple(primary.shape) or param.dtype != primary.dtype:
                            raise RuntimeError(
                                f"snapshot restore: alias {name}: model has "
                                f"{tuple(param.shape)}/{param.dtype} but primary "
                                f"{alias_of} restored as {tuple(primary.shape)}/"
                                f"{primary.dtype}. Re-run convert."
                            )
                        param.set_(primary)
                        if isinstance(param, nn.Parameter):
                            if e.get("retired"):
                                param.__dict__["retired"] = True
                            if "runtime_name" in e:
                                param.__dict__["runtime_name"] = e["runtime_name"]
                        param_registry[name] = param
                    else:
                        self._install_attr_tensor(name, e, primary, name_to_module, container_defs, created_containers)
                    n_aliases += 1

            for name, e in same_param_aliases:
                alias_of = e["alias_of"]
                primary_param = param_registry.get(alias_of)
                if not isinstance(primary_param, nn.Parameter):
                    raise RuntimeError(
                        f"snapshot restore: same-parameter alias {name!r} references "
                        f"{alias_of!r} which is not a restored nn.Parameter."
                    )
                raw_dtype = e.get("dtype")
                expected_dtype = getattr(torch, raw_dtype, None) if isinstance(raw_dtype, str) else None
                if not isinstance(expected_dtype, torch.dtype):
                    raise RuntimeError(
                        f"snapshot restore: unsupported dtype {raw_dtype!r} for same-parameter alias {name!r}."
                    )
                raw_shape = e.get("shape")
                is_int_shape = isinstance(raw_shape, list) and all(type(dim) is int for dim in raw_shape)
                expected_shape = tuple(raw_shape) if is_int_shape else raw_shape
                if expected_shape != tuple(primary_param.shape) or expected_dtype != primary_param.dtype:
                    raise RuntimeError(
                        f"snapshot restore: same-parameter alias {name}: manifest has "
                        f"{expected_shape}/{expected_dtype} but primary {alias_of} "
                        f"restored as {tuple(primary_param.shape)}/{primary_param.dtype}. Re-run convert."
                    )
                with torch.no_grad():
                    module_name, _, local_name = name.rpartition(".")
                    module = name_to_module.get(module_name)
                    if module is None:
                        continue  # stale alias target, coverage check reports
                    existing = module._parameters.get(local_name)
                    if existing is not None and existing is not primary_param:
                        if tuple(existing.shape) != tuple(primary_param.shape) or existing.dtype != primary_param.dtype:
                            raise RuntimeError(
                                f"snapshot restore: alias {name}: model has "
                                f"{tuple(existing.shape)}/{existing.dtype} but primary "
                                f"{alias_of} restored as {tuple(primary_param.shape)}/"
                                f"{primary_param.dtype}. Re-run convert."
                            )
                    module.register_parameter(local_name, primary_param)
                    param_dict[name] = primary_param
                    n_aliases += 1

            # Containers we recreated were built as lists (tuples are
            # immutable); seal them back to tuples where save recorded them.
            self._seal_created_containers(created_containers)

            # Release last chunk, replay scalar side effects
            dev_chunk = host_stage = None
            for name, value in manifest.get("scalar_attrs", {}).items():
                mod_name, _, attr_name = name.rpartition(".")
                module = name_to_module.get(mod_name)
                if module is not None:
                    setattr(module, attr_name, value)
            self._check_coverage(
                model,
                manifest["tensors"],
                set(manifest.get("null_attrs", ())),
                name_to_module,
                set(manifest.get("removed_params", ())),
            )
            h2d_time = time.perf_counter() - h2d_start
        logger.info(
            "restore_snapshot rank=%d mode=%s n_nd=%d n_nz=%d aliases=%d chunks=%d "
            "bulk_h2d=%.2fs verify=%.2fs h2d=%.2fs",
            rank,
            "bulk" if bulk else "per-tensor",
            n_nd,
            n_nz,
            n_aliases,
            n_chunks,
            bulk_h2d,
            verify_time,
            h2d_time,
        )

    def _release_abandoned_model(
        self,
        vllm_config: VllmConfig,
        model: nn.Module | None,
        offload_owners: list[HostOffloadOwner],
        context_baseline: dict | None,
        target_device: torch.device,
    ) -> None:
        """Free a model the load path is about to abandon.

        The abandoned model already registered its layers by prefix into the
        compilation config; drop only those (new/owned) registrations so a
        second initialize_model does not hit 'Duplicate layer name' -- and a
        co-resident model's live registrations survive.

        Host-offloaded tables (for example Engram, 200GiB per rank) are not
        reachable from the state dict, so they are closed through their owners
        as well; dropping the module alone leaves them allocated.
        """
        self._reset_forward_context(vllm_config, model, context_baseline)
        modules = model.modules() if model is not None else ()
        released: set[int] = set()
        for owner in [*offload_owners, *modules]:
            close = getattr(owner, "close_host_offload", None)
            if id(owner) in released or not callable(close):
                continue
            released.add(id(owner))
            try:
                close()
            except Exception:
                logger.exception("bigtensorloader: failed to release host offload of an abandoned model")
        gc.collect()
        if target_device.type == "npu":
            torch.npu.empty_cache()

    def load_model(
        self,
        vllm_config: VllmConfig,
        model_config: ModelConfig,
        prefix: str = "",
    ) -> nn.Module:
        """Load model. fast_restore=true: snapshot present -> restore-only; absent -> load+process+async save.

        Restore failures never kill startup: loading falls back to the fresh
        path (which re-saves a new, correct snapshot), and every rank of the
        engine takes that path together. Existing files are
        preserved for concurrent same-role readers and replaced atomically
        only after the fresh snapshot has been serialized. Mirrors netloader's
        revert_to_default philosophy -- degrade to the known-good path instead
        of serving broken weights.
        """
        device_config = vllm_config.device_config
        load_config = vllm_config.load_config
        load_device = device_config.device if load_config.device is None else load_config.device
        target_device = torch.device(load_device)

        fast_restore_enabled = self._config.fast_restore
        fingerprint = self._fingerprint(vllm_config, model_config) if fast_restore_enabled else None

        if fast_restore_enabled and self._all_ranks_have_snapshot(fingerprint, target_device):
            if self._config.bulk_h2d and not self._bulk_h2d_allowed(vllm_config):
                logger.warning(
                    "bigtensorloader: bulk_h2d is ignored under prefill-context "
                    "parallelism (weight-switch all-gathers cannot register the "
                    "shared bulk storage with HCCL); restoring per tensor instead"
                )
                self._config = dataclasses.replace(self._config, bulk_h2d=False)
            model = None
            offload_owners: list[HostOffloadOwner] = []
            context_baseline = self._snapshot_forward_context(vllm_config)
            restored = False
            try:
                with (
                    set_default_torch_dtype(model_config.dtype),
                    target_device,
                    track_host_offload_owners() as owners,
                ):
                    try:
                        model = initialize_model(vllm_config=vllm_config, model_config=model_config, prefix=prefix)
                    finally:
                        offload_owners = owners
                self.restore_snapshot(model, target_device, fingerprint)
                self._reload_host_offload_tables(model)
                restored = True
            except Exception:
                logger.exception(
                    "bigtensorloader: snapshot restore failed; preserving the shared snapshot "
                    "for concurrent readers and falling back to a fresh load + process"
                )
                # Do not delete the formal snapshot here. Another engine with
                # the same role/rank may have passed _has_snapshot() and be
                # about to open it. The fresh path atomically replaces it after
                # serialization; a failed save leaves it for the next retry.

            if not restored:
                # Cleanup runs outside the except block (the exception
                # traceback owns restore_snapshot's frame and its model
                # reference) and before the agreement collective: the abandoned
                # model still holds device memory, and a rank that failed on
                # OOM would fail again when the agreement flag is allocated,
                # leaving its peers inside the all-reduce.
                self._release_abandoned_model(vllm_config, model, offload_owners, context_baseline, target_device)
                model = None

            # Called even by the rank whose restore failed: a collective that
            # only the successful ranks enter would leave them waiting forever.
            if self._all_ranks_restored(restored, target_device):
                assert model is not None
                return model.eval()

            # A peer failed, so this rank's restored model is abandoned too.
            # Its own restore already failed, its model is released above and
            # must fall through to the fresh path instead of asserting here.
            if model is not None:
                self._release_abandoned_model(vllm_config, model, offload_owners, context_baseline, target_device)
                model = None
            # fall through to the fresh path below

        with set_default_torch_dtype(model_config.dtype):
            with target_device:
                model = initialize_model(vllm_config=vllm_config, model_config=model_config, prefix=prefix)

            # Quantization does not happen in `load_weights` but after it
            self.load_weights(model, model_config)
            if fast_restore_enabled:
                pre_params = set(model.state_dict().keys())
                pre_scalar = self._capture_scalar_state(model)
                process_weights_after_loading(model, model_config, target_device)
                # Snapshotting is best-effort: state capture, D2H, and
                # serialization failures must not discard an already loaded
                # model or terminate the service.
                try:
                    post_params = set(model.state_dict().keys())
                    post_scalar = self._capture_scalar_state(model)
                    removed_params = list(pre_params - post_params)
                    scalar_attrs = {k: v for k, v in post_scalar.items() if pre_scalar.get(k) != v}
                    # Serialize straight into a bounded buffer that a background
                    # thread drains to disk, so host memory does not grow with
                    # the model size while the write still overlaps the D2H.
                    writer = self._make_snapshot_writer(fingerprint)
                    try:
                        _, manifest = self.save_snapshot(
                            model, fingerprint, removed_params, scalar_attrs, blob_parts=writer
                        )
                    except BaseException:
                        writer.abort()
                        raise
                    if manifest.get("unencodable_slots"):
                        # A restore would silently serve the fresh-load values
                        # of the dropped slots: refuse to publish, keep starting
                        # from the checkpoint until the keys become encodable.
                        writer.abort(
                            "tensor slots under unencodable dict keys were dropped; "
                            "publishing would let a later restore serve stale fresh-load values"
                        )
                        logger.warning(
                            "bigtensorloader: snapshot not published because %d tensor slot(s) "
                            "sit under dict keys that cannot be encoded; every start re-loads "
                            "and re-processes from the checkpoint",
                            manifest["unencodable_slots"],
                        )
                    else:
                        writer.finish(manifest)
                        logger.info("snapshot save dispatched to background thread; startup continues without waiting")
                except Exception:
                    logger.exception(
                        "bigtensorloader: snapshot save FAILED; continuing with the freshly loaded model. "
                        "Next startup retries the snapshot or falls back to fresh load+process."
                    )
            else:
                process_weights_after_loading(model, model_config, target_device)

        return model.eval()
