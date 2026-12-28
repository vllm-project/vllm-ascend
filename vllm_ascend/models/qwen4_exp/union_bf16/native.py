"""One canonical process-local owner for signed native resources and device handles."""

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from threading import RLock

_LOCK = RLock()
_HOSTS = {}
_HANDLES = {}
_RETAINED = []


@dataclass(frozen=True)
class DeviceAssets:
    handles: object
    core_count: int


class TorchBackend:
    @property
    def registration_key(self):
        return ("torch-ops", os.getpid())

    def __init__(self):
        self.torch = None

    def initialize(self, device, soc):
        import torch
        import torch_npu

        from vllm_ascend.device.hardware import device_type_from_runtime_soc, device_type_from_soc_version
        from vllm_ascend.ops.triton.triton_utils import get_aicore_num, init_device_properties_triton

        if torch.npu.is_current_stream_capturing():
            raise RuntimeError("native initialization forbidden during capture")
        if torch.npu.current_device() != device:
            raise RuntimeError("caller must select explicit current device before native initialization")
        if device_type_from_runtime_soc(torch_npu.npu.get_soc_version()) != device_type_from_soc_version(soc):
            raise RuntimeError("native SOC mismatch")
        init_device_properties_triton()
        self.torch = torch
        return int(get_aicore_num())

    def is_capturing(self):
        if self.torch is None:
            raise RuntimeError("native backend not initialized")
        return bool(self.torch.npu.is_current_stream_capturing())

    def registered_namespace(self, namespace):
        try:
            self.torch._C._dispatch_find_schema_or_throw(namespace + "::load", "")
            return True
        except RuntimeError:
            return False

    def load_library(self, path):
        self.torch.ops.load_library(path)

    def call(self, namespace, function, *args):
        return getattr(getattr(self.torch.ops, namespace), function)(*args)


def validate_schema(manifest):
    expected = {
        "qwen4_union_bf16_attention_native": (
            "baseline_attention_host",
            {"baseline_attention": ["baseline_attention"]},
        ),
        "qwen4_union_bf16_metadata_native": (
            "baseline_metadata_host",
            {
                "baseline_metadata": ["baseline_metadata"],
                "D_metadata_R5": ["D_metadata_R5"],
                "D_logical_fast_R2": ["D_logical_fast_R2"],
            },
        ),
        "qwen4_g1_attention_r1_private": ("G1_host", {"G1": ["G1_split", "G1_merge"]}),
    }
    optional = {
        "qwen4_union_meta_pieces_only_private": (
            "P_metadata_host",
            {"P_metadata_logical_R5": ["P_metadata_logical_R5"]},
        ),
        "qwen4_union_n128_pieces_private": (
            "P_Lookahead2_host",
            {"P_Lookahead2": ["P_Lookahead2", "P_builder_load_dependency"]},
        ),
    }
    namespaces = {family["namespace"] for family in manifest.get("families", [])}
    if namespaces.intersection(optional):
        expected.update(optional)
    actual = {f["namespace"]: (f["host"], f["loads"]) for f in manifest.get("families", [])}
    if (
        manifest.get("schema_version") != 1
        or manifest.get("arch") != "dav-2201"
        or actual != expected
        or len(manifest.get("families", [])) != len(expected)
    ):
        raise ValueError("native family/schema mismatch")
    required = set()
    for host, loads in expected.values():
        required.add(host)
        for roles in loads.values():
            required.update(roles)
    if set(manifest.get("files", {})) != required or len(required) not in (9, 14):
        raise ValueError("native resource roles mismatch")
    for role, abi in {
        "P_metadata_logical_R5": 128,
        "P_Lookahead2": 136,
        "D_metadata_R5": 120,
        "D_logical_fast_R2": 120,
        "G1_split": 120,
        "G1_merge": 32,
    }.items():
        if role not in manifest["files"]:
            continue
        if manifest["files"][role].get("abi_bytes") != abi:
            raise ValueError("native ABI mismatch: " + role)


def device_index(device):
    if type(device) is int:
        index = device
    elif isinstance(device, str) and device.startswith("npu:"):
        index = int(device.split(":", 1)[1])
    else:
        index = getattr(device, "index", None)
    if type(index) is not int or index < 0:
        raise ValueError("explicit nonnegative device index required")
    return index


class NativeAssets:
    def __init__(self, package_root=None, *, backend=None):
        self.root = (Path(package_root) if package_root is not None else Path(__file__).parent).resolve()
        self.backend = backend if backend is not None else TorchBackend()
        self._devices = {}
        self._manifest = None

    def verify(self):
        manifest = json.loads((self.root / "assets/manifest.json").read_text())
        validate_schema(manifest)
        paths = {}
        for role, item in manifest["files"].items():
            relative = Path(item["path"])
            if relative.is_absolute() or ".." in relative.parts:
                raise ValueError("nonportable resource path")
            p = (self.root / relative).resolve()
            if not p.is_relative_to(self.root):
                raise ValueError("resource symlink escapes package")
            if hashlib.sha256(p.read_bytes()).hexdigest() != item["sha256"]:
                raise ValueError("native hash mismatch: " + role)
            paths[role] = str(p)
        return manifest, paths

    def initialize(self, device):
        index = device_index(device)
        if index in self._devices:
            return self._devices[index]
        with _LOCK:
            if index in self._devices:
                return self._devices[index]
            manifest, paths = self.verify()  # complete verification precedes any library registration
            cores = self.backend.initialize(index, manifest["soc"])
            if cores < 1:
                raise ValueError("invalid physical core count")
            key = getattr(self.backend, "registration_key", id(self.backend))
            handles = {}
            probe = getattr(self.backend, "registered_namespace", None)
            if probe is not None:
                for f in manifest["families"]:
                    if (key, f["namespace"]) not in _HOSTS and probe(f["namespace"]):
                        raise RuntimeError(
                            "preexisting native namespace is not owned; use a fresh cold worker: " + f["namespace"]
                        )
            for family in manifest["families"]:
                namespace = family["namespace"]
                host = family["host"]
                host_sha = manifest["files"][host]["sha256"]
                hk = (key, namespace)
                previous = _HOSTS.get(hk)
                if previous is not None and previous["sha256"] != host_sha:
                    raise RuntimeError("host namespace already registered with different binary: " + namespace)
                if previous is None:
                    self.backend.load_library(paths[host])
                    _HOSTS[hk] = {"sha256": host_sha, "path": paths[host]}
                    _RETAINED.append(self)
                for role, elfroles in family["loads"].items():
                    signature = tuple(manifest["files"][r]["sha256"] for r in elfroles)
                    cache_key = (key, namespace, signature, index)
                    if cache_key not in _HANDLES:
                        _HANDLES[cache_key] = int(
                            self.backend.call(namespace, "load", *[paths[r] for r in elfroles], index)
                        )
                    handles[role] = _HANDLES[cache_key]
            state = DeviceAssets(dict(handles), cores)
            self._manifest = manifest
            self._devices[index] = state
            return state

    def state(self, device):
        index = device_index(device)
        if index not in self._devices:
            raise RuntimeError("initialize native assets before forward/capture")
        return self._devices[index]

    def core_count(self, device):
        return self.state(device).core_count

    def handle(self, role, device):
        return self.state(device).handles[role]

    def is_capturing(self):
        return self.backend.is_capturing()

    def launch_metadata(
        self, role, groups, positions, owners, lengths, table, physical, masks, counts, *, num_pages, cores, aux=None
    ):
        handle = self.handle(role, groups.device)
        if role == "P_metadata_logical_R5":
            if aux is None:
                raise ValueError("P fused metadata requires aux output")
            return self.backend.call(
                "qwen4_union_meta_pieces_only_private",
                "launch",
                groups,
                positions,
                owners,
                lengths,
                table,
                physical,
                masks,
                counts,
                aux,
                num_pages,
                cores,
                handle,
            )
        if role not in ("D_metadata_R5", "D_logical_fast_R2", "baseline_metadata") or aux is not None:
            raise ValueError("metadata role/ABI mismatch")
        return self.backend.call(
            "qwen4_union_bf16_metadata_native",
            "launch",
            groups,
            positions,
            owners,
            lengths,
            table,
            physical,
            masks,
            counts,
            num_pages,
            cores,
            handle,
        )

    def launch_reader(
        self,
        role,
        query,
        key_cache,
        physical,
        masks,
        counts,
        aux,
        scores,
        probability,
        contribution,
        output,
        *,
        tasks,
        cores,
        kv_heads,
        head_tiles,
        rows,
        query_heads,
        page_stride,
        query_row_stride,
        query_head_stride,
    ):
        if role != "P_Lookahead2":
            raise ValueError("unknown pieces reader role")
        return self.backend.call(
            "qwen4_union_n128_pieces_private",
            "launch",
            query,
            key_cache,
            physical,
            masks,
            counts,
            aux,
            scores,
            probability,
            contribution,
            output,
            tasks,
            cores,
            kv_heads,
            head_tiles,
            rows,
            query_heads,
            page_stride,
            query_row_stride,
            query_head_stride,
            self.handle(role, query.device),
        )

    def launch_baseline(
        self,
        query,
        key_cache,
        physical,
        masks,
        counts,
        scores,
        probability,
        contribution,
        output,
        *,
        tasks,
        cores,
        kv_heads,
        head_tiles,
        rows,
        query_heads,
        page_stride,
        query_row_stride,
        query_head_stride,
    ):
        return self.backend.call(
            "qwen4_union_bf16_attention_native",
            "launch",
            query,
            key_cache,
            physical,
            masks,
            counts,
            scores,
            probability,
            contribution,
            output,
            tasks,
            cores,
            kv_heads,
            head_tiles,
            rows,
            query_heads,
            page_stride,
            query_row_stride,
            query_head_stride,
            self.handle("baseline_attention", query.device),
        )

    def launch_g1(self, query, key_cache, physical, masks, counts, output, scratch, *, splits=24):
        if splits != 24:
            raise ValueError("selected G1 policy requires frozen split24")
        return self.backend.call(
            "qwen4_g1_attention_r1_private",
            "launch",
            query,
            key_cache,
            physical,
            masks,
            counts,
            scratch["scores"],
            scratch["probability"],
            scratch["contribution"],
            scratch["partials"],
            output,
            splits,
            self.handle("G1", query.device),
        )

    def build_pieces(self, physical, masks, counts, aux, *, cores):
        return self.backend.call(
            "qwen4_union_n128_pieces_private",
            "build",
            physical,
            masks,
            counts,
            aux,
            cores,
            self.handle("P_Lookahead2", physical.device),
        )

    def receipt(self, device):
        s = self.state(device)
        return {
            "device": device_index(device),
            "core_count": s.core_count,
            "roles": list(s.handles),
            "asset_sha256": {k: v["sha256"] for k, v in self._manifest["files"].items()},
            "initialized": True,
        }
