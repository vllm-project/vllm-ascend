#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# This file is a part of the vllm-ascend project.
#
"""Mock heavy dependencies (torch, vllm, etc.) for ascend_store unit tests.

IMPORTANT: This module MUST be imported before any vllm_ascend or vllm
imports in each test file.

Usage at the top of each test file:
    import tests.ut.distributed.ascend_store._mock_deps  # noqa: F401, E402
"""

import importlib
import importlib.util
import logging
import os
import sys
import types
from dataclasses import dataclass, field, replace
from typing import Any, NamedTuple
from unittest.mock import MagicMock

from prometheus_client import Counter, Gauge, Histogram

# ---------------------------------------------------------------------------
# Mock torch / torch_npu
# ---------------------------------------------------------------------------
if "torch" not in sys.modules and importlib.util.find_spec("torch") is None:
    _torch = types.ModuleType("torch")
    _torch.Tensor = MagicMock  # type: ignore[attr-defined]
    _torch.bool = "bool"  # type: ignore[attr-defined]
    _torch.float16 = "float16"  # type: ignore[attr-defined]
    _torch.float32 = "float32"  # type: ignore[attr-defined]
    _torch.int8 = "int8"  # type: ignore[attr-defined]
    _torch.dtype = str  # type: ignore[attr-defined]
    _torch.zeros = MagicMock(return_value=MagicMock())  # type: ignore[attr-defined]
    _torch.empty = MagicMock()  # type: ignore[attr-defined]
    _torch.uint8 = "uint8"  # type: ignore[attr-defined]
    _torch.sum = MagicMock(return_value=0)  # type: ignore[attr-defined]
    _torch.device = MagicMock()  # type: ignore[attr-defined]
    _torch.distributed = MagicMock()  # type: ignore[attr-defined]
    _npu = MagicMock()
    _npu.Event = MagicMock
    _npu.current_device = MagicMock(return_value=0)
    _npu.set_device = MagicMock()
    _torch.npu = _npu  # type: ignore[attr-defined]
    sys.modules["torch"] = _torch
    sys.modules["torch.distributed"] = _torch.distributed  # type: ignore[attr-defined]

_torch_module = sys.modules.get("torch") or importlib.import_module("torch")
if not hasattr(_torch_module, "npu"):
    _torch_module.npu = MagicMock()  # type: ignore[attr-defined]

if "torch_npu" not in sys.modules:
    sys.modules["torch_npu"] = MagicMock()
    sys.modules["torch_npu._inductor"] = MagicMock()

# ---------------------------------------------------------------------------
# Mock vllm modules
# ---------------------------------------------------------------------------
_MOCK_VLLM_DEPS = importlib.util.find_spec("vllm") is None
_vllm_mock_modules = [
    "vllm",
    "vllm.config",
    "vllm.config.utils",
    "vllm.distributed",
    "vllm.distributed.utils",
    "vllm.distributed.kv_events",
    "vllm.distributed.kv_transfer",
    "vllm.distributed.kv_transfer.kv_connector",
    "vllm.distributed.kv_transfer.kv_connector.factory",
    "vllm.distributed.kv_transfer.kv_connector.v1",
    "vllm.distributed.kv_transfer.kv_connector.v1.mooncake",
    "vllm.distributed.kv_transfer.kv_connector.v1.mooncake.store",
    "vllm.distributed.kv_transfer.kv_connector.v1.mooncake.store.protocol",
    "vllm.distributed.kv_transfer.kv_connector.v1.base",
    "vllm.distributed.kv_transfer.kv_connector.v1.metrics",
    "vllm.distributed.parallel_state",
    "vllm.envs",
    "vllm.forward_context",
    "vllm.logger",
    "vllm.model_executor",
    "vllm.model_executor.model_loader",
    "vllm.model_executor.model_loader.utils",
    "vllm.model_executor.layers.mamba",
    "vllm.model_executor.layers.mamba.mamba_utils",
    "vllm.model_executor.layers",
    "vllm.model_executor.layers.attention",
    "vllm.model_executor.layers.attention_layer_base",
    "vllm.model_executor.layers.linear",
    "vllm.model_executor.layers.quantization",
    "vllm.model_executor.models",
    "vllm.model_executor.models.extract_hidden_states",
    "vllm.model_executor.models.utils",
    "vllm.platforms",
    "vllm.platforms.interface",
    "vllm.utils",
    "vllm.utils.hashing",
    "vllm.utils.math_utils",
    "vllm.utils.torch_utils",
    "vllm.utils.network_utils",
    "vllm.v1",
    "vllm.v1.attention",
    "vllm.v1.attention.backend",
    "vllm.v1.core",
    "vllm.v1.core.block_pool",
    "vllm.v1.core.kv_cache_manager",
    "vllm.v1.core.kv_cache_planning",
    "vllm.v1.core.kv_cache_utils",
    "vllm.v1.core.sched",
    "vllm.v1.core.sched.output",
    "vllm.v1.core.single_type_kv_cache_manager",
    "vllm.v1.kv_cache_interface",
    "vllm.v1.metrics",
    "vllm.v1.metrics.utils",
    "vllm.v1.outputs",
    "vllm.v1.request",
    "vllm.v1.serial_utils",
    "vllm.v1.worker",
    "vllm.v1.worker.mamba_utils",
    "vllm.v1.worker.gpu",
    "vllm.v1.worker.gpu.spec_decode",
    "vllm.v1.worker.gpu.spec_decode.eagle",
    "vllm.v1.worker.gpu.spec_decode.eagle.eagle3_utils",
]
if _MOCK_VLLM_DEPS:
    for _mod_name in _vllm_mock_modules:
        if _mod_name not in sys.modules:
            sys.modules[_mod_name] = MagicMock()
    _lookup_protocol = sys.modules["vllm.distributed.kv_transfer.kv_connector.v1.mooncake.store.protocol"]
    _lookup_protocol.LOOKUP_MSG = b"lookup"  # type: ignore[attr-defined]
    _lookup_protocol.RESET_MSG = b"reset"  # type: ignore[attr-defined]
    _lookup_protocol.RESP_OK = b"\x01"  # type: ignore[attr-defined]
    _lookup_protocol.RESP_ERR = b"\x00"  # type: ignore[attr-defined]
    sys.modules["vllm.v1.worker"].mamba_utils.MambaCopyBuffers = type("MambaCopyBuffers", (), {})

    @dataclass
    class _FakeKVConnectorOutput:
        finished_sending: set[str] | None = None
        finished_recving: set[str] | None = None
        kv_connector_worker_meta: Any = None

    sys.modules["vllm.v1.outputs"].KVConnectorOutput = _FakeKVConnectorOutput  # type: ignore[attr-defined]

if _MOCK_VLLM_DEPS:
    sys.modules["vllm.utils.math_utils"].cdiv = lambda a, b: -(-a // b)  # type: ignore[attr-defined]
    sys.modules["vllm.logger"].logger = logging.getLogger("vllm")  # type: ignore[attr-defined]
    sys.modules["vllm.utils.torch_utils"].get_dtype_size = lambda dtype: (  # type: ignore[attr-defined]
        dtype.itemsize
        if hasattr(dtype, "itemsize")
        else {
            "int8": 1,
            "uint8": 1,
            "float16": 2,
            "bfloat16": 2,
            "float32": 4,
        }[dtype]
    )

_base_mod: Any = (
    sys.modules["vllm.distributed.kv_transfer.kv_connector.v1.base"] if _MOCK_VLLM_DEPS else types.SimpleNamespace()
)
_base_mod.KVConnectorBase_V1 = type(  # type: ignore[attr-defined]
    "KVConnectorBase_V1",
    (),
    {
        "__init__": lambda self, **kw: None,
        "shutdown": lambda self: None,
        "finish_forward": lambda self: None,
        "role": property(lambda self: self._role),
        "bind_connector_metadata": lambda self, metadata: setattr(self, "_connector_metadata", metadata),
        "_get_connector_metadata": lambda self: self._connector_metadata,
    },
)
_base_mod.KVConnectorMetadata = type("KVConnectorMetadata", (), {})  # type: ignore[attr-defined]
_base_mod.KVConnectorWorkerMetadata = type("KVConnectorWorkerMetadata", (), {})  # type: ignore[attr-defined]
_base_mod.KVConnectorRole = MagicMock()  # type: ignore[attr-defined]
_base_mod.KVConnectorRole.SCHEDULER = "SCHEDULER"
_base_mod.KVConnectorRole.WORKER = "WORKER"
_base_mod.SupportsHMA = type("SupportsHMA", (), {})  # type: ignore[attr-defined]


@dataclass
class _MockKVConnectorStats:
    data: dict = field(default_factory=dict)


class _MockKVConnectorPromMetrics:
    def __init__(
        self,
        vllm_config,
        metric_types,
        labelnames,
        per_engine_labelvalues,
    ):
        self._gauge_cls = metric_types[Gauge]
        self._counter_cls = metric_types[Counter]
        self._histogram_cls = metric_types[Histogram]
        self.per_engine_labelvalues = per_engine_labelvalues


_metrics_mod: Any = (
    sys.modules["vllm.distributed.kv_transfer.kv_connector.v1.metrics"] if _MOCK_VLLM_DEPS else types.SimpleNamespace()
)
_metrics_mod.KVConnectorStats = _MockKVConnectorStats
_metrics_mod.KVConnectorPromMetrics = _MockKVConnectorPromMetrics
_metrics_mod.PromMetric = type("PromMetric", (), {})
_metrics_mod.PromMetricT = type("PromMetricT", (), {})

_metrics_utils_mod: Any = sys.modules["vllm.v1.metrics.utils"] if _MOCK_VLLM_DEPS else types.SimpleNamespace()
_metrics_utils_mod.create_metric_per_engine = lambda metric, labelvalues: {
    engine_idx: metric.labels(*values) for engine_idx, values in labelvalues.items()
}

_events_mod: Any = sys.modules["vllm.distributed.kv_events"] if _MOCK_VLLM_DEPS else types.SimpleNamespace()
_events_mod.KVCacheEvent = type("KVCacheEvent", (), {})  # type: ignore[attr-defined]
_events_mod.KVConnectorKVEvents = type("KVConnectorKVEvents", (), {})  # type: ignore[attr-defined]


class _FakeAggregator:
    def __init__(self, *args, **kwargs):
        self._mock = MagicMock()

    def __getattr__(self, name):
        return getattr(self._mock, name)


_events_mod.KVEventAggregator = _FakeAggregator  # type: ignore[attr-defined]
_events_mod.BlockStored = type(  # type: ignore[attr-defined]
    "BlockStored",
    (),
    {"__init__": lambda self, **kwargs: self.__dict__.update(kwargs)},
)

_kv_cache_utils_mod: Any = sys.modules["vllm.v1.core.kv_cache_utils"] if _MOCK_VLLM_DEPS else types.SimpleNamespace()
_kv_cache_utils_mod.BlockHash = bytes  # type: ignore[attr-defined]
_kv_cache_utils_mod.maybe_convert_block_hash = lambda x: x  # type: ignore[attr-defined]


class _FakeKVCacheBlock:
    def __init__(self, block_id=0, **kwargs):
        self.block_id = block_id
        self.__dict__.update(kwargs)


class _FakeKVCacheSpec:
    dcp_sharded = False
    tokens_per_state = 1
    uses_slot_mapping = True

    def __init__(self, block_size=16, **kwargs):
        self.block_size = block_size
        self.__dict__.update(kwargs)

    def __eq__(self, other):
        return type(self) is type(other) and self.__dict__ == getattr(other, "__dict__", {})

    def copy_with_new_block_size(self, block_size):
        return type(self)(**{**self.__dict__, "block_size": block_size})

    @property
    def page_size_bytes(self):
        dtype = getattr(self, "dtype", None)
        size = getattr(dtype, "itemsize", None) or (
            dtype.element_size() if dtype is not None and hasattr(dtype, "element_size") else 1
        )
        return self.block_size * getattr(self, "num_kv_heads", 1) * getattr(self, "head_size", 1) * int(size) * 2


class _FakeAttentionSpec(_FakeKVCacheSpec):
    dcp_sharded = True
    max_tp_shards = None


class _FakeMLAAttentionSpec(_FakeAttentionSpec):
    head_size_v = 0


class _FakeMambaSpec(_FakeKVCacheSpec):
    tp_replicated = False


@dataclass(frozen=True)
class _FakeManagerConfig:
    manager_cls: type
    params: Any


@dataclass(frozen=True)
class _FakeKVCacheLayerConfig:
    manager_config: _FakeManagerConfig
    spec: _FakeKVCacheSpec
    is_draft: bool = False

    @property
    def manager_cls(self):
        return self.manager_config.manager_cls


@dataclass
class _FakeKVCacheGroup:
    kv_cache_specs: dict[str, _FakeKVCacheSpec]
    manager_config: _FakeManagerConfig
    block_size: int
    dcp_sharded: bool = False
    host_resident: bool = False
    enable_kv_transfer: bool = True
    role: str = "default"

    @classmethod
    def from_layers(cls, layer_configs, **kwargs):
        first = next(iter(layer_configs.values()))
        return cls(
            {name: lc.spec for name, lc in layer_configs.items()},
            first.manager_config,
            first.spec.block_size,
            getattr(first.spec, "dcp_sharded", False),
            **kwargs,
        )

    @property
    def layer_names(self):
        return list(self.kv_cache_specs)

    def for_layers(self, layers):
        return replace(self, kv_cache_specs={n: s for n, s in self.kv_cache_specs.items() if n in layers})

    @property
    def page_size_bytes(self):
        return sum(spec.page_size_bytes for spec in self.kv_cache_specs.values())

    @property
    def manager_cls(self):
        return self.manager_config.manager_cls

    @property
    def prefix_cacheable(self):
        return self.manager_cls.prefix_cacheable(self.manager_config)

    @property
    def prefix_replay_tokens(self):
        return self.manager_cls.prefix_replay_tokens(self.manager_config)

    @property
    def sliding_window_reach(self):
        return self.manager_cls.sliding_window_reach(self.manager_config)

    @property
    def uses_slot_mapping(self):
        return self.manager_cls.uses_slot_mapping and any(
            getattr(spec, "uses_slot_mapping", True) for spec in self.kv_cache_specs.values()
        )


class _FakePrefixLookupGroup(NamedTuple):
    manager_config: _FakeManagerConfig
    block_size: int
    group_ids: list[int]

    @property
    def manager_cls(self):
        return self.manager_config.manager_cls


def _fake_prefix_lookup_groups(groups):
    lookups: dict[tuple[Any, ...], _FakePrefixLookupGroup] = {}
    for index, group in enumerate(groups):
        if group.prefix_cacheable:
            key = (group.manager_config, group.block_size, group.dcp_sharded)
            lookups.setdefault(
                key, _FakePrefixLookupGroup(group.manager_config, group.block_size, [])
            ).group_ids.append(index)
    return list(lookups.values())


@dataclass(frozen=True)
class _FakeKVCacheStage:
    bytes_per_block: int
    layers: frozenset[str]


class _FakeKVCacheConfig:
    def __init__(self, num_blocks=1, kv_cache_tensors=None, kv_cache_groups=None, **kwargs):
        self.num_blocks = num_blocks
        self.kv_cache_tensors = kv_cache_tensors or []
        self.kv_cache_groups = kv_cache_groups or []
        self.hash_block_size = self.cache_hit_alignment_tokens = self.prefix_cache_retention_interval = None
        self.hisparse_host_num_blocks = None
        self.__dict__.update(kwargs)


@dataclass
class _FakeKVCacheTensor:
    size: int
    layers: list[str]
    layer_stride: int
    block_stride: int
    offset: int = 0
    host_resident: bool = False


_kv_cache_utils_mod.KVCacheBlock = _FakeKVCacheBlock  # type: ignore[attr-defined]
_kv_cache_utils_mod.BlockHashList = list  # type: ignore[attr-defined]


class _FakeBlockPool:
    def __init__(self, *args, **kwargs):
        self.null_block = _FakeKVCacheBlock(block_id=0)
        self._next_block_id = 1

    def get_new_blocks(self, num_blocks):
        blocks = [_FakeKVCacheBlock(block_id=self._next_block_id + i) for i in range(num_blocks)]
        self._next_block_id += num_blocks
        return blocks


if _MOCK_VLLM_DEPS:
    sys.modules["vllm.v1.core.block_pool"].BlockPool = _FakeBlockPool  # type: ignore[attr-defined]


class _FakeSingleTypeKVCacheManager:
    uses_slot_mapping = True

    @dataclass(frozen=True)
    class Params:
        pass

    def __init__(self, *args, **kwargs):
        self._mock = MagicMock()

    def __getattr__(self, name):
        return getattr(self._mock, name)

    @classmethod
    def config(cls, **params):
        return _FakeManagerConfig(cls, cls.Params(**params))

    @classmethod
    def layer_config(cls, spec, **params):
        return _FakeKVCacheLayerConfig(cls.config(**params), spec)

    @classmethod
    def prefix_cacheable(cls, config):
        return True

    @classmethod
    def prefix_replay_tokens(cls, config):
        return 0

    @classmethod
    def sliding_window_reach(cls, config):
        return 0

    @classmethod
    def reachable_block_mask(cls, *args, **kwargs):
        return None


class _FakeFullAttentionManager(_FakeSingleTypeKVCacheManager):
    pass


class _FakeRSWAManager(_FakeFullAttentionManager):
    @dataclass(frozen=True)
    class Params(_FakeSingleTypeKVCacheManager.Params):
        rswa_window: int


class _FakeSlidingWindowManager(_FakeSingleTypeKVCacheManager):
    @dataclass(frozen=True)
    class Params(_FakeSingleTypeKVCacheManager.Params):
        sliding_window: int
        extra_retained_tokens: int = 0
        bounded_replay: bool = False
        rebuilt_by_replay: bool = False
        same_step_hits: bool = True

    @classmethod
    def prefix_cacheable(cls, config):
        return not (config.params.bounded_replay or config.params.rebuilt_by_replay)

    @classmethod
    def prefix_replay_tokens(cls, config):
        return config.params.sliding_window if config.params.bounded_replay else 0

    @classmethod
    def sliding_window_reach(cls, config):
        return config.params.sliding_window - 1 + config.params.extra_retained_tokens


class _FakeCircularBufferManager(_FakeSingleTypeKVCacheManager):
    uses_slot_mapping = False

    @classmethod
    def prefix_cacheable(cls, config):
        return False


class _FakeMambaManager(_FakeSingleTypeKVCacheManager):
    @dataclass(frozen=True)
    class Params(_FakeSingleTypeKVCacheManager.Params):
        enable_prefix_caching: bool = False
        num_speculative_blocks: int = 0
        num_prefill_checkpoint_blocks: int = 0
        prefill_checkpoint_alignment: int | None = None
        prefill_chunk_alignment: int = 1


_single_type_mod: Any = (
    sys.modules["vllm.v1.core.single_type_kv_cache_manager"] if _MOCK_VLLM_DEPS else types.SimpleNamespace()
)
_single_type_mod.SingleTypeKVCacheManager = _FakeSingleTypeKVCacheManager  # type: ignore[attr-defined]
_single_type_mod.FullAttentionManager = _FakeFullAttentionManager  # type: ignore[attr-defined]
_single_type_mod.RSWAManager = _FakeRSWAManager  # type: ignore[attr-defined]
_single_type_mod.SlidingWindowManager = _FakeSlidingWindowManager  # type: ignore[attr-defined]
_single_type_mod.CircularBufferManager = _FakeCircularBufferManager  # type: ignore[attr-defined]
_single_type_mod.MambaManager = _FakeMambaManager  # type: ignore[attr-defined]
_single_type_mod.HiSparseHostManager = type("HiSparseHostManager", (_FakeFullAttentionManager,), {})
_single_type_mod.HiSparseDeviceManager = type(
    "HiSparseDeviceManager", (_FakeSingleTypeKVCacheManager,), {"prefix_cacheable": classmethod(lambda cls, _: False)}
)

_kv_cache_utils_mod.resolve_dcp_kv_block_size = (  # type: ignore[attr-defined]
    lambda group, dcp_world_size: group.block_size * (dcp_world_size if group.dcp_sharded else 1)
)
_kv_cache_utils_mod.is_mamba_group = lambda group: issubclass(  # type: ignore[attr-defined]
    group.manager_cls, _FakeMambaManager
)
_kv_cache_utils_mod.is_mamba_prefix_caching_group = lambda group: (  # type: ignore[attr-defined]
    isinstance(group.manager_config.params, _FakeMambaManager.Params)
    and group.manager_config.params.enable_prefix_caching
)

_kv_interface_mod: Any = sys.modules["vllm.v1.kv_cache_interface"] if _MOCK_VLLM_DEPS else types.SimpleNamespace()
_kv_interface_mod.KVCacheSpec = _FakeKVCacheSpec  # type: ignore[attr-defined]
_kv_interface_mod.AttentionSpec = _FakeAttentionSpec  # type: ignore[attr-defined]
_kv_interface_mod.MLAAttentionSpec = _FakeMLAAttentionSpec  # type: ignore[attr-defined]
_kv_interface_mod.MambaSpec = _FakeMambaSpec  # type: ignore[attr-defined]
_kv_interface_mod.HiddenStateCacheSpec = type("HiddenStateCacheSpec", (_FakeMLAAttentionSpec,), {})
_kv_interface_mod.HiSparsePageSpec = type("HiSparsePageSpec", (_FakeKVCacheSpec,), {})
_kv_interface_mod.KVQuantMode = types.SimpleNamespace(NONE=0)  # type: ignore[attr-defined]
_kv_interface_mod.SparseCacheRole = types.SimpleNamespace(SPARSE="sparse", INDEXER="indexer")  # type: ignore[attr-defined]
_kv_interface_mod.ManagerConfig = _FakeManagerConfig  # type: ignore[attr-defined]
_kv_interface_mod.KVCacheLayerConfig = _FakeKVCacheLayerConfig  # type: ignore[attr-defined]
_kv_interface_mod.KVCacheGroupRole = types.SimpleNamespace(DEFAULT="default", HISPARSE_INDEXER="hisparse_indexer")  # type: ignore[attr-defined]
_kv_interface_mod.KVCacheGroup = _FakeKVCacheGroup  # type: ignore[attr-defined]
_kv_interface_mod.PrefixLookupGroup = _FakePrefixLookupGroup  # type: ignore[attr-defined]
_kv_interface_mod.prefix_lookup_groups = _fake_prefix_lookup_groups  # type: ignore[attr-defined]
_kv_interface_mod.KVCacheStage = _FakeKVCacheStage  # type: ignore[attr-defined]
_kv_interface_mod.KVCacheConfig = _FakeKVCacheConfig  # type: ignore[attr-defined]
_kv_interface_mod.KVCacheTensor = _FakeKVCacheTensor  # type: ignore[attr-defined]

_sched_output_mod: Any = sys.modules["vllm.v1.core.sched.output"] if _MOCK_VLLM_DEPS else types.SimpleNamespace()
_sched_output_mod.NewRequestData = MagicMock  # type: ignore[attr-defined]

if _MOCK_VLLM_DEPS:
    sys.modules["vllm.envs"].VLLM_RPC_BASE_PATH = "/tmp/vllm_rpc"  # type: ignore[attr-defined]

# ---------------------------------------------------------------------------
# Mock external backends
# ---------------------------------------------------------------------------
for _mod_name in [
    "mooncake",
    "mooncake.engine",
    "mooncake.store",
    "memcache_hybrid",
    "yr",
    "yr.datasystem",
    "yr.datasystem.hetero_client",
    "yr.datasystem.kv_client",
    "yr.datasystem.object_client",
    "zmq",
]:
    if _mod_name not in sys.modules and (_mod_name != "zmq" or importlib.util.find_spec("zmq") is None):
        sys.modules[_mod_name] = MagicMock()

# ---------------------------------------------------------------------------
# Mock vllm_ascend transitive imports
# ---------------------------------------------------------------------------


def _make_pkg(name, path=""):
    mod = types.ModuleType(name)
    mod.__path__ = [path]  # type: ignore[attr-defined]
    mod.__package__ = name  # type: ignore[attr-defined]
    return mod


_vllm_ascend_real_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", "vllm_ascend"))
_vllm_ascend_package_paths = {
    "vllm_ascend": _vllm_ascend_real_path,
    "vllm_ascend.distributed": os.path.join(_vllm_ascend_real_path, "distributed"),
}
for _pkg, _path in _vllm_ascend_package_paths.items():
    if _pkg not in sys.modules:
        sys.modules[_pkg] = _make_pkg(_pkg, _path)

if _MOCK_VLLM_DEPS and "vllm_ascend._build_info" not in sys.modules:
    # Standalone CPU tests have no wheel-generated hardware build metadata.
    _build_info = types.ModuleType("vllm_ascend._build_info")
    _build_info.__device_type__ = "A2"  # type: ignore[attr-defined]
    sys.modules["vllm_ascend._build_info"] = _build_info

# mooncake_backend imports get_global_rank from the real
# vllm_ascend.distributed.parallel_state, whose import chain pulls in vllm.
# Only mock it when vllm is absent; otherwise keep the real module so the
# mock does not leak into other UTs collected in the same process.
if _MOCK_VLLM_DEPS:
    _distributed_utils = types.ModuleType("vllm_ascend.distributed.utils")
    _distributed_utils.all_gather_async = MagicMock()  # type: ignore[attr-defined]
    sys.modules["vllm_ascend.distributed.utils"] = _distributed_utils

    _ascend_parallel_state = _make_pkg("vllm_ascend.distributed.parallel_state")
    _ascend_parallel_state.get_global_rank = MagicMock(return_value=0)  # type: ignore[attr-defined]
    _ascend_parallel_state.get_p_tp_group = MagicMock()  # type: ignore[attr-defined]
    sys.modules["vllm_ascend.distributed.parallel_state"] = _ascend_parallel_state

_kv_transfer_real_path = os.path.join(_vllm_ascend_real_path, "distributed", "kv_transfer")
if _MOCK_VLLM_DEPS:
    _kv_transfer_init = _make_pkg("vllm_ascend.distributed.kv_transfer", _kv_transfer_real_path)
    _kv_transfer_init.register_connector = MagicMock()  # type: ignore[attr-defined]
    sys.modules["vllm_ascend.distributed.kv_transfer"] = _kv_transfer_init
else:
    # Preserve the real registration entry point when vLLM is installed. This
    # helper is imported while pytest collects the ascend_store tests, so
    # replacing the package here would leak a MagicMock into later KV-transfer
    # tests in the same CPU-UT process.
    _kv_transfer_init = importlib.import_module("vllm_ascend.distributed.kv_transfer")

if _MOCK_VLLM_DEPS:
    # Ascend-store tests import the Mooncake backend, which imports this module.
    # Without vLLM there is no real engine to load, so keep the import stubbed.
    _kv_utils_pkg = _make_pkg(
        "vllm_ascend.distributed.kv_transfer.utils",
        os.path.join(_kv_transfer_real_path, "utils"),
    )
    sys.modules["vllm_ascend.distributed.kv_transfer.utils"] = _kv_utils_pkg
    sys.modules["vllm_ascend.distributed.kv_transfer.utils.mooncake_transfer_engine"] = MagicMock()
    # cache_planner imports get_ascend_store_extra_config from the real utils
    # module; expose it off the stub so the real submodule can load lazily.
    _kv_utils_pkg.get_ascend_store_extra_config = MagicMock(return_value={})  # type: ignore[attr-defined]

_kv_pool_pkg = _make_pkg(
    "vllm_ascend.distributed.kv_transfer.kv_pool",
    os.path.join(_kv_transfer_real_path, "kv_pool"),
)
sys.modules["vllm_ascend.distributed.kv_transfer.kv_pool"] = _kv_pool_pkg

_ascend_store_real_path = os.path.join(
    os.path.dirname(__file__),
    "..",
    "..",
    "..",
    "..",
    "vllm_ascend",
    "distributed",
    "kv_transfer",
    "kv_pool",
    "ascend_store",
)
_ascend_store_pkg = _make_pkg(
    "vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store",
    os.path.abspath(_ascend_store_real_path),
)
sys.modules["vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store"] = _ascend_store_pkg

_backend_pkg = _make_pkg(
    "vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend",
    os.path.join(os.path.abspath(_ascend_store_real_path), "backend"),
)
sys.modules["vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend"] = _backend_pkg

# Execute the real backend/__init__.py inside the stub package so that
# backend_map always stays in sync with the source of truth. The stub
# package shadows the real package for these tests; without this, any
# ``from ...backend import backend_map`` in the real modules would fail
# with ImportError under the stub. (Submodules such as
# backend.memcache_backend resolve through the stub package's __path__ and
# need no special casing.)
# Scheduler tests mock create_scheduler_client on real backend classes;
# worker tests patch pool_worker.importlib locally. Do NOT install fake
# backend modules in sys.modules or globally wrap import_module here:
# test_backend.py imports the real backend classes and also relies on
# ``mock.patch`` (which itself calls importlib.import_module) resolving
# those real modules.
_backend_init_path = os.path.join(_backend_pkg.__path__[0], "__init__.py")  # type: ignore[attr-defined]
with open(_backend_init_path, encoding="utf-8") as _backend_init_file:
    exec(compile(_backend_init_file.read(), _backend_init_path, "exec"), vars(_backend_pkg))  # type: ignore[arg-type]

if "vllm_ascend.utils" not in sys.modules or not hasattr(sys.modules["vllm_ascend.utils"], "AscendDeviceType"):
    _ascend_utils = MagicMock()
    _ascend_utils.AscendDeviceType = MagicMock()
    _ascend_utils.get_ascend_device_type = MagicMock()
    sys.modules["vllm_ascend.utils"] = _ascend_utils

# NOTE: vllm_ascend.{ascend_config, attention_fence} and their helpers
# (get_ascend_config, AttentionLoadGate, ...) are intentionally NOT
# mocked here. Doing so by mutating these real modules leaks into every other
# UT in the same pytest session (breaking test_ascend_config / test_platform,
# which collect after ascend_store and bind the polluted symbols at import).
# These helpers are mocked per-test, scoped to the ascend_store tests only,
# via the autouse fixture in tests/ut/conftest.py.
