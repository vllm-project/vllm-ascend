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
from __future__ import annotations

import sys
import weakref
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import timedelta
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, call

import pytest

_WORKTREE_ROOT = Path(__file__).resolve().parents[5]
_PATCH_MODULE_PATH = _WORKTREE_ROOT / "vllm_ascend/patch/worker/patch_distributed.py"
_PATCH_MODULE_NAME = "vllm_ascend.patch.worker.patch_distributed"
_REGISTRY_MODULE_PATH = _WORKTREE_ROOT / "vllm_ascend/patch/worker/_hccl_pg_registry.py"
_REGISTRY_MODULE_NAME = "vllm_ascend.patch.worker._hccl_pg_registry"


class FakeBackend(str):
    pass


class FakeTensor:
    def __init__(self, shape: tuple[int, ...]):
        self._shape = shape

    def dim(self) -> int:
        return len(self._shape)

    def size(self) -> tuple[int, ...]:
        return self._shape


class FakeProcessGroup:
    def __init__(
        self,
        backend: str,
        ranks: tuple[int, ...],
        sequence: int,
        pg_options: object | None = None,
    ):
        self.backend = backend
        self.ranks = ranks
        self.sequence = sequence
        self.pg_options = pg_options


@dataclass
class RealisticFakeHcclOptions:
    backend: str = "hccl"
    global_ranks_in_group: list[int] | tuple[int, ...] = ()
    group_id: str = ""
    group_name: str = ""
    hccl_config: dict[str, int] | None = None
    is_high_priority_stream: bool = False
    op_timeout: object = timedelta(seconds=10)


def _load_module(module_name: str, module_path: Path) -> Any:
    spec = spec_from_file_location(module_name, str(module_path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to load module spec for {module_name}")
    module = module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


@contextmanager
def _load_patch_distributed_module():
    non_group_member = object()
    new_group_calls: list[dict[str, object]] = []
    destroy_process_group = MagicMock()
    destroy_distributed_environment = MagicMock(name="destroy_distributed_environment")
    get_rank = MagicMock(return_value=0)
    current_device = MagicMock(return_value="npu:0")
    communicator_instances: list[object] = []
    unique_name_counter = {"value": 0}
    sequence_counter = {"value": 0}
    registered_groups = {}
    shared_hccl_options = {"hccl_config": {"hccl_buffer_size": 200}}

    torch_module: Any = ModuleType("torch")
    torch_distributed: Any = ModuleType("torch.distributed")
    torch_distributed_c10d: Any = ModuleType("torch.distributed.distributed_c10d")

    def new_group(ranks, backend, pg_options=None, timeout=None):
        backend_name = str(backend)
        new_group_calls.append(
            {
                "ranks": tuple(ranks),
                "backend": backend_name,
                "pg_options": pg_options,
                "timeout": timeout,
            }
        )
        if get_rank() not in ranks:
            return non_group_member
        handle = FakeProcessGroup(
            backend=backend_name,
            ranks=tuple(ranks),
            sequence=sequence_counter["value"],
            pg_options=pg_options,
        )
        sequence_counter["value"] += 1
        return handle

    class GroupMember:
        NON_GROUP_MEMBER = non_group_member

    torch_distributed.Backend = FakeBackend
    torch_distributed.ProcessGroup = FakeProcessGroup
    torch_distributed.get_rank = get_rank
    torch_distributed.get_world_size = lambda group=None: 2
    torch_distributed.new_group = new_group
    torch_distributed.destroy_process_group = destroy_process_group
    torch_distributed.distributed_c10d = torch_distributed_c10d
    torch_distributed_c10d.GroupMember = GroupMember

    torch_module.Tensor = FakeTensor
    torch_module.device = str
    torch_module.distributed = torch_distributed
    torch_module.equal = lambda lhs, rhs: lhs is rhs
    torch_module.randn = lambda *shape: FakeTensor(shape)
    torch_module.npu = SimpleNamespace(current_device=current_device)
    torch_module.inference_mode = lambda: (lambda fn: fn)
    torch_module.int32 = "int32"
    torch_module.zeros = lambda *shape, **kwargs: SimpleNamespace(shape=shape, copy_=lambda *a, **k: None)

    vllm_module: Any = ModuleType("vllm")
    vllm_module.__path__ = []  # make "import vllm.logger" treat vllm as a package
    vllm_distributed: Any = ModuleType("vllm.distributed")
    parallel_state_module: Any = ModuleType("vllm.distributed.parallel_state")
    vllm_logger_module: Any = ModuleType("vllm.logger")
    vllm_logger_module.logger = MagicMock()

    class BaseGroupCoordinator:
        pass

    def _get_unique_name(group_name: str) -> str:
        unique_name_counter["value"] += 1
        return f"{group_name}-{unique_name_counter['value']}"

    def _register_group(group):
        registered_groups[group.unique_name] = weakref.ref(group)

    parallel_state_module.GroupCoordinator = BaseGroupCoordinator
    parallel_state_module._get_unique_name = _get_unique_name
    parallel_state_module._register_group = MagicMock(side_effect=_register_group)
    parallel_state_module._groups = registered_groups
    parallel_state_module.destroy_distributed_environment = destroy_distributed_environment

    def apply_to_device_comms(action):
        for group_ref in list(registered_groups.values()):
            group = group_ref()
            if group is not None and group.device_communicator is not None:
                action(group.device_communicator)

    parallel_state_module._apply_to_device_comms = apply_to_device_comms

    shm_broadcast_module: Any = ModuleType("vllm.distributed.device_communicators.shm_broadcast")

    class MessageQueue:
        create_from_process_group = MagicMock(side_effect=lambda group, *_: SimpleNamespace(group=group))

    shm_broadcast_module.MessageQueue = MessageQueue

    vllm_distributed.parallel_state = parallel_state_module
    vllm_distributed.destroy_distributed_environment = destroy_distributed_environment
    vllm_module.distributed = vllm_distributed

    vllm_ascend_module: Any = ModuleType("vllm_ascend")
    vllm_ascend_module.__path__ = []
    vllm_ascend_patch: Any = ModuleType("vllm_ascend.patch")
    vllm_ascend_patch_worker: Any = ModuleType("vllm_ascend.patch.worker")
    vllm_ascend_distributed: Any = ModuleType("vllm_ascend.distributed")
    vllm_ascend_device_communicators: Any = ModuleType("vllm_ascend.distributed.device_communicators")
    npu_communicator_module: Any = ModuleType("vllm_ascend.distributed.device_communicators.npu_communicator")
    utils_module: Any = ModuleType("vllm_ascend.utils")
    ascend_config_module: Any = ModuleType("vllm_ascend.ascend_config")
    mxfp8_module: Any = ModuleType("vllm_ascend.distributed.device_communicators.mxfp8_all_reduce")
    quantized_module: Any = ModuleType("vllm_ascend.distributed.device_communicators.int8_all_reduce")
    distributed_utils: Any = ModuleType("vllm.distributed.utils")
    distributed_utils.get_cpu_distributed_timeout_or_none = lambda: None

    base_communicator_module: Any = ModuleType("vllm.distributed.device_communicators.base_device_communicator")

    class BaseDeviceCommunicator:
        def __init__(self, cpu_group, device, device_group, unique_name, **kwargs):
            self.cpu_group = cpu_group
            self.device_group = device_group
            self.unique_name = unique_name
            self.checkpoint_prepare = MagicMock()

    base_communicator_module.DeviceCommunicatorBase = BaseDeviceCommunicator

    utils_module.create_hccl_pg_options = MagicMock(return_value=shared_hccl_options)
    utils_module.SLEEP_LIFECYCLE_ANCHOR_GROUP_NAME = "sleep_lifecycle_anchor"
    ascend_config_module.get_ascend_config = MagicMock(
        return_value=SimpleNamespace(
            quantized_all_reduce_config=SimpleNamespace(enable=False, quant_dtype="int8", min_numel=1)
        )
    )
    mxfp8_module.Mxfp8AllReduce = MagicMock()
    quantized_module.QuantizedAllReduce = MagicMock()

    vllm_ascend_module.patch = vllm_ascend_patch
    vllm_ascend_patch.worker = vllm_ascend_patch_worker
    vllm_ascend_module.distributed = vllm_ascend_distributed
    vllm_ascend_distributed.device_communicators = vllm_ascend_device_communicators

    modules = {
        "torch": torch_module,
        "torch.distributed": torch_distributed,
        "torch.distributed.distributed_c10d": torch_distributed_c10d,
        "vllm": vllm_module,
        "vllm.logger": vllm_logger_module,
        "vllm.distributed": vllm_distributed,
        "vllm.distributed.parallel_state": parallel_state_module,
        "vllm.distributed.device_communicators.base_device_communicator": base_communicator_module,
        "vllm.distributed.device_communicators.shm_broadcast": shm_broadcast_module,
        "vllm.distributed.utils": distributed_utils,
        "vllm_ascend": vllm_ascend_module,
        "vllm_ascend.ascend_config": ascend_config_module,
        "vllm_ascend.patch": vllm_ascend_patch,
        "vllm_ascend.patch.worker": vllm_ascend_patch_worker,
        "vllm_ascend.distributed": vllm_ascend_distributed,
        "vllm_ascend.distributed.device_communicators": (vllm_ascend_device_communicators),
        "vllm_ascend.distributed.device_communicators.npu_communicator": (npu_communicator_module),
        "vllm_ascend.distributed.device_communicators.mxfp8_all_reduce": mxfp8_module,
        "vllm_ascend.distributed.device_communicators.int8_all_reduce": quantized_module,
        "vllm_ascend.utils": utils_module,
    }

    lifecycle_name = "vllm_ascend.distributed.device_communicators.hccl_lifecycle"
    modules[lifecycle_name] = ModuleType(lifecycle_name)
    previous_modules = {name: sys.modules.get(name) for name in modules}
    previous_patch_module = sys.modules.get(_PATCH_MODULE_NAME)
    previous_registry_module = sys.modules.get(_REGISTRY_MODULE_NAME)
    try:
        sys.modules.update(modules)
        sys.modules.pop(_PATCH_MODULE_NAME, None)
        sys.modules.pop(_REGISTRY_MODULE_NAME, None)
        lifecycle_module = _load_module(
            lifecycle_name, _WORKTREE_ROOT / "vllm_ascend/distributed/device_communicators/hccl_lifecycle.py"
        )
        communicator_name = "vllm_ascend.distributed.device_communicators.npu_communicator"
        npu_communicator_module = _load_module(
            communicator_name, _WORKTREE_ROOT / "vllm_ascend/distributed/device_communicators/npu_communicator.py"
        )
        real_communicator = npu_communicator_module.NPUCommunicator

        class TrackedNPUCommunicator(real_communicator):
            def __init__(self, **kwargs):
                super().__init__(**kwargs)
                self.init_kwargs = kwargs
                self.destroy = MagicMock(wraps=self.destroy)
                communicator_instances.append(self)

        npu_communicator_module.NPUCommunicator = TrackedNPUCommunicator
        registry_module = _load_module(_REGISTRY_MODULE_NAME, _REGISTRY_MODULE_PATH)
        patch_module = _load_module(_PATCH_MODULE_NAME, _PATCH_MODULE_PATH)
        yield SimpleNamespace(
            module=patch_module,
            lifecycle_module=lifecycle_module,
            registry_module=registry_module,
            torch=torch_module,
            distributed=torch_distributed,
            parallel_state_module=parallel_state_module,
            original_apply_to_device_comms=apply_to_device_comms,
            utils_module=utils_module,
            new_group_calls=new_group_calls,
            destroy_process_group=destroy_process_group,
            destroy_distributed_environment=destroy_distributed_environment,
            get_rank=get_rank,
            current_device=current_device,
            communicator_instances=communicator_instances,
            non_group_member=non_group_member,
            Backend=FakeBackend,
            vllm_distributed=vllm_distributed,
        )
    finally:
        if previous_patch_module is None:
            sys.modules.pop(_PATCH_MODULE_NAME, None)
        else:
            sys.modules[_PATCH_MODULE_NAME] = previous_patch_module
        if previous_registry_module is None:
            sys.modules.pop(_REGISTRY_MODULE_NAME, None)
        else:
            sys.modules[_REGISTRY_MODULE_NAME] = previous_registry_module
        for name, previous in previous_modules.items():
            if previous is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = previous


@pytest.fixture
def module_env():
    with _load_patch_distributed_module() as env:
        yield env


def _make_group(
    module_env,
    *,
    group_ranks: list[list[int]] | None = None,
    local_rank: int = 0,
    backend: str | FakeBackend = "hccl",
    use_device_communicator: bool = False,
    use_message_queue_broadcaster: bool = False,
    group_name: str | None = None,
):
    return module_env.module.GroupCoordinatorPatch(
        group_ranks=group_ranks or [[0, 1]],
        local_rank=local_rank,
        torch_distributed_backend=backend,
        use_device_communicator=use_device_communicator,
        use_message_queue_broadcaster=use_message_queue_broadcaster,
        group_name=group_name,
    )


def _calls_with_backend(module_env, backend: str) -> list[dict[str, object]]:
    return [call_entry for call_entry in module_env.new_group_calls if call_entry["backend"] == backend]


def test_group_coordinator_is_patched(module_env):
    assert module_env.parallel_state_module.GroupCoordinator is module_env.module.GroupCoordinatorPatch


def test_group_coordinator_preserves_backend_for_inherited_helpers(module_env):
    coordinator = _make_group(module_env, backend="hccl")

    assert coordinator.torch_distributed_backend == "hccl"
    assert "make_sibling_device_group" not in type(coordinator).__dict__


def test_cpu_group_receives_configured_timeout(module_env):
    # A long weight load synchronizes on the Gloo CPU group. Without the
    # configured timeout the group falls back to the 30 minute default.
    timeout = timedelta(seconds=7200)
    module_env.module.get_cpu_distributed_timeout_or_none = lambda: timeout

    _make_group(module_env)

    [cpu_group_call] = _calls_with_backend(module_env, "gloo")
    assert cpu_group_call["timeout"] == timeout


def test_same_hccl_group_reuses_device_pg_once(module_env):
    first = _make_group(
        module_env,
        backend=module_env.Backend("hccl"),
        group_name="tp",
    )
    second = _make_group(module_env, backend="hccl", group_name="world")

    hccl_calls = _calls_with_backend(module_env, "hccl")
    gloo_calls = _calls_with_backend(module_env, "gloo")

    assert len(hccl_calls) == 1
    assert len(gloo_calls) == 2
    assert first.device_group is second.device_group


def test_same_hccl_group_reuses_with_realistic_options_object(module_env):
    module_env.utils_module.create_hccl_pg_options.return_value = RealisticFakeHcclOptions(
        hccl_config={"hccl_buffer_size": 200}
    )

    first = _make_group(module_env, backend="hccl", group_name="tp")
    second = _make_group(module_env, backend="hccl", group_name="world")

    hccl_calls = _calls_with_backend(module_env, "hccl")
    gloo_calls = _calls_with_backend(module_env, "gloo")

    assert len(hccl_calls) == 1
    assert len(gloo_calls) == 2
    assert first.device_group is second.device_group


def test_eplb_stays_isolated_from_ep_even_when_pg_options_match(module_env):
    first = _make_group(module_env, group_name="ep")
    second = _make_group(module_env, group_name="eplb")

    hccl_calls = _calls_with_backend(module_env, "hccl")

    assert len(hccl_calls) == 2
    assert first.device_group is not second.device_group


def test_mc2_stays_isolated_from_ep_even_when_pg_options_match(module_env):
    first = _make_group(module_env, group_name="ep")
    second = _make_group(module_env, group_name="mc2")

    hccl_calls = _calls_with_backend(module_env, "hccl")

    assert len(hccl_calls) == 2
    assert first.device_group is not second.device_group


def test_groups_stay_separate_from_ep_when_pg_options_differ(module_env):
    default_hccl_pg_options = module_env.utils_module.create_hccl_pg_options.return_value

    def fake_create_hccl_pg_options(group_name: str):
        if group_name == "custom_group":
            return {"hccl_config": {"hccl_buffer_size": 512}}
        return default_hccl_pg_options

    module_env.utils_module.create_hccl_pg_options.side_effect = fake_create_hccl_pg_options

    first = _make_group(module_env, group_name="ep")
    second = _make_group(module_env, group_name="custom_group")

    hccl_calls = _calls_with_backend(module_env, "hccl")

    assert len(hccl_calls) == 2
    assert first.device_group is not second.device_group


def test_unknown_groups_share_by_default_when_ranks_and_options_match(module_env):
    first = _make_group(module_env, group_name="fc3_quant_x")
    second = _make_group(module_env, group_name="fc3_quant_y")

    hccl_calls = _calls_with_backend(module_env, "hccl")

    assert module_env.module._resolve_reuse_domain("fc3_quant_x:0") == "shared"
    assert len(hccl_calls) == 1
    assert first.device_group is second.device_group


def test_hccl_pg_options_are_recreated_for_each_group_ranks_entry(module_env):
    _make_group(
        module_env,
        group_ranks=[[0], [1]],
        group_name="tp",
    )

    assert module_env.utils_module.create_hccl_pg_options.call_count == 2


def test_destroy_releases_all_acquired_keys_in_reverse_order(module_env):
    group = _make_group(
        module_env,
        group_ranks=[[0, 1], [2, 3]],
        group_name="tp",
        use_device_communicator=True,
        use_message_queue_broadcaster=True,
    )
    release_mock = MagicMock(wraps=module_env.module._HCCL_PG_REGISTRY.release)
    module_env.module._HCCL_PG_REGISTRY.release = release_mock

    cpu_group = group.cpu_group
    shared_device_group = group.device_group
    communicator = group.device_communicator
    acquired_keys = list(group._acquired_hccl_keys)

    destroy_order = []
    communicator.destroy.side_effect = lambda: destroy_order.append("communicator")
    module_env.destroy_process_group.side_effect = lambda group: destroy_order.append(group)

    group.destroy()
    group.destroy()

    assert len(acquired_keys) == 2
    assert release_mock.call_args_list == [call(acquired_keys[1]), call(acquired_keys[0])]
    assert module_env.destroy_process_group.call_args_list == [call(shared_device_group), call(cpu_group)]
    assert destroy_order == ["communicator", shared_device_group, cpu_group]
    assert group.device_communicator is None
    assert group.mq_broadcaster is None
    assert not hasattr(group, "cpu_group")
    assert not hasattr(group, "device_group")
    assert group._acquired_hccl_keys == []


def test_failed_cpu_group_init_rolls_back_acquired_hccl_keys(module_env):
    original_new_group = module_env.distributed.new_group
    release_mock = MagicMock(wraps=module_env.module._HCCL_PG_REGISTRY.release)
    module_env.module._HCCL_PG_REGISTRY.release = release_mock

    def failing_new_group(ranks, backend, pg_options=None, timeout=None):
        if str(backend) == "gloo":
            raise RuntimeError("gloo failed")
        return original_new_group(ranks, backend, pg_options, timeout)

    module_env.distributed.new_group = failing_new_group
    hccl_key = module_env.registry_module.make_hccl_pg_key(
        [0, 1],
        "hccl",
        module_env.utils_module.create_hccl_pg_options.return_value,
        reuse_domain="shared",
    )

    with pytest.raises(RuntimeError, match="gloo failed"):
        _make_group(
            module_env,
            group_ranks=[[0, 1]],
            group_name="tp",
        )

    assert release_mock.call_args_list == [call(hccl_key)]
    assert module_env.module._HCCL_PG_REGISTRY._entries == {}


def test_failed_device_communicator_init_releases_all_keys_in_reverse_order(
    module_env,
):
    release_mock = MagicMock(wraps=module_env.module._HCCL_PG_REGISTRY.release)
    module_env.module._HCCL_PG_REGISTRY.release = release_mock
    module_env.module.NPUCommunicator = MagicMock(side_effect=RuntimeError("communicator failed"))

    key_a = module_env.registry_module.make_hccl_pg_key(
        [0, 1],
        "hccl",
        module_env.utils_module.create_hccl_pg_options.return_value,
        reuse_domain="shared",
    )
    key_b = module_env.registry_module.make_hccl_pg_key(
        [2, 3],
        "hccl",
        module_env.utils_module.create_hccl_pg_options.return_value,
        reuse_domain="shared",
    )

    with pytest.raises(RuntimeError, match="communicator failed"):
        _make_group(
            module_env,
            group_ranks=[[0, 1], [2, 3]],
            group_name="tp",
            use_device_communicator=True,
        )

    assert release_mock.call_args_list == [call(key_b), call(key_a)]
    assert module_env.module._HCCL_PG_REGISTRY._entries == {}


def test_shared_hccl_group_is_destroyed_only_after_last_coordinator(module_env):
    first = _make_group(
        module_env,
        group_ranks=[[0, 1]],
        group_name="tp",
    )
    second = _make_group(
        module_env,
        group_ranks=[[0, 1]],
        group_name="world",
    )

    cpu_group_first = first.cpu_group
    cpu_group_second = second.cpu_group
    shared_device_group = first.device_group

    assert shared_device_group is second.device_group

    first.destroy()

    assert module_env.destroy_process_group.call_args_list == [call(cpu_group_first)]

    second.destroy()

    assert module_env.destroy_process_group.call_args_list == [
        call(cpu_group_first),
        call(shared_device_group),
        call(cpu_group_second),
    ]


def test_destroy_distributed_environment_clears_registry_before_reinit(module_env):
    group = _make_group(
        module_env,
        group_ranks=[[0, 1]],
        group_name="tp",
    )
    first_device_group = group.device_group
    call_observations: list[int] = []

    def record_destroy():
        call_observations.append(len(module_env.module._HCCL_PG_REGISTRY._entries))
        return "destroyed"

    module_env.destroy_distributed_environment.side_effect = record_destroy

    assert len(_calls_with_backend(module_env, "hccl")) == 1
    assert (
        module_env.parallel_state_module.destroy_distributed_environment
        is module_env.vllm_distributed.destroy_distributed_environment
    )

    result = module_env.parallel_state_module.destroy_distributed_environment()

    assert result == "destroyed"
    assert call_observations == [1]
    assert module_env.module._HCCL_PG_REGISTRY._entries == {}

    second_group = _make_group(
        module_env,
        group_ranks=[[0, 1]],
        group_name="tp",
    )

    assert len(_calls_with_backend(module_env, "hccl")) == 2
    assert second_group.device_group is not first_device_group


def test_destroy_cleans_up_fail_closed_hccl_device_group(module_env):
    module_env.utils_module.create_hccl_pg_options.return_value = {
        "hccl_config": {"hccl_buffer_size": 200},
        "non_default_field": 7,
    }
    group = _make_group(
        module_env,
        group_ranks=[[0, 1], [2, 3]],
        group_name="tp",
    )

    cpu_group = group.cpu_group
    device_group = group.device_group

    assert group._acquired_hccl_keys == []

    group.destroy()
    group.destroy()

    assert module_env.destroy_process_group.call_args_list == [
        call(device_group),
        call(cpu_group),
    ]
    assert group._acquired_hccl_keys == []
    assert not hasattr(group, "cpu_group")
    assert not hasattr(group, "device_group")


def test_hccl_sleep_destroy_and_restore_shared_group(module_env):
    group = _make_group(
        module_env,
        group_ranks=[[0, 1]],
        group_name="tp",
        use_device_communicator=True,
    )
    original_device_group = group.device_group
    original_communicator = group.device_communicator

    assert len(_calls_with_backend(module_env, "hccl")) == 1

    assert group.destroy_hccl() is True

    original_communicator.destroy.assert_called_once()
    assert group.device_communicator is None
    assert group.device_group is None
    assert group._acquired_hccl_keys == []
    assert module_env.destroy_process_group.call_args_list == [call(original_device_group)]

    assert group.restore_hccl() is True

    assert len(_calls_with_backend(module_env, "hccl")) == 2
    assert group.device_group is not None
    assert group.device_group is not original_device_group
    assert group.device_communicator is not None
    assert group.device_communicator is not original_communicator
    assert group.device == "npu:0"

    assert group.restore_hccl() is False


def test_non_hccl_destroy_path_destroys_device_group_directly(module_env):
    group = _make_group(
        module_env,
        backend="nccl",
        group_name="tp",
    )

    cpu_group = group.cpu_group
    device_group = group.device_group

    group.destroy()
    group.destroy()

    assert module_env.destroy_process_group.call_args_list == [
        call(device_group),
        call(cpu_group),
    ]
    assert not hasattr(group, "cpu_group")
    assert not hasattr(group, "device_group")


def test_destroy_without_backend_attribute_releases_groups_in_order(module_env):
    """Regression for #21966.

    Upstream builds a coordinator with ``GroupCoordinator.__new__`` so
    ``backend`` is never assigned. ``destroy()`` must not raise
    ``AttributeError`` and must still release the communicator before the
    process groups it depends on.
    """
    group = module_env.module.GroupCoordinatorPatch.__new__(module_env.module.GroupCoordinatorPatch)
    events: list[str] = []

    group.device_communicator = SimpleNamespace(destroy=lambda: events.append("communicator"))
    group.device_group = object()
    group.cpu_group = object()
    group.mq_broadcaster = None
    module_env.destroy_process_group.side_effect = lambda _group: events.append("process_group")

    group.destroy()

    assert events == ["communicator", "process_group", "process_group"]
    assert not hasattr(group, "cpu_group")
    assert not hasattr(group, "device_group")


def test_sleep_contract_keeps_communicator_and_cpu_group_across_two_cycles(module_env):
    group = _make_group(module_env, group_name="tp", use_device_communicator=True)
    communicator = group.device_communicator
    cpu_group = group.cpu_group
    for _ in range(2):
        old_pg = group.device_group
        communicator.suspend()
        communicator.suspend()
        assert group.device_communicator is communicator
        assert group.device_group is None
        assert communicator.device_group is None
        assert group.cpu_group is cpu_group
        assert module_env.destroy_process_group.call_args_list.count(call(old_pg)) == 1
        communicator.destroy.assert_not_called()

        communicator.resume()
        new_pg = group.device_group
        communicator.resume()
        assert group.device_communicator is communicator
        assert communicator.device_group is new_pg
        assert new_pg is not old_pg
        assert group.device_group is new_pg
    assert len(_calls_with_backend(module_env, "gloo")) == 1


def test_sleep_walk_covers_pg_only_world_singletons_and_shared_business_groups(module_env):
    world = _make_group(module_env, group_name="world")
    first = _make_group(module_env, group_name="tp", use_device_communicator=True)
    second = _make_group(module_env, group_name="pp", use_device_communicator=True)
    singleton = _make_group(module_env, group_name="singleton", group_ranks=[[0], [1]])
    anchor = _make_group(module_env, group_name="sleep_lifecycle_anchor")
    # Shared mock options also exercise the anchor retaining a PG reference.
    anchor._hccl_sleep_adapter.suspend = MagicMock()
    anchor._hccl_sleep_adapter.resume = MagicMock()
    old = first.device_group
    module_env.module.suspend_device_comms()
    assert all(group.device_group is None for group in (world, first, second, singleton))
    anchor._hccl_sleep_adapter.suspend.assert_not_called()
    # The anchor still owns the shared PG in this artificial configuration.
    assert call(old) not in module_env.destroy_process_group.call_args_list
    module_env.module.resume_device_comms()
    assert world.device_group is first.device_group is second.device_group
    assert singleton.device_group is not None
    anchor._hccl_sleep_adapter.resume.assert_not_called()


def test_sleep_shared_pg_destroyed_exactly_once_and_restored_once(module_env):
    first = _make_group(module_env, group_name="tp", use_device_communicator=True)
    second = _make_group(module_env, group_name="pp", use_device_communicator=True)
    old_pg = first.device_group
    module_env.module.suspend_device_comms()
    module_env.module.suspend_device_comms()
    module_env.destroy_process_group.assert_called_once_with(old_pg)
    assert first.device_group is second.device_group is None
    module_env.module.resume_device_comms()
    module_env.module.resume_device_comms()
    assert first.device_group is second.device_group
    assert len(_calls_with_backend(module_env, "hccl")) == 2


@pytest.mark.parametrize("use_communicator", [False, True])
def test_business_sleep_never_uses_legacy_teardown_or_replaces_shell(module_env, use_communicator):
    group = _make_group(module_env, group_name="tp", use_device_communicator=use_communicator)
    communicator = group.device_communicator
    old_pg = group.device_group
    group.destroy_hccl = MagicMock(side_effect=AssertionError("legacy destroy entered business sleep"))
    group.restore_hccl = MagicMock(side_effect=AssertionError("legacy restore entered business wake"))
    group._release_hccl_resources = MagicMock(side_effect=AssertionError("final teardown entered business sleep"))
    module_env.module.suspend_device_comms()
    module_env.module.resume_device_comms()
    group.destroy_hccl.assert_not_called()
    group.restore_hccl.assert_not_called()
    group._release_hccl_resources.assert_not_called()
    assert group.device_communicator is communicator
    assert group.device_group is not None and group.device_group is not old_pg
    module_env.destroy_process_group.assert_called_once_with(old_pg)
    if communicator is not None:
        communicator.destroy.assert_not_called()


def test_sleep_shutdown_does_not_restore_or_release_pg_twice(module_env):
    group = _make_group(module_env, group_name="tp", use_device_communicator=True)
    communicator = group.device_communicator
    old_pg = group.device_group
    communicator.suspend()
    group.destroy()
    group.destroy()
    assert module_env.destroy_process_group.call_args_list.count(call(old_pg)) == 1
    assert len(_calls_with_backend(module_env, "hccl")) == 1
    with pytest.raises(RuntimeError, match="destroyed"):
        communicator.resume()


def test_sleep_restore_error_propagates_and_prevents_unsafe_retry(module_env):
    group = _make_group(module_env, group_name="tp", use_device_communicator=True)
    communicator = group.device_communicator
    communicator.suspend()
    module_env.distributed.new_group = MagicMock(side_effect=RuntimeError("restore failed"))
    with pytest.raises(RuntimeError, match="restore failed"):
        communicator.resume()
    assert group.device_group is None
    with pytest.raises(RuntimeError, match="failed"):
        communicator.resume()
    module_env.distributed.new_group.assert_called_once()


def test_sleep_release_error_propagates_and_cannot_be_reported_suspended(module_env):
    group = _make_group(module_env, group_name="tp", use_device_communicator=True)
    module_env.destroy_process_group.side_effect = RuntimeError("destroy failed")
    with pytest.raises(RuntimeError, match="destroy failed"):
        group.device_communicator.suspend()
    with pytest.raises(RuntimeError, match="failed"):
        group.device_communicator.resume()


def test_sleep_bridge_leaves_upstream_checkpoint_helper_untouched(module_env):
    world = _make_group(module_env, group_name="world")
    business = _make_group(module_env, group_name="tp", use_device_communicator=True)
    helper = module_env.parallel_state_module._apply_to_device_comms
    assert helper is module_env.original_apply_to_device_comms
    helper(lambda comm: comm.checkpoint_prepare())
    business.device_communicator.checkpoint_prepare.assert_called_once_with()
    assert world.device_group is not None
    module_env.destroy_process_group.assert_not_called()
    assert module_env.parallel_state_module.suspend_device_comms is module_env.module.suspend_device_comms
    assert module_env.parallel_state_module.resume_device_comms is module_env.module.resume_device_comms


def test_pg_only_adapter_is_closed_on_final_shutdown(module_env):
    group = _make_group(module_env, group_name="world")
    adapter = group._hccl_sleep_adapter
    group.destroy()
    with pytest.raises(RuntimeError, match="closed"):
        adapter.resume()


def test_sleep_adapter_does_not_keep_retired_coordinator_alive(module_env):
    group = _make_group(module_env, group_name="tp", use_device_communicator=True)
    communicator = group.device_communicator
    owner_ref = weakref.ref(group)
    module_env.parallel_state_module._register_group.reset_mock()
    del group
    assert owner_ref() is None
    with pytest.raises(RuntimeError, match="owner no longer exists"):
        communicator.suspend()
