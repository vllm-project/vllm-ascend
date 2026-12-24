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


class RankMarker(list):
    def __init__(self, data, **kwargs):
        super().__init__(data)

    def new_empty(self, size):
        return RankMarker([None] * size[0])

    def copy_(self, data):
        self[:] = data

    def cpu(self):
        return self

    def tolist(self):
        return list(self)

    def item(self):
        return self[0]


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

    def new_group(ranks, backend, pg_options=None, timeout=None, sort_ranks=True):
        if sort_ranks:
            ranks = sorted(ranks)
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
    torch_distributed.ReduceOp = SimpleNamespace(MIN="min")
    torch_distributed.all_reduce = MagicMock()
    torch_distributed.get_process_group_ranks = lambda group: list(group.ranks)
    torch_distributed.all_gather_into_tensor = MagicMock(side_effect=lambda out, marker, group: out.copy_(group.ranks))
    torch_distributed.get_rank = get_rank
    torch_distributed.new_group = new_group
    torch_distributed.destroy_process_group = destroy_process_group
    torch_distributed.distributed_c10d = torch_distributed_c10d
    torch_distributed_c10d.GroupMember = GroupMember

    torch_module.Tensor = FakeTensor
    torch_module.int32 = "int32"
    torch_module.tensor = RankMarker
    torch_module.distributed = torch_distributed
    torch_module.equal = lambda lhs, rhs: lhs is rhs
    torch_module.randn = lambda *shape: FakeTensor(shape)
    torch_module.npu = SimpleNamespace(current_device=current_device)

    vllm_module: Any = ModuleType("vllm")
    vllm_distributed: Any = ModuleType("vllm.distributed")
    parallel_state_module: Any = ModuleType("vllm.distributed.parallel_state")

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

    shm_broadcast_module: Any = ModuleType("vllm.distributed.device_communicators.shm_broadcast")

    class MessageQueue:
        create_from_process_group = MagicMock(side_effect=lambda group, *_: SimpleNamespace(group=group))

    shm_broadcast_module.MessageQueue = MessageQueue

    distributed_utils_module: Any = ModuleType("vllm.distributed.utils")
    distributed_utils_module.get_cpu_distributed_timeout_or_none = lambda: None

    vllm_distributed.parallel_state = parallel_state_module
    vllm_distributed.get_pcp_group = lambda: SimpleNamespace(ranks=[0, 1, 2, 3])
    vllm_distributed.get_world_group = lambda: SimpleNamespace(cpu_group="world_control")
    vllm_distributed.utils = distributed_utils_module
    vllm_distributed.destroy_distributed_environment = destroy_distributed_environment
    vllm_module.distributed = vllm_distributed

    vllm_ascend_module: Any = ModuleType("vllm_ascend")
    vllm_ascend_patch: Any = ModuleType("vllm_ascend.patch")
    vllm_ascend_patch_worker: Any = ModuleType("vllm_ascend.patch.worker")
    vllm_ascend_distributed: Any = ModuleType("vllm_ascend.distributed")
    vllm_ascend_device_communicators: Any = ModuleType("vllm_ascend.distributed.device_communicators")
    npu_communicator_module: Any = ModuleType("vllm_ascend.distributed.device_communicators.npu_communicator")
    utils_module: Any = ModuleType("vllm_ascend.utils")

    class FakeNPUCommunicator:
        def __init__(self, **kwargs):
            self.init_kwargs = kwargs
            self.destroy = MagicMock()
            communicator_instances.append(self)

    npu_communicator_module.NPUCommunicator = FakeNPUCommunicator
    utils_module.create_hccl_pg_options = MagicMock(return_value=shared_hccl_options)

    vllm_ascend_module.patch = vllm_ascend_patch
    vllm_ascend_patch.worker = vllm_ascend_patch_worker
    vllm_ascend_module.distributed = vllm_ascend_distributed
    vllm_ascend_distributed.device_communicators = vllm_ascend_device_communicators

    modules = {
        "torch": torch_module,
        "torch.distributed": torch_distributed,
        "torch.distributed.distributed_c10d": torch_distributed_c10d,
        "vllm": vllm_module,
        "vllm.distributed": vllm_distributed,
        "vllm.distributed.parallel_state": parallel_state_module,
        "vllm.distributed.utils": distributed_utils_module,
        "vllm.distributed.device_communicators.shm_broadcast": shm_broadcast_module,
        "vllm_ascend": vllm_ascend_module,
        "vllm_ascend.patch": vllm_ascend_patch,
        "vllm_ascend.patch.worker": vllm_ascend_patch_worker,
        "vllm_ascend.distributed": vllm_ascend_distributed,
        "vllm_ascend.distributed.utils": ModuleType("vllm_ascend.distributed.utils"),
        "vllm_ascend.distributed.device_communicators": (vllm_ascend_device_communicators),
        "vllm_ascend.distributed.device_communicators.npu_communicator": (npu_communicator_module),
        "vllm_ascend.utils": utils_module,
    }

    previous_modules = {name: sys.modules.get(name) for name in modules}
    previous_patch_module = sys.modules.get(_PATCH_MODULE_NAME)
    previous_registry_module = sys.modules.get(_REGISTRY_MODULE_NAME)
    try:
        sys.modules.update(modules)
        sys.modules.pop(_PATCH_MODULE_NAME, None)
        sys.modules.pop(_REGISTRY_MODULE_NAME, None)
        registry_module = _load_module(_REGISTRY_MODULE_NAME, _REGISTRY_MODULE_PATH)
        _load_module("vllm_ascend.distributed.utils", _WORKTREE_ROOT / "vllm_ascend/distributed/utils.py")
        patch_module = _load_module(_PATCH_MODULE_NAME, _PATCH_MODULE_PATH)
        yield SimpleNamespace(
            module=patch_module,
            registry_module=registry_module,
            torch=torch_module,
            distributed=torch_distributed,
            parallel_state_module=parallel_state_module,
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


def test_gdn_input_preserves_rank_order_on_device_cpu_and_restore(module_env):
    module_env.get_rank.return_value = 1
    ranks = [3, 2, 1, 0]
    group = _make_group(module_env, group_ranks=[ranks], group_name="gdn_input")
    assert group.rank_in_group == 2
    assert group.device_group.ranks == group.cpu_group.ranks == tuple(ranks)
    assert group.destroy_hccl()
    assert group.restore_hccl()
    assert group.device_group.ranks == tuple(ranks)
    probes = module_env.distributed.all_gather_into_tensor.call_args_list
    assert len(probes) == 2
    assert probes[0].args[1].tolist() == [1]
    assert probes[0].kwargs["group"] is not probes[1].kwargs["group"]
    regular = _make_group(module_env, group_ranks=[[0, 1, 2, 3]], group_name="head_parallel")
    assert regular.device_group.ranks == (0, 1, 2, 3)
    assert len(probes) == 2


@pytest.mark.parametrize("failure", ["payload", "metadata", "query", "peer"])
@pytest.mark.parametrize("wake", [False, True])
def test_gdn_input_rejects_unreliable_order(module_env, failure, wake):
    def create():
        return _make_group(module_env, group_ranks=[[3, 2, 1, 0]], group_name="gdn_input")

    if wake:
        group = create()
        cpu = group.cpu_group
        assert group.destroy_hccl()

    dist = module_env.distributed
    if failure == "payload":
        # Python rank metadata is correct, but the actual gather returns sorted rows.
        dist.all_gather_into_tensor.side_effect = lambda out, marker, group: out.copy_(sorted(group.ranks))
    elif failure == "metadata":
        dist.get_process_group_ranks = lambda group: sorted(group.ranks)
    elif failure == "query":
        dist.get_process_group_ranks = MagicMock(side_effect=KeyError("missing group"))
    else:
        dist.all_reduce.side_effect = lambda vote, op, group: vote.copy_([0])
    if wake:
        assert not group.restore_hccl()
        assert group.device_group is None and group.cpu_group is cpu
        assert not group._acquired_hccl_keys
    else:
        with pytest.raises(module_env.module.GroupRankOrderError):
            create()
    assert dist.all_reduce.call_args.kwargs["group"] == "world_control"
    assert not module_env.module._HCCL_PG_REGISTRY._entries


def test_restore_releases_partial_acquisitions_before_retry(module_env):
    group = _make_group(module_env, group_ranks=[[0, 1], [2, 3]])
    assert group.destroy_hccl()
    cpu = group.cpu_group
    create = module_env.distributed.new_group

    def fail_second(ranks, **kwargs):
        if ranks == [2, 3]:
            raise RuntimeError("second subgroup failed")
        return create(ranks, **kwargs)

    module_env.distributed.new_group = fail_second
    with pytest.raises(RuntimeError, match="second subgroup failed"):
        group.restore_hccl()
    registry = module_env.module._HCCL_PG_REGISTRY
    assert not registry._entries and not group._acquired_hccl_keys
    assert group.device_group is None and group.cpu_group is cpu
    module_env.distributed.new_group = create
    assert group.restore_hccl()
    assert [entry.refcount for entry in registry._entries.values()] == [1, 1]
    group.destroy()
    assert not registry._entries


def test_failed_probe_propagates_transport_error_and_rolls_back(module_env):
    group = _make_group(module_env, group_ranks=[[3, 2, 1, 0]], group_name="gdn_input")
    assert group.destroy_hccl()
    module_env.distributed.all_gather_into_tensor.side_effect = RuntimeError("HCCL timeout")
    with pytest.raises(RuntimeError, match="HCCL timeout"):
        group.restore_hccl()
    assert group.device_group is None and not module_env.module._HCCL_PG_REGISTRY._entries


def test_restore_preserves_probe_error_if_cleanup_fails(module_env):
    group = _make_group(module_env, group_ranks=[[3, 2, 1, 0]], group_name="gdn_input")
    group.destroy_hccl()
    module_env.distributed.all_gather_into_tensor.side_effect = RuntimeError("probe failed")
    module_env.destroy_process_group.side_effect = RuntimeError("cleanup failed")
    with pytest.raises(RuntimeError, match="probe failed") as error:
        group.restore_hccl()
    assert str(error.value.__cause__) == "cleanup failed"
    assert group.device_group is None


def test_gdn_input_ignores_sorted_cpu_group_and_destroyed_restore(module_env):
    dist = module_env.distributed
    orig_ranks = dist.get_process_group_ranks
    dist.get_process_group_ranks = (
        lambda group: sorted(group.ranks) if group.backend == "gloo" else orig_ranks(group)
    )
    # Ordered device probe should not depend on PCP global state or Gloo rank order.
    module_env.module.vllm.distributed.get_pcp_group = MagicMock(side_effect=AssertionError("should not query PCP"))
    group = _make_group(module_env, group_ranks=[[3, 2, 1, 0]], group_name="gdn_input")
    assert group.device_group.ranks == (3, 2, 1, 0)
    group.destroy()
    assert not group.restore_hccl()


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
