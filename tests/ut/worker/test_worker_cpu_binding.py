# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest


@pytest.fixture
def cpu_binding_worker():
    from vllm_ascend.worker import worker as worker_module

    worker = SimpleNamespace(
        local_rank=3,
        device=SimpleNamespace(index=0),
        vllm_config=SimpleNamespace(
            compilation_config=SimpleNamespace(compile_sizes=[], compilation_time=0.0),
            engram_config=None,
        ),
        model_config=SimpleNamespace(enforce_eager=True, seed=42),
        cache_config=SimpleNamespace(kv_cache_memory_bytes=1),
        model_runner=MagicMock(),
    )
    with (
        patch("vllm_ascend.model_executor.warmup.kernel_warmup.kernel_warmup"),
        patch.object(worker_module, "get_current_hardware_profile") as profile,
        patch.object(
            worker_module, "get_ascend_config", return_value=SimpleNamespace(enable_cpu_binding=True)
        ) as config,
        patch.object(worker_module, "current_platform") as platform,
        patch.object(worker_module, "bind_cpus") as bind,
        patch.object(worker_module, "set_random_seed") as seed,
        patch.object(worker_module, "logger") as logger,
    ):
        profile.return_value.supports.return_value = False
        yield SimpleNamespace(
            worker=worker,
            run=lambda: worker_module.NPUWorker.compile_or_warm_up_model(worker),
            platform=platform,
            bind=bind,
            config=config.return_value,
            seed=seed,
            logger=logger,
        )


@pytest.mark.parametrize(
    "local_rank,visible_device,physical_device",
    [(0, 0, 0), (0, 0, 6), (3, 1, 6), (1, 0, 7)],
    ids=["identity", "container-remapping", "assigned-device", "worker-local-visibility"],
)
@pytest.mark.parametrize("cpu_offload", [False, True])
def test_cpu_binding_uses_runtime_physical_device(
    cpu_binding_worker, local_rank, visible_device, physical_device, cpu_offload
):
    case = cpu_binding_worker
    case.worker.local_rank = local_rank
    case.worker.device.index = visible_device
    case.worker.vllm_config.engram_config = SimpleNamespace(cpu_offload=cpu_offload)
    case.platform.visible_device_id_to_physical_device_id.side_effect = lambda index: {visible_device: physical_device}[
        index
    ]
    # The logical mapping can differ from CANN's actual runtime assignment.
    case.platform.device_id_to_physical_device_id.return_value = physical_device + 1

    case.run()

    case.platform.visible_device_id_to_physical_device_id.assert_called_once_with(visible_device)
    case.platform.device_id_to_physical_device_id.assert_not_called()
    case.bind.assert_called_once_with(local_rank, npu_id=physical_device, migrate_memory=not cpu_offload)
    case.seed.assert_called_once_with(42)


def test_disabled_cpu_binding_does_not_resolve_device(cpu_binding_worker):
    case = cpu_binding_worker
    case.config.enable_cpu_binding = False

    case.run()

    case.platform.visible_device_id_to_physical_device_id.assert_not_called()
    case.bind.assert_not_called()


def test_cpu_binding_device_resolution_failure_warns_and_continues(cpu_binding_worker):
    case = cpu_binding_worker
    case.platform.visible_device_id_to_physical_device_id.side_effect = RuntimeError("runtime mapping unavailable")

    case.run()

    case.bind.assert_not_called()
    case.logger.warning.assert_called_once()
    assert "runtime mapping unavailable" in str(case.logger.warning.call_args.args[2])
    case.seed.assert_called_once_with(42)
