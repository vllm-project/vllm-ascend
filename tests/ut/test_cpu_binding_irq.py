import io
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from vllm_ascend import cpu_binding
from vllm_ascend.device.hardware_profile import DeviceAddressingMode

_INTERRUPTS = " 42: 1000 0 0 0 sq_send_trigger_irq\n"
_BOARD_INFO = "PCIe Bus Info 0000:01:00.0\n"


def _make_alloc() -> cpu_binding.CpuAlloc:
    alloc = cpu_binding.CpuAlloc.__new__(cpu_binding.CpuAlloc)
    alloc.rank_id = 0
    alloc.current_npu = 0
    alloc.npu_cpu_pool = {0: list(range(8))}
    return alloc


def _base_patches() -> list:
    return [
        patch("vllm_ascend.cpu_binding.os.access", return_value=True),
        patch("vllm_ascend.cpu_binding.shutil.which", return_value=None),
        patch(
            "vllm_ascend.cpu_binding.get_current_hardware_profile",
            return_value=SimpleNamespace(
                device_addressing_mode=DeviceAddressingMode.DIRECT,
                supports=lambda cap: True,
            ),
        ),
        patch("vllm_ascend.cpu_binding.execute_command", return_value=(_BOARD_INFO, 0)),
        patch("vllm_ascend.cpu_binding.os.listdir", return_value=["42", "43"]),
    ]


def _writable_mock(written: dict):
    f = MagicMock()
    f.__enter__.return_value = f
    f.write.side_effect = lambda text: written.setdefault(f.path, []).append(text)
    return f


def test_bind_npu_irq_read_interrupts_permission_denied():
    written: dict[str, list[str]] = {}

    def fake_open(path, mode="r", *args, **kwargs):
        if path == "/proc/interrupts":
            raise PermissionError("[Errno 13] Permission denied")
        return _writable_mock(written)

    with ExitStack() as stack:
        for p in _base_patches():
            stack.enter_context(p)
        stack.enter_context(patch("builtins.open", side_effect=fake_open))
        _make_alloc().bind_npu_irq()
    assert written == {}


def test_bind_npu_irq_list_msi_irqs_permission_denied():
    written: dict[str, list[str]] = {}

    def fake_open(path, mode="r", *args, **kwargs):
        if path == "/proc/interrupts":
            return io.StringIO(_INTERRUPTS)
        f = _writable_mock(written)
        f.path = path
        return f

    with ExitStack() as stack:
        for p in _base_patches():
            stack.enter_context(p)
        stack.enter_context(
            patch("vllm_ascend.cpu_binding.os.listdir", side_effect=PermissionError("[Errno 13] Permission denied"))
        )
        stack.enter_context(patch("builtins.open", side_effect=fake_open))
        _make_alloc().bind_npu_irq()
    assert written == {}


def test_bind_npu_irq_write_smp_affinity_permission_denied():
    written: dict[str, list[str]] = {}

    def fake_open(path, mode="r", *args, **kwargs):
        if path == "/proc/interrupts":
            return io.StringIO(_INTERRUPTS)
        if "w" in mode:
            raise PermissionError("[Errno 13] Read-only file system")
        f = _writable_mock(written)
        f.path = path
        return f

    with ExitStack() as stack:
        for p in _base_patches():
            stack.enter_context(p)
        stack.enter_context(patch("builtins.open", side_effect=fake_open))
        _make_alloc().bind_npu_irq()
    assert written == {}


def test_bind_npu_irq_partial_smp_affinity_write():
    written: dict[str, list[str]] = {}
    warning = MagicMock()

    def fake_open(path, mode="r", *args, **kwargs):
        if path == "/proc/interrupts":
            return io.StringIO(_INTERRUPTS)
        if path == "/proc/irq/43/smp_affinity":
            raise PermissionError("[Errno 13] Permission denied")
        f = _writable_mock(written)
        f.path = path
        return f

    with ExitStack() as stack:
        for p in _base_patches():
            stack.enter_context(p)
        stack.enter_context(patch("builtins.open", side_effect=fake_open))
        stack.enter_context(patch.object(cpu_binding.logger, "warning", warning))
        _make_alloc().bind_npu_irq()
    assert written == {"/proc/irq/42/smp_affinity": [cpu_binding.CpuAlloc.cpu_to_mask(0)]}
    assert any("already updated" in str(call) for call in warning.call_args_list)


def test_bind_npu_irq_writes_smp_affinity_on_success():
    written: dict[str, list[str]] = {}

    def fake_open(path, mode="r", *args, **kwargs):
        if path == "/proc/interrupts":
            return io.StringIO(_INTERRUPTS)
        f = _writable_mock(written)
        f.path = path
        return f

    with ExitStack() as stack:
        for p in _base_patches():
            stack.enter_context(p)
        stack.enter_context(patch("builtins.open", side_effect=fake_open))
        _make_alloc().bind_npu_irq()
    assert written == {
        "/proc/irq/42/smp_affinity": [cpu_binding.CpuAlloc.cpu_to_mask(0)],
        "/proc/irq/43/smp_affinity": [cpu_binding.CpuAlloc.cpu_to_mask(1)],
    }
