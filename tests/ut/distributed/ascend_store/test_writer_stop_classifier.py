# Red/green discriminator for the writer-stop classifier (CPU only).
# Run from an Ascend tree with VLLM_TARGET_DEVICE=cpu and the lane Core.
import pytest

import tests.ut.distributed.ascend_store._mock_deps  # noqa: F401, E402
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend import mooncake_backend


class _QuickStore:
    def __init__(self, codes):
        self.codes = codes

    def batch_get_into_multi_buffers(self, keys, addrs, sizes):
        return self.codes


def _backend(codes):
    backend = mooncake_backend.MooncakeBackend.__new__(mooncake_backend.MooncakeBackend)
    backend._lazy_init = False
    backend._store_initialized = True
    backend.store = _QuickStore(codes)
    return backend


def test_quick_transfer_fail_must_not_be_terminal():
    # A TRANSFER_FAIL returned immediately is still a submitted transfer: the
    # pinned Mooncake client has no cancel/join API, so duration proves nothing.
    codes, uncertain = _backend([-800]).get_with_writer_state(["k"], [[1]], [[8]])
    assert codes == [-800]
    assert uncertain is True


def test_unproven_error_class_must_not_be_terminal():
    codes, uncertain = _backend([-1102]).get_with_writer_state(["k"], [[1]], [[8]])
    assert codes == [-1102]
    assert uncertain is True


def test_pre_submission_codes_are_terminal():
    for code in (-600, -702, -704, -710):
        codes, uncertain = _backend([code]).get_with_writer_state(["k"], [[1]], [[8]])
        assert codes == [code]
        assert uncertain is False, code


def test_terminal_failure_codes_are_terminal():
    for code in (-707, -801):
        codes, uncertain = _backend([code]).get_with_writer_state(["k"], [[1]], [[8]])
        assert codes == [code]
        assert uncertain is False, code


def test_mixed_batch_is_unknown():
    codes, uncertain = _backend([-704, -800]).get_with_writer_state(["k", "j"], [[1], [2]], [[8], [8]])
    assert codes == [-704, -800]
    assert uncertain is True


@pytest.mark.parametrize(
    "codes",
    [[], [0], [0, 0, 0], [4096, 4096, 4096]],
    ids=["empty", "short", "long", "long-byte-counts"],
)
def test_result_cardinality_mismatch_is_never_terminal(codes):
    # One result per requested key is required. A missing outcome must never
    # imply the whole batch completed or that no native writer exists.
    result, uncertain = _backend(codes).get_with_writer_state(["k1", "k2"], [[1], [2]], [[8], [8]])
    assert result is None
    assert uncertain is True


def test_byte_count_success_normalizes_to_status_zero():
    # Mooncake reports a successful key as its transferred byte count; the
    # classifier and consumers use 0 as success and must not mistake the
    # positive byte count for a failed result or an unknown writer.
    codes, uncertain = _backend([4096, 0]).get_with_writer_state(["k1", "k2"], [[1], [2]], [[4096], [8]])
    assert codes == [0, 0]
    assert uncertain is False


def test_byte_count_success_with_unknown_failure_stays_unknown():
    codes, uncertain = _backend([4096, -800]).get_with_writer_state(["k1", "k2"], [[1], [2]], [[4096], [8]])
    assert codes == [0, -800]
    assert uncertain is True


def test_short_byte_count_is_a_failed_load_not_writer_unknown():
    # A file-backed (DISK) replica can return the object's size when the object
    # is smaller than the destination buffers. The transfer completed, so this
    # is a terminal failed load (positive != 0 reaches the consumers' failure
    # checks), not a successful read and not an unknown writer.
    codes, uncertain = _backend([2048, 4096]).get_with_writer_state(["k1", "k2"], [[1], [2]], [[4096], [4096]])
    assert codes == [2048, 0]
    assert uncertain is False


def test_oversized_byte_count_is_not_success():
    # More bytes than the destination can hold cannot prove a complete load.
    codes, uncertain = _backend([4097]).get_with_writer_state(["k"], [[1]], [[4096]])
    assert codes == [4097]
    assert uncertain is False


def test_exact_success_control_is_terminal():
    codes, uncertain = _backend([0, 0]).get_with_writer_state(["k1", "k2"], [[1], [2]], [[8], [8]])
    assert codes == [0, 0]
    assert uncertain is False


def test_non_integer_result_is_unknown():
    codes, uncertain = _backend(["0"]).get_with_writer_state(["k"], [[1]], [[8]])
    assert codes is None
    assert uncertain is True
