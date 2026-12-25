# Red/green discriminator for the writer-stop classifier (CPU only).
# Run from an Ascend tree with VLLM_TARGET_DEVICE=cpu and the lane Core.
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
