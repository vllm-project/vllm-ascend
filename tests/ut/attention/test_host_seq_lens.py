from vllm_ascend.attention.attention_v1 import AscendAttentionBackend
from vllm_ascend.attention.dsa_v1 import AscendDSABackend
from vllm_ascend.attention.fa_v1 import AscendFlashAttentionBackend
from vllm_ascend.attention.host_seq_lens import backend_needs_exact_host_seq_lens
from vllm_ascend.attention.indexer import AscendHiSparseIndexerBackend
from vllm_ascend.attention.mla_v1 import AscendMLABackend
from vllm_ascend.attention.sfa_v1 import AscendSFABackend


def test_legacy_fia_and_mla_need_exact_host_lengths():
    assert backend_needs_exact_host_seq_lens(AscendAttentionBackend)
    assert backend_needs_exact_host_seq_lens(AscendMLABackend)


def test_device_length_backends_skip_exact_host_lengths():
    assert not backend_needs_exact_host_seq_lens(AscendFlashAttentionBackend)
    assert not backend_needs_exact_host_seq_lens(AscendDSABackend)
    assert not backend_needs_exact_host_seq_lens(AscendSFABackend)
    assert not backend_needs_exact_host_seq_lens(AscendHiSparseIndexerBackend)


def test_unrecognized_backend_retains_exact_host_lengths():
    class UnrecognizedBackend:
        pass

    assert backend_needs_exact_host_seq_lens(UnrecognizedBackend)
