# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace as NS

import pytest
import torch

from vllm_ascend.attention.gdn_recoverssm_metadata import AscendGDNRecoverSSMMetadataBuilder as Builder


def prefill_metadata():
    return NS(num_prefills=2, num_decodes=0, num_spec_decodes=0, non_spec_token_indx=None, num_prefill_tokens=5)


def common():
    return NS(num_reqs=2, num_actual_tokens=5, query_start_loc_cpu=torch.tensor([0, 4, 5], dtype=torch.int32))


def test_prefill_metadata_owns_scheduler_storage():
    meta, batch = prefill_metadata(), common()
    Builder._prepare_mega_prefill_host_metadata(meta, batch)
    batch.query_start_loc_cpu.fill_(99)
    assert meta.mega_prefill_query_start_loc_cpu.tolist() == [0, 4, 5]
    assert meta.mega_prefill_state_indices_cpu.tolist() == [0, 1]
    assert meta.mega_prefill_query_start_loc_cpu.dtype == torch.int32


@pytest.mark.parametrize("offsets", [[1, 4, 5], [0, 4, 6], [0, 5, 5], [0, 4]])
def test_prefill_invalid_offsets_rejected(offsets):
    batch = common()
    batch.query_start_loc_cpu = torch.tensor(offsets, dtype=torch.int32)
    with pytest.raises(ValueError):
        Builder._prepare_mega_prefill_host_metadata(prefill_metadata(), batch)


def test_mixed_prefill_retains_device_metadata_path():
    meta = prefill_metadata()
    meta.num_spec_decodes = 1
    Builder._prepare_mega_prefill_host_metadata(meta, common())
    assert not hasattr(meta, "mega_prefill_query_start_loc_cpu")


def decode_metadata():
    return NS(
        num_spec_decodes=2,
        spec_state_indices_tensor=torch.tensor([[7], [3]], dtype=torch.int32),
        num_prefills=0,
        num_decodes=0,
        num_prefill_tokens=0,
        num_decode_tokens=0,
        num_spec_decode_tokens=5,
        spec_token_indx=torch.arange(5),
        non_spec_token_indx=None,
    )


def test_decode_mapping_is_batch_owned_and_preserves_sentinel():
    first, second = decode_metadata(), decode_metadata()
    Builder._prepare_mega_decode_metadata(first, common())
    second.spec_state_indices_tensor[0, 0] = 0
    Builder._prepare_mega_decode_metadata(second, common())
    assert first.mega_decode_local_slots.tolist() == [1, 2]
    assert second.mega_decode_local_slots.tolist() == [0, 2]
    assert first.mega_decode_local_slots.data_ptr() != second.mega_decode_local_slots.data_ptr()
    assert first.mega_decode_tokens_contiguous


@pytest.mark.parametrize("case", ["mixed", "padded_tokens", "padded_requests", "empty_request"])
def test_decode_padding_and_mixed_batches_skip_fast_path(case):
    meta, batch = decode_metadata(), common()
    if case == "mixed":
        meta.num_prefills = 1
    elif case == "padded_tokens":
        batch.num_actual_tokens = 6
    elif case == "padded_requests":
        batch.num_reqs = 3
    else:
        batch.query_start_loc_cpu = torch.tensor([0, 5, 5], dtype=torch.int32)
    Builder._prepare_mega_decode_metadata(meta, batch)
    assert not getattr(meta, "mega_decode_tokens_contiguous", False)
