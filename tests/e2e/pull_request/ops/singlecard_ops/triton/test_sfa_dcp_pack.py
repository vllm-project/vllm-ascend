# SPDX-License-Identifier: Apache-2.0
"""Check the actual SFA prefill send buffer, including fallback dispatch."""

from unittest.mock import patch

import pytest
import torch

pytest.importorskip("torch_npu")

from vllm_ascend.attention.context_parallel import sfa_dcp_utils  # noqa: E402
from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile  # noqa: E402
from vllm_ascend.ops.triton.dcp import sfa_dcp_pack  # noqa: E402


@pytest.mark.parametrize(
    "pages,dtype,layout",
    [
        (0, torch.bfloat16, "dense"),
        (639, torch.bfloat16, "dense"),
        (640, torch.bfloat16, "dense"),
        (641, torch.float16, "dense"),
        (640, torch.bfloat16, "strided"),
        (640, torch.float16, "unaligned"),
        (640, torch.bfloat16, "int64"),
        (640, torch.float32, "dense"),
    ],
)
def test_pack_history(pages, dtype, layout):
    # Arbitrary words include signed zero, infinities and NaN payloads.
    words = torch.int32 if dtype == torch.float32 else torch.int16
    nope = torch.randint(-32768, 32768, (650, 128, 1, 512), dtype=words, device="npu").view(dtype)
    rope = torch.randint(-32768, 32768, (650, 128, 1, 64), dtype=words, device="npu").view(dtype)
    if layout == "strided":
        rope = torch.cat((rope, rope), dim=-1)[..., :64]
    ids = torch.arange(pages, dtype=torch.int32, device="npu")
    if layout == "unaligned":
        ids = torch.arange(pages + 1, device="npu", dtype=torch.int32)[1:]
    if layout == "int64":
        ids = ids.long()
    supported = get_current_hardware_profile().supports(HardwareCapability.SFA_DCP_HISTORY_PACK)
    expected_launch = supported and pages >= 640 and dtype != torch.float32 and layout == "dense"
    for offset in (1, 7):
        ids.copy_((ids * 17 + offset) % 650)
        expected = torch.cat((nope.index_select(0, ids), rope.index_select(0, ids)), dim=-1)
        with patch.object(sfa_dcp_pack, "_launch_kernel", wraps=sfa_dcp_pack._launch_kernel) as launch:
            actual = sfa_dcp_utils.pack_sfa_dcp_history(nope, rope, ids)
        assert launch.call_count == int(expected_launch)
        assert actual.is_contiguous() and actual.dtype == dtype
        assert torch.equal(actual.view(words), expected.view(words))
