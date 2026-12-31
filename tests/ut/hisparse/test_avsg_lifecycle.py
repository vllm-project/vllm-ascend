# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
from types import SimpleNamespace as NS
from unittest.mock import patch


def test_avsg_implementation_selection():
    from vllm_ascend.attention import sfa_v1
    from vllm_ascend.attention.sfa_hisparse import AscendHiSparseImpl, AscendHiSparseMetadataBuilder

    cfg = NS(attention_config=NS(hisparse_config=NS()), kv_transfer_config=None)
    with patch.object(sfa_v1, "get_current_vllm_config", return_value=cfg):
        assert sfa_v1.AscendSFABackend.get_impl_cls() is AscendHiSparseImpl
        assert sfa_v1.AscendSFABackend.get_builder_cls() is AscendHiSparseMetadataBuilder
        cfg.kv_transfer_config = NS(kv_connector="HiSparseConnector", kv_connector_extra_config={"enable_avsg": True})
        assert sfa_v1.AscendSFABackend.get_impl_cls() is AscendHiSparseImpl
        assert sfa_v1.AscendSFABackend.get_builder_cls() is AscendHiSparseMetadataBuilder
