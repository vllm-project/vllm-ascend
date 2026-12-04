# SPDX-License-Identifier: Apache-2.0
"""HIXL construction through the upstream scheduler extension point."""

from vllm.distributed.ec_transfer.ec_connector.cpu.scheduler import ECCPUScheduler


class AscendECCPUScheduler(ECCPUScheduler):
    def __init__(self, vllm_config):
        ec = vllm_config.ec_transfer_config
        if ec is not None and ec.get_from_extra_config("ec_transport", "nixl") == "hixl":
            from vllm.distributed.ec_transfer.ec_connector.cpu.data.base import DataTransport

            if not hasattr(ECCPUScheduler, "_create_data_transport") or not hasattr(DataTransport, "region_in_use"):
                raise RuntimeError(
                    "HIXL EC requires vLLM with transport factory and DMA quarantine support; see prototype docs"
                )
        super().__init__(vllm_config)

    def _create_data_transport(self, engine_id):
        if self._ec_config.get_from_extra_config("ec_transport", "nixl") != "hixl":
            return super()._create_data_transport(engine_id)
        from vllm_ascend.ascend_config import HixlECConfig
        from vllm_ascend.distributed.ec_transfer.ec_connector.cpu.hixl import HixlDataTransport

        config = HixlECConfig.from_vllm_config(self._vllm_config)
        return HixlDataTransport(engine_id, self._region.blocks, self._region.block_size_bytes, config)
