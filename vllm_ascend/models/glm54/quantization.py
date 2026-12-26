# SPDX-License-Identifier: Apache-2.0

from dataclasses import dataclass

from vllm.model_executor.models.utils import WeightsMapper

from vllm_ascend.models.glm54.layout import Glm54Layout, normalize_glm54_weight_name, remap_glm54_weight_name


@dataclass(kw_only=True)
class Glm54ModelSlimMapper(WeightsMapper):
    """Align the indexer cache policy and weight recipes before AscendConfig reads them."""

    layout: Glm54Layout

    def apply_dict(self, values):
        mapped = {}
        for name, value in values.items():
            runtime_name = remap_glm54_weight_name(normalize_glm54_weight_name(name), self.layout)
            if runtime_name is not None:
                mapped[runtime_name] = value
        return mapped
