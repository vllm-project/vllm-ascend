#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#

"""Sort MultiModalBudget modality mappings deterministically across workers."""

from typing import Any

from vllm.multimodal.encoder_budget import MultiModalBudget

_PATCHED = False
_original_mm_budget_init = MultiModalBudget.__init__


def _patched_mm_budget_init(self: MultiModalBudget, *args: Any, **kwargs: Any) -> None:
    """Sort modality mappings produced by MultiModalBudget.__init__.

    Upstream builds ``tower_modalities`` as an unordered ``set``, so
    ``mm_max_toks_per_item`` inherits a per-process ``PYTHONHASHSEED`` order.
    When TP > 1 workers run ``measure_encoder_output_widths`` (EC producer /
    ``ec_both``) or extra-modality profiling, mismatched iteration order across
    ranks causes HCCL AllReduce size mismatch (``EI0005``).
    """
    _original_mm_budget_init(self, *args, **kwargs)
    if self.mm_max_toks_per_item:
        self.mm_max_toks_per_item = dict(sorted(self.mm_max_toks_per_item.items()))
    if self.mm_max_items_per_prompt:
        self.mm_max_items_per_prompt = dict(sorted(self.mm_max_items_per_prompt.items()))
    if self.mm_max_items_per_batch:
        self.mm_max_items_per_batch = dict(sorted(self.mm_max_items_per_batch.items()))


def _apply_patch() -> None:
    global _PATCHED
    if _PATCHED:
        return
    _PATCHED = True
    MultiModalBudget.__init__ = _patched_mm_budget_init  # type: ignore[method-assign]


_apply_patch()
