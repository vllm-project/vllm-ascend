# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Physical scratch geometry. No request or scheduler owns a tail page."""

from dataclasses import dataclass


@dataclass(frozen=True)
class LaneLayout:
    rows: int
    width: int

    def __post_init__(self):
        if not 1 <= self.width <= 64 or self.rows % self.stride:
            raise ValueError("Tree lanes must fit within one storage page")

    @property
    def stride(self):
        return max(16, 1 << (self.width - 1).bit_length())

    def pages(self, requests):
        return (requests * self.stride + self.rows - 1) // self.rows

    def address(self, request):
        return divmod(request * self.stride, self.rows)
