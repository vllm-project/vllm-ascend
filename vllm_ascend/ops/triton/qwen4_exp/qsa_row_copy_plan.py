# SPDX-License-Identifier: Apache-2.0
"""Pure metadata contract for experimental strided QSA journal row copies."""

from dataclasses import dataclass


@dataclass(frozen=True)
class QsaRowLayout:
    pages: int
    block: int
    feature0: int
    feature1: int
    page_stride: int
    row_stride: int
    feature0_stride: int
    feature1_stride: int
    payload_shape: tuple[int, ...]

    @property
    def width(self) -> int:
        return self.feature0 * self.feature1


def describe_qsa_rows(shape: tuple[int, ...], strides: tuple[int, ...], row_axis: int) -> QsaRowLayout:
    """Reject internally overlapping destinations; retain real positive gaps/permutations.

    A cache may alias the source values or another live view. Only internal
    overlap between distinct cache elements is excluded. Slot values remain
    the caller's existing contract: negative means invalid, nonnegative is
    less than pages * block. Duplicate valid slots are handled in row order.
    """
    if len(shape) not in (3, 4) or len(strides) != len(shape) or row_axis not in (1, 2):
        raise ValueError("QSA row copy requires rank 3/4 and row_axis 1/2")
    if any(size <= 0 for size in shape) or any(stride < 0 for stride in strides):
        raise ValueError("QSA row copy requires nonempty cache and nonnegative strides")
    span = 1
    for stride, size in sorted((stride, size) for size, stride in zip(shape, strides) if size > 1):
        if stride < span:
            raise ValueError("Overlapping cache elements require the reference path")
        span += (size - 1) * stride
    axes = [axis for axis in range(1, len(shape)) if axis != row_axis]
    first, second = axes[0], axes[1] if len(axes) == 2 else None
    return QsaRowLayout(
        pages=shape[0],
        block=shape[row_axis],
        feature0=shape[first],
        feature1=shape[second] if second is not None else 1,
        page_stride=strides[0],
        row_stride=strides[row_axis],
        feature0_stride=strides[first],
        feature1_stride=strides[second] if second is not None else 0,
        payload_shape=tuple(shape[axis] for axis in axes),
    )
