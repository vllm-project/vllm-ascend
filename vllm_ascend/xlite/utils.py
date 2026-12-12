#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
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
"""Utility functions for xlite."""

import threading
from collections.abc import Callable, Generator, Iterable, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from functools import partial
from logging import Logger
from typing import Any, ClassVar, Final, Literal, NamedTuple, TypedDict, cast

import torch
import torch.nn as nn
import torch_npu
from vllm.logger import logger
from xlite._C import Model, ModelConfig

_MISSING: Final = object()
"""Unique sentinel for missing attributes in this module."""


class DummyTensor(torch.Tensor):
    """Placeholder substituted for missing or masked weights; the type itself is the marker."""


class DeqReplay(NamedTuple):
    """A recorded deq-scale pack: (pack fn, migrated source, packed buffer)."""

    fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor]
    scale: torch.Tensor
    dst: torch.Tensor


@dataclass(frozen=True)
class MatmulSlot:
    """One matmul binding: source path plus its row/dtype/quant contract."""

    xlite: str
    source: str
    row_window: tuple[int, int] | None = None
    row_repack: Callable[[torch.Tensor], torch.Tensor] | None = None
    weight_dtype: torch.dtype | None = None
    allow_quant: bool = True


class WeightTransforms:
    """Tensor transforms applied when binding weights into the xlite model."""

    dummy: ClassVar[torch.Tensor] = torch.empty(0).as_subclass(DummyTensor)
    """Current placeholder substituted for missing or masked tensors."""

    @classmethod
    def set_dummy(cls, tensor: torch.Tensor) -> None:
        """Rebind the placeholder, typically onto the target device in the model dtype."""
        cls.dummy = tensor.as_subclass(DummyTensor)

    @staticmethod
    def is_dummy(tensor: torch.Tensor) -> bool:
        """True for the placeholder (by type) or any empty tensor."""
        return tensor.numel() == 0 or isinstance(tensor, DummyTensor)

    @staticmethod
    def has_real(*tensor_lists: Sequence[torch.Tensor], op: Callable[[Iterable[bool]], bool] = all) -> bool:
        """True when ``op`` holds over the lists that each contain a real (non-dummy) tensor."""
        return op(any(not WeightTransforms.is_dummy(t) for t in tensors) for tensors in tensor_lists)

    @staticmethod
    def transform(tensors: Sequence[torch.Tensor], fn: Callable[[torch.Tensor], torch.Tensor]) -> list[torch.Tensor]:
        """Apply ``fn`` to real tensors while preserving placeholders."""
        return [t if WeightTransforms.is_dummy(t) else fn(t) for t in tensors]

    @staticmethod
    def as_tuple(
        obj: Any,
        /,
        *,
        target_type: type | tuple[type, ...] = torch.Tensor,
        raises: bool = True,
    ) -> tuple[Any, ...]:
        """Normalize ``obj`` into a tuple: a ``target_type`` instance wraps, an iterable converts,
        anything else raises unless ``raises=False`` wraps it as-is.
        """
        if isinstance(obj, target_type):
            return (obj,)
        if isinstance(obj, Iterable):  # checked second: tensors are iterable too
            return tuple(obj)
        if raises:
            raise TypeError(f"expected a {target_type} or an iterable of them, got {type(obj).__name__}")
        return (obj,)

    @staticmethod
    def ensure_nd(tensor: torch.Tensor) -> torch.Tensor:
        """ND view of ``tensor`` — row ops on FRACTAL_NZ tensors would corrupt data."""
        if torch_npu.get_npu_format(tensor) == torch_npu.Format.FRACTAL_NZ:
            return torch_npu.npu_format_cast(tensor, torch_npu.Format.ND)
        return tensor

    @staticmethod
    def slot_contract(slot: MatmulSlot, tensor: torch.Tensor, *, deq: bool = False) -> torch.Tensor:
        """Apply ``slot``'s row/dtype contract; ``deq`` appends the fixpipe deq pack."""
        if tensor.ndim == 0 or tensor.numel() == 0:
            return tensor
        if slot.row_window is not None:
            start, length = slot.row_window
            tensor = WeightTransforms.ensure_nd(tensor)[start : start + length].contiguous()
        if slot.row_repack is not None:
            tensor = slot.row_repack(tensor)
        if slot.weight_dtype is not None:
            tensor = WeightTransforms.ensure_nd(tensor).to(slot.weight_dtype)
        return WeightTransforms.deq_scale(tensor) if deq else tensor

    @staticmethod
    def deq_scale(
        scale: torch.Tensor,
        dst: torch.Tensor | None = None,
        *,
        registry: list[DeqReplay] | None = None,
    ) -> torch.Tensor:
        """Repack an fp32 deq scale into the fixpipe format (flattened ``[N]`` -> ``[2N]`` even lanes, TF32); int64
        bit patterns pass through raw. Fresh packs record ``(fn, scale, dst)`` — exactly once, at creation; passing
        the recorded ``dst`` re-packs in place without re-registering, so replays stay idempotent.
        """
        if scale.dtype == torch.int64:
            return scale
        if dst is None:
            dst = scale.new_zeros(scale.numel() * 2, dtype=torch.float32)
            if registry is not None:
                registry.append(DeqReplay(WeightTransforms.deq_scale, scale, dst))
        dst[0::2] = scale.reshape(-1).to(torch.float32)
        return dst

    @staticmethod
    def replay(registry: list[DeqReplay]) -> None:
        """Re-execute each recorded pack fn against its source, in place (EPLB commit refresh)."""
        for fn, scale, dst in registry:
            fn(scale, dst)


class _TensorRepr:
    """
    A simple class to provide a string representation of a tensor or an iterable of tensors.

    Attributes:
        value (Any): The tensor or iterable of tensors to represent, or any other object. If the value is not a tensor
            or iterable of tensors, its standard representation is used.
        max_it (int | None): The maximum number of items to show in the representation for iterables. If the iterable
            has more items than `max_it`, an ellipsis ("...") is used as padding. If `max_it <= 0`, all items are shown.
    """

    def __init__(self, value: Any, /, *, max_it: int | None = 3) -> None:
        self.value: Any = value
        self.max_it: int = max_it if isinstance(max_it, int) else 0

    def _prune_list_repr(self, repr_list: list[str], /) -> list[str]:
        """Prune a list of string representations to a maximum number of items, adding an ellipsis if pruned."""
        repr_set: set[str] = set()
        pruned_repr_list: list[str] = []
        last_item_is_ellipsis = False
        for i, s in enumerate(repr_list):
            if i >= self.max_it and self.max_it > 0:
                if not last_item_is_ellipsis:
                    last_item_is_ellipsis = True
                    pruned_repr_list.append("...")
                break
            if s in repr_set:
                if not last_item_is_ellipsis:
                    last_item_is_ellipsis = True
                    pruned_repr_list.append("...")
                continue
            last_item_is_ellipsis = False
            pruned_repr_list.append(s)
            repr_set.add(s)
        return pruned_repr_list

    def _single_tensor_repr(self, tensor: torch.Tensor, /) -> str:
        tensor_info: list[str] = [f"shape={tuple(tensor.shape)}"]
        if not tensor.is_contiguous():
            tensor_info.append(f"stride={tensor.stride()}")
        tensor_info.append(f"dtype={str(tensor.dtype).strip().lstrip('torch.')}")
        if tensor.device.type == "npu" and (tensor_format := torch_npu.get_npu_format(tensor)) != torch_npu.Format.ND:
            tensor_info.append(f"format={str(tensor_format)}")
        return f"Tensor({', '.join(tensor_info)})"

    def _iterable_tensor_repr(self, iterable: torch.Tensor | Sequence[torch.Tensor], /) -> str:
        if isinstance(iterable, torch.Tensor):
            return self._single_tensor_repr(iterable)
        if len(iterable) == 0:
            return "TensorList(len=0)"
        tensor_repr_list = self._prune_list_repr([self._single_tensor_repr(t) for t in iterable])
        return f"TensorList(len={len(iterable)}, items=[{', '.join(tensor_repr_list)}])"

    def _iterable_tensor_2d_repr(
        self, iterable: torch.Tensor | Sequence[torch.Tensor] | Sequence[Sequence[torch.Tensor]], /
    ) -> str:
        if isinstance(iterable, torch.Tensor):
            return self._single_tensor_repr(iterable)
        if all(isinstance(t, torch.Tensor) for t in iterable):
            iterable = cast(Sequence[torch.Tensor], iterable)
            return self._iterable_tensor_repr(iterable)
        iterable = cast(Sequence[Sequence[torch.Tensor]], iterable)
        if len(iterable) == 0:
            return "TensorList2D(len=0)"
        iterable_repr_list = self._prune_list_repr([self._iterable_tensor_repr(t) for t in iterable])
        return f"TensorList2D(len={len(iterable)}, items=[{', '.join(iterable_repr_list)}])"

    def __bool__(self) -> bool:
        """False only when the value is a tensor or iterable of tensors and all tensors are empty (numel() == 0).
        Otherwise, True. This is used to determine whether to include the attribute in the string representation.
        """
        value: Any = self.value
        if isinstance(value, torch.Tensor):
            return value.numel() > 0
        if isinstance(value, Sequence) and all(isinstance(t, torch.Tensor) for t in value):
            return any(t.numel() > 0 for t in cast(Sequence[torch.Tensor], value))
        if isinstance(value, Sequence) and all(
            isinstance(t, Sequence) and all(isinstance(tt, torch.Tensor) for tt in t) for t in value
        ):
            return any(any(tt.numel() > 0 for tt in t) for t in cast(Sequence[Sequence[torch.Tensor]], value))
        return True

    def __repr__(self) -> str:
        value = self.value
        if isinstance(value, torch.Tensor):
            return self._single_tensor_repr(value)
        if isinstance(value, Sequence) and all(isinstance(t, torch.Tensor) for t in value):
            return self._iterable_tensor_repr(value)
        if isinstance(value, Sequence) and all(
            isinstance(t, Sequence) and all(isinstance(tt, torch.Tensor) for tt in t) for t in value
        ):
            return self._iterable_tensor_2d_repr(value)
        return repr(value)

    def __str__(self) -> str:
        return self.__repr__()


class AttributeSetterMixin:
    """A mixin that allows setting attributes safely without raising AttributeError for missing attributes. This is
    useful for handling C++ extension objects that may not have all attributes defined in all versions. The class will
    simply ignore attempts to set attributes that do not exist, while allowing setting existing attributes as usual.

    Additionally, a context manager interface is provided for checking the incoming value before setting the attribute.
    The value is only set if the attribute exists and the optional `match_condition` is satisfied.

    Good for backwards compatibility. For subclasses, :mod:`AttributeSetterMixin` must be the first parent class in the
    inheritance chain to work properly (i.e., the second object in the method resolution order (MRO)).

    **Notes**: Only works for classes with pure class attributes or `__slots__` defined.

    Example usage::

        class Model:
            __slots__ = ["some_existing_attr"]  # or set as a class attribute explicitly if not using __slots__


        class MyModel(AttributeSetterMixin, Model):
            _on_missing_attr = "ignore"  # silently ignore missing attributes


        model = MyModel()
        model.some_existing_attr = 42  # sets the attribute as usual
        model.some_missing_attr = "hello"  # does nothing, no error raised

        with model.condition(lambda v: isinstance(v, int) and v > 0):
            model.some_existing_attr = 100  # sets because condition is met
            model.some_existing_attr = -1  # does not set because condition is not met

        print(model.some_existing_attr)  # prints 100, because the -1 assignment was ignored
    """

    _on_missing_attr: Literal["raise", "warn", "ignore"] = "warn"
    """Behavior when attempting to set a missing attribute. If `warn`, a logger must be provided to log a warning."""
    _logger: Logger | None = logger
    """Optional logger for warning about missing attributes. If None, no warnings will be logged."""
    _repr_item: int = 3
    """Maximum number of items to show in the string representation of iterable attributes."""

    def __init_subclass__(cls) -> None:
        if cls.__mro__[1] is not AttributeSetterMixin:
            raise TypeError(
                f"{cls.__name__} inherits from AttributeSetterMixin but does not have AttributeSetterMixin as the first"
                f" parent class. Use `class {cls.__name__}(AttributeSetterMixin, ...)` to define the subclass, instead."
            )

    def _get_thread_local(self) -> threading.local:
        """Lazily initialize a per-instance, per-thread local storage without going through __setattr__."""
        try:
            return object.__getattribute__(self, "_thread_local")
        except AttributeError:
            local = threading.local()
            object.__setattr__(self, "_thread_local", local)
            return local

    def __setattr__(self, name: str, value: Any) -> None:
        if not (hasattr(type(self), name) or name in self.__dict__):
            if self._on_missing_attr == "raise":
                raise AttributeError(f"{type(self).__name__} has no attribute {name}.")
            elif self._on_missing_attr == "warn" and self._logger:
                self._logger.warning(
                    "%s has no attribute %s. Your `xlite` version might be incompatible.", type(self).__name__, name
                )
            return
        match_conditions: list[Callable[..., bool]] = getattr(self._get_thread_local(), "match_conditions", [])
        if not all(condition(value) for condition in match_conditions):
            return
        super().__setattr__(name, value)

    @contextmanager
    def condition(self, match_condition: Callable[..., bool], /) -> Generator["AttributeSetterMixin", None, None]:
        """Context manager that gates attribute setting on `match_condition`. Supports nested conditions, which are
        combined with logical AND.

        Args:
            match_condition (Callable[..., bool]): A callable that takes the value to be set and returns a boolean
                indicating whether the value should be set to the instance attribute.

        Usage::

            with obj.condition(lambda v: v > 0):
                obj.some_attr = 42  # only set if 42 > 0
                obj.some_attr = -1  # will not set because -1 > 0 is False

            print(obj.some_attr)  # prints 42, because the second assignment was ignored
        """
        local = self._get_thread_local()
        previous = getattr(local, "match_conditions", [])
        local.match_conditions = previous + [match_condition]
        try:
            yield self
        finally:
            local.match_conditions = previous  # always restore, even on exception

    def __repr__(self) -> str:
        repr_list = [
            f"{attr}={val_repr!r}"
            for attr in dir(self)
            if not attr.startswith("_")
            and not callable(value := getattr(self, attr))
            and (val_repr := _TensorRepr(value, max_it=self._repr_item))
        ]
        return f"{type(self).__name__}({', '.join(repr_list)})"

    def __str__(self) -> str:
        return self.__repr__()


class XModel(AttributeSetterMixin, Model):
    """:mod:`xlite._C.Model` subclass with safe attribute setting for better backwards compatibility."""


class XModelConfig(AttributeSetterMixin, ModelConfig):
    """:mod:`xlite._C.ModelConfig` subclass with safe attribute setting for better backwards compatibility."""


def get_nested_attr(obj: Any, /, *attrs: str, default: Any = None, raises: bool = False) -> Any:
    """Get/collect a nested attribute from an object.

    The attribute path is specified as a sequence of attribute names. If any attribute in the path is missing, the
    function returns the specified default value (which is None by default).

    Args:
        obj (Any): Root object.
        *attrs (str): Sequence of attribute names to traverse.
        default (Any, keyword-only, default=None): Default value to return if any attribute is missing.
        raises (bool, keyword-only, default=False): Whether to raise an error if any attribute is missing.

    Returns:
        Any: The resolved nested attribute.
    """
    current = obj
    for attr in attrs:
        if (current := getattr(current, attr, _MISSING)) is _MISSING:
            if raises:
                raise AttributeError(f"{type(obj).__name__} has no attribute {'.'.join(attrs)} (failed at {attr}).")
            return default
    return current


def get_dotted_attr(obj: Any, dotted_attr: str, /, *, default: Any = None, raises: bool = False) -> Any:
    """Get a nested attribute from an object using a dotted attribute string.

    This is a convenience wrapper around :func:`get_nested_attr` that allows specifying the attribute path as a single
    dotted string.

    Args:
        obj (Any): Root object.
        dotted_attr (str): Dotted attribute string, e.g., "foo.bar.baz" to access `obj.foo.bar.baz`.
        default (Any, keyword-only, default=None): Default value to return if any attribute is missing.
        raises (bool, keyword-only, default=False): Whether to raise an error if any attribute is missing.

    Returns:
        Any: The resolved nested attribute.
    """
    return get_nested_attr(obj, *dotted_attr.split("."), default=default, raises=raises)


class WeightGetterConfig(TypedDict, total=False):
    """Configuration dictionary for layer weight extraction in :meth:`get_layer_weights`.

    This class is written as a TypedDict for better type checking with `mypy` in the `xlite` module.
    """

    mask: Sequence[bool] | None
    secondary_flattening: str | slice | None
    post_processor: Callable[[torch.Tensor], torch.Tensor] | None
    check_is_contiguous: bool


def get_layer_attrs(
    layers: Sequence[Any],
    /,
    *layer_attrs: str,
    mask: Sequence[bool] | None = None,
    secondary_flattening: str | slice | None = None,
) -> list[Any]:
    """Collect a dotted attribute across ``layers``; the first candidate yielding a non-empty list wins.

    Args:
        layers (Sequence[Any]): Sequence of objects to collect from.
        *layer_attrs (str): Dotted attribute candidate(s) to retrieve (`layers[i].[layer_attr]`), e.g.,
            "self_attn.q_norm.weight". The first candidate returning a non-empty list is used.
        mask (Sequence[bool] | None, optional): Per-layer inclusion mask (same length as `layers`). With a mask the
            returned list keeps `layers`' length, with masked-out or missing entries replaced by the dummy
            placeholder. Mutually exclusive with `secondary_flattening`.
        secondary_flattening (str | slice | None, optional): The retrieved attribute is a list to flatten further —
            either the slice of it given by `slice`, or a leading count read from a sibling dotted attribute
            (e.g., "experts.routed_experts.local_num_experts"). Mutually exclusive with `mask`.

    Returns:
        list[Any]: The collected attributes (empty when every candidate is empty).
    """
    if mask is not None:
        if secondary_flattening is not None:
            raise ValueError("Cannot specify both `mask` and `secondary_flattening` at the same time.")
        if len(mask) != len(layers) or not all(isinstance(m, bool) for m in mask):
            raise ValueError("`mask` must be a list of booleans with the same length as `layers`.")

    for layer_attr in layer_attrs:
        if not isinstance(layer_attr, str):
            raise TypeError(f"layer_attr must be a string or list of strings, got {type(layer_attr)}.")
        if not secondary_flattening and mask is not None:
            attrs = [
                attr
                if wt_mask and (attr := get_dotted_attr(layer, layer_attr, default=None)) is not None
                else WeightTransforms.dummy
                for layer, wt_mask in zip(layers, mask)
            ]
        elif not secondary_flattening:  # and mask is None
            attrs = [attr for layer in layers if (attr := get_dotted_attr(layer, layer_attr, default=None)) is not None]
        elif isinstance(secondary_flattening, str):
            attrs = [
                attr
                for layer in layers
                if (attr_lst := get_dotted_attr(layer, layer_attr, default=[])) is not None
                for attr in attr_lst[: get_dotted_attr(layer, secondary_flattening, default=0)]
            ]
        elif isinstance(secondary_flattening, slice):
            attrs = [
                attr
                for layer in layers
                if (attr_lst := get_dotted_attr(layer, layer_attr, default=[])) is not None
                for attr in attr_lst[secondary_flattening]
            ]
        else:
            raise ValueError(
                f"Invalid type for secondary_flattening: {type(secondary_flattening)}. Expected str, slice, or None."
            )
        if attrs:
            return attrs
    return []


def get_layer_weights(
    layers: Sequence[nn.Module],
    /,
    *layer_attrs: str,
    mask: Sequence[bool] | None = None,
    secondary_flattening: str | slice | None = None,
    post_processor: Callable[[torch.Tensor], torch.Tensor] | None = None,
    check_is_contiguous: bool = True,
) -> list[torch.Tensor]:
    """Extract specified weights from a sequence of layers.

    A tensor-specialized :func:`get_layer_attrs` — see it for the candidate/mask/secondary-flattening semantics.
    On top of the raw collection: `post_processor` is applied to each real tensor (placeholders are left unchanged),
    and every returned tensor must be contiguous unless `check_is_contiguous` is disabled.

    Args:
        layers (Sequence[nn.Module]): Sequence of layers to retrieve weights from.
        post_processor (Callable[[torch.Tensor], torch.Tensor] | None, optional): Function applied to each real
            tensor before returning the final list of weights.
        check_is_contiguous (bool, optional): If True (default), raise a ValueError when any retrieved tensor is not
            contiguous in memory.

    Returns:
        list[torch.Tensor]: List of retrieved weights.
    """
    weights = cast(
        list[torch.Tensor],
        get_layer_attrs(layers, *layer_attrs, mask=mask, secondary_flattening=secondary_flattening),
    )
    if post_processor:
        weights = WeightTransforms.transform(weights, post_processor)
    if check_is_contiguous and not all(weight.is_contiguous() for weight in weights):
        raise ValueError("xlite: Found non-contiguous tensor in the retrieved weights.")
    return weights


def get_sliced_weights(
    layers: Sequence[nn.Module],
    /,
    source: str,
    mask: Sequence[bool] | None,
    slices: Mapping[str, tuple[int, int]],
    post: Callable[[torch.Tensor], torch.Tensor] | None = None,
) -> dict[str, list[torch.Tensor]]:
    """Split one :func:`get_layer_weights` collection into per-slot row windows; ``post`` applies to real slices."""
    fused = get_layer_weights(layers, source, mask=mask)
    return {
        slot: WeightTransforms.transform(
            fused, partial(WeightTransforms.slot_contract, MatmulSlot(slot, source, row_window=window, row_repack=post))
        )
        for slot, window in slices.items()
    }
