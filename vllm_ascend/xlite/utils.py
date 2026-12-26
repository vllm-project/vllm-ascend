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
from typing import Any, ClassVar, Final, Literal, NamedTuple, TypedDict, cast, overload

import torch
import torch.nn as nn
import torch_npu
from vllm.logger import logger
from xlite._C import Model, ModelConfig

_MISSING: Final = object()
"""Unique sentinel for missing attributes in this module."""


class DummyTensor(torch.Tensor):
    """Placeholder for missing or masked weights; the type is the marker."""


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


class WeightUtils:
    """Tensor transforms for weight binding."""

    dummy: ClassVar[torch.Tensor] = torch.empty(0).as_subclass(DummyTensor)
    """Placeholder for missing or masked tensors."""

    @classmethod
    def set_dummy(cls, tensor: torch.Tensor) -> None:
        """Rebind the placeholder (on the model's device and dtype)."""
        cls.dummy = tensor.as_subclass(DummyTensor)

    @staticmethod
    def is_dummy(tensor: torch.Tensor) -> bool:
        """True for the placeholder (by type) or any empty tensor."""
        return tensor.numel() == 0 or isinstance(tensor, DummyTensor)

    @staticmethod
    def has_real(*tensor_lists: Sequence[torch.Tensor]) -> bool:
        """True when every list holds a real (non-dummy) tensor."""
        return all(any(not WeightUtils.is_dummy(t) for t in tensors) for tensors in tensor_lists)

    @staticmethod
    def transform(tensors: Sequence[torch.Tensor], fn: Callable[[torch.Tensor], torch.Tensor]) -> list[torch.Tensor]:
        """Apply ``fn`` to real tensors while preserving placeholders."""
        return [t if WeightUtils.is_dummy(t) else fn(t) for t in tensors]

    @staticmethod
    def as_tuple(obj: Any, /) -> tuple[Any, ...]:
        """``obj`` as a tuple; a tensor becomes a 1-tuple."""
        if isinstance(obj, torch.Tensor):
            return (obj,)
        if isinstance(obj, Iterable):  # tensors are iterable too
            return tuple(obj)
        raise TypeError(f"expected a tensor or an iterable of them, got {type(obj).__name__}")

    @staticmethod
    def is_tensor_nz(tensor: torch.Tensor) -> bool:
        """True when the tensor is stored in FRACTAL_NZ format; CPU tensors never are."""
        if tensor.device.type != "npu":
            return False
        return torch_npu.get_npu_format(tensor) == torch_npu.Format.FRACTAL_NZ  # type: ignore[attr-defined]

    @staticmethod
    def all_tensors_zero(tensors: torch.Tensor | Sequence[torch.Tensor] | None) -> bool:
        """True when all real tensors are zero; None, empty, and dummies count as zero."""
        if tensors is None:
            return True
        if isinstance(tensors, torch.Tensor):
            tensors = (tensors,)
        tensors = [t for t in tensors if not WeightUtils.is_dummy(t)]
        return all(torch.allclose(t, t.new_zeros(1)) for t in tensors)

    @staticmethod
    def probe_nz(tensors: Sequence[torch.Tensor] | None) -> bool:
        """Whether a bound slot is NZ, probed from its first real entry."""
        logger.warning_once(
            "xlite: probe_nz is deprecated (removed at xlite 0.3.0); "
            "the backend auto-detects NZ weights since 0.2.0rc5."
        )
        first_real = next((t for t in tensors or () if t.ndim >= 2), None)
        return first_real is not None and WeightUtils.is_tensor_nz(first_real)

    @staticmethod
    def ensure_nd(tensor: torch.Tensor) -> torch.Tensor:
        """ND view of ``tensor`` (row ops on NZ tensors would corrupt the data)."""
        if WeightUtils.is_tensor_nz(tensor):
            return torch_npu.npu_format_cast(tensor, torch_npu.Format.ND)  # type: ignore[attr-defined]
        return tensor

    @staticmethod
    def slot_contract(slot: MatmulSlot, tensor: torch.Tensor, *, deq: bool = False) -> torch.Tensor:
        """Apply ``slot``'s row/dtype contract; ``deq`` appends the fixpipe deq pack."""
        if tensor.ndim == 0 or tensor.numel() == 0:
            return tensor
        if slot.row_window is not None:
            start, length = slot.row_window
            tensor = WeightUtils.ensure_nd(tensor)[start : start + length].contiguous()
        if slot.row_repack is not None:
            tensor = slot.row_repack(tensor)
        if slot.weight_dtype is not None:
            tensor = WeightUtils.ensure_nd(tensor).to(slot.weight_dtype)
        return WeightUtils.deq_scale(tensor) if deq else tensor

    @staticmethod
    def deq_scale(
        scale: torch.Tensor,
        dst: torch.Tensor | None = None,
        /,
        *,
        registry: dict[int | Literal[""], list[DeqReplay]] | None = None,
        layer: int | Literal[""] = "",
    ) -> torch.Tensor:
        """Pack an fp32 deq scale into fixpipe format ([N] -> [2N], TF32 lanes); int64 passes through.
        A creation-time pack with ``registry`` is recorded under ``layer`` for :meth:`replay`."""
        if scale.dtype == torch.int64:
            return scale
        if dst is None:
            dst = scale.new_zeros(scale.numel() * 2, dtype=torch.float32)
            if registry is not None:
                registry.setdefault(layer, []).append(DeqReplay(WeightUtils.deq_scale, scale, dst))
        dst[0::2] = scale.reshape(-1).to(torch.float32)
        return dst

    @staticmethod
    def replay(
        registry: dict[int | Literal[""], list[DeqReplay]],
        /,
        *,
        layer: int | Literal[""] | None = None,
    ) -> None:
        """Re-apply recorded packs in place; ``layer=None`` replays every bucket."""
        key_set: set[int | Literal[""]] = set(registry) if layer is None else {layer}
        for key in key_set:
            for fn, scale, dst in registry.get(key, []):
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
        if tensor.device.type == "npu" and (tensor_format := torch_npu.get_npu_format(tensor)) != torch_npu.Format.ND:  # type: ignore[attr-defined]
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

    @property
    def index_kpool(self) -> int:
        descriptor = getattr(ModelConfig, "index_kpool", None)
        if descriptor is None:
            return self.__dict__.get("_index_kpool_val", 1)
        return descriptor.__get__(self, type(self))

    @index_kpool.setter
    def index_kpool(self, value: int) -> None:
        descriptor = getattr(ModelConfig, "index_kpool", None)
        if descriptor is None:
            self.__dict__["_index_kpool_val"] = value
        else:
            descriptor.__set__(self, value)


def as_str_tuple(items: Sequence[str] | str) -> tuple[str, ...]:
    """Normalize a string or a sequence of strings to a tuple of strings."""
    return (items,) if isinstance(items, str) else tuple(items)


def get_nested_attr(obj: Any, attr: str, /, *attrs: str, default: Any = None, raises: bool = False) -> Any:
    """Get/collect a nested attribute from an object.

    The attribute path is specified as a sequence of attribute names. If any attribute in the path is missing, the
    function returns the specified default value (which is None by default).

    Args:
        obj (Any): Root object.
        attr (str): First attribute name to access.
        *attrs (str): Optional sequence of attribute names to traverse, in addition to :data:`attr`.
        default (Any, keyword-only, default=None): Default value to return if any attribute is missing.
        raises (bool, keyword-only, default=False): Whether to raise an error if any attribute is missing.

    Returns:
        Any: The resolved nested attribute.
    """
    current = obj
    for at in (path := (attr, *attrs)):
        if (current := getattr(current, at, _MISSING)) is _MISSING:
            if raises:
                raise AttributeError(f"{type(obj).__name__} has no attribute {'.'.join(path)} (failed at {at}).")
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
    post_fn: Callable[[torch.Tensor], torch.Tensor] | None
    post_layer_fn: Callable[[torch.Tensor, int], torch.Tensor] | None
    check_is_contiguous: bool


@overload
def get_layer_attrs(
    layers: Sequence[Any], attr: str, /, *attrs: str, return_list: Literal[False] = False, default: Any = _MISSING
) -> dict[int, Any]: ...
@overload
def get_layer_attrs(
    layers: Sequence[Any], attr: str, /, *attrs: str, return_list: Literal[True], default: Any = _MISSING
) -> list[Any]: ...


def get_layer_attrs(
    layers: Sequence[Any], attr: str, /, *attrs: str, return_list: bool = False, default: Any = _MISSING
) -> dict[int, Any] | list[Any]:
    """Collect a dotted attribute across ``layers``; the first candidate yielding any entry wins.

    Args:
        layers (Sequence[Any]): Objects to collect from.
        attr (str): First dotted attribute candidate, e.g. "self_attn.q_norm.weight".
        *attrs (str): Additional dotted attribute candidates, tried in order.
        return_list (bool, optional): Return an index-ordered list instead of a dict.
        default (Any, optional): Pad layers without the attribute; the ``_MISSING`` sentinel instead
            skips missing entries in a dict and raises in list mode.

    Returns:
        dict[int, Any] | list[Any]: Layer index to attribute, or one attribute per layer with ``return_list``.
    """
    layer_to_attr: dict[int, Any] = {}
    layer_attrs = (attr, *attrs)
    for candidate in layer_attrs:
        layer_to_attr = {
            i: value
            for i, layer in enumerate(layers)
            if (value := get_dotted_attr(layer, candidate, default=_MISSING)) is not _MISSING
        }
        if layer_to_attr:
            break
    if not return_list:  # return as dict
        return layer_to_attr if default is _MISSING else {i: layer_to_attr.get(i, default) for i in range(len(layers))}

    # return as list
    if len(layer_to_attr) == len(layers):
        return [layer_to_attr[i] for i in range(len(layers))]
    if default is not _MISSING:
        return [layer_to_attr.get(i, default) for i in range(len(layers))]
    raise ValueError(f"get_layer_attrs: {layer_attrs} missing on certain layers.")


def get_layer_weights(
    layers: Sequence[nn.Module],
    attr: str,
    /,
    *attrs: str,
    mask: Sequence[bool] | None = None,
    secondary_flattening: str | slice | None = None,
    post_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
    post_layer_fn: Callable[[torch.Tensor, int], torch.Tensor] | None = None,
    check_is_contiguous: bool = True,
) -> list[torch.Tensor]:
    """Extract weights from ``layers`` for the first candidate with a real (non-None) entry.

    ``mask`` pads the result to ``len(layers)`` with dummies; ``secondary_flattening`` expands per-layer
    lists into per-tensor entries. ``post_fn`` / ``post_layer_fn`` run on real tensors only; the latter
    receives each tensor's layer index and supersedes ``post_fn``.

    Args:
        layers (Sequence[nn.Module]): Layers to retrieve weights from.
        attr (str): First dotted attribute candidate to retrieve, e.g. "mlp.gate.weight".
        *attrs (str): Additional dotted attribute candidates, tried in order.
        mask (Sequence[bool] | None, optional): Per-layer inclusion mask (same length as ``layers``).
        secondary_flattening (str | slice | None, optional): The attribute is a list to flatten — by a
            slice, or by a count read from a sibling dotted attribute (``str``).
        post_fn (Callable | None, optional): Applied to each real tensor.
        post_layer_fn (Callable | None, optional): Applied to each real tensor with its layer index;
            supersedes ``post_fn``.
        check_is_contiguous (bool, optional): Raise when any retrieved tensor is non-contiguous.

    Returns:
        list[torch.Tensor]: Retrieved weights.
    """
    if mask is not None:
        if secondary_flattening is not None:
            raise ValueError("Cannot specify both `mask` and `secondary_flattening` at the same time.")
        if len(mask) != len(layers):
            raise ValueError("`mask` must be a list of booleans with the same length as `layers`.")

    layer_to_tensor = {
        idx: tensor for idx, tensor in get_layer_attrs(layers, attr, *attrs).items() if tensor is not None
    }
    if mask is not None:  # secondary_flattening is None
        _dummy = WeightUtils.dummy
        layer_to_tensor = {
            idx: (layer_to_tensor.get(idx, _dummy) if mask[idx] else _dummy) for idx in range(len(layers))
        }

    idxs: list[int] = []
    weights: list[torch.Tensor] = []
    for idx, tensors in sorted(layer_to_tensor.items()):
        if secondary_flattening is None:
            tensors = [tensors]
        else:
            if isinstance(secondary_flattening, str):
                tensors = tensors[: get_dotted_attr(layers[idx], secondary_flattening, raises=True)]
            else:
                tensors = tensors[secondary_flattening]
        idxs += [idx] * len(tensors)
        weights += tensors

    if post_layer_fn is not None:
        weights = [
            tensor if WeightUtils.is_dummy(tensor) else post_layer_fn(tensor, idx) for tensor, idx in zip(weights, idxs)
        ]
    elif post_fn is not None:
        weights = [tensor if WeightUtils.is_dummy(tensor) else post_fn(tensor) for tensor in weights]
    if check_is_contiguous and not all(weight.is_contiguous() or WeightUtils.is_dummy(weight) for weight in weights):
        raise ValueError("xlite: Found non-contiguous tensor in the retrieved weights.")
    return weights


def get_sliced_weights(
    layers: Sequence[nn.Module],
    source: str,
    /,
    *,
    mask: Sequence[bool] | None = None,
    slices: Mapping[str, tuple[int, int]],
    post_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
) -> dict[str, list[torch.Tensor]]:
    """Split a weight collection into per-slot row windows; ``post_fn`` repacks each slice."""
    fused = get_layer_weights(layers, source, mask=mask)
    return {
        slot: WeightUtils.transform(
            fused,
            partial(WeightUtils.slot_contract, MatmulSlot(slot, source, row_window=window, row_repack=post_fn)),
        )
        for slot, window in slices.items()
    }
