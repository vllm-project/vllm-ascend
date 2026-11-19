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
from collections.abc import Callable, Generator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from functools import partial
from logging import Logger
from typing import Any, Literal, TypedDict, cast

import torch
import torch.nn as nn
import torch_npu
from vllm.logger import logger
from xlite._C import Model, ModelConfig

_MISSING = object()
"""Unique sentinel for missing attributes in this module."""
_DUMMY_TENSOR = torch.empty(0)
"""Current placeholder substituted for missing or masked tensors."""
_DUMMY_ATTR = "_xlite_dummy"
"""Attribute set on dummy placeholders so they remain identifiable after rebinding."""
setattr(_DUMMY_TENSOR, _DUMMY_ATTR, True)


def set_dummy_tensor(tensor: torch.Tensor) -> None:
    """Rebind the module-level placeholder and tag the new tensor.

    Consumers that resolve :data:`_DUMMY_TENSOR` through this module's globals see the new value. Tagging the object
    keeps previously issued placeholders recognisable as dummy tensors after later rebinds.

    Args:
        tensor (torch.Tensor): The new placeholder tensor, typically allocated on the target device and in the model
            dtype.
    """
    global _DUMMY_TENSOR
    _DUMMY_TENSOR = tensor
    setattr(tensor, _DUMMY_ATTR, True)


def is_dummy_tensor(tensor: torch.Tensor) -> bool:
    """Check whether ``tensor`` is a dummy placeholder.

    A tensor is dummy when it is empty (``numel() == 0``) or was tagged by :func:`set_dummy_tensor`. The object marker
    survives later rebinds of the module-level :data:`_DUMMY_TENSOR`.

    Args:
        tensor (torch.Tensor): The tensor to test.

    Returns:
        bool: True if ``tensor`` is a dummy placeholder.
    """
    return tensor.numel() == 0 or bool(getattr(tensor, _DUMMY_ATTR, False))


def has_real_tensor(tensors: Sequence[torch.Tensor]) -> bool:
    """Check whether any tensor in the sequence is a real (non-dummy) tensor."""
    return any(not is_dummy_tensor(t) for t in tensors)


def transform_weight(tensor: torch.Tensor, transform: Callable[[torch.Tensor], torch.Tensor]) -> torch.Tensor:
    """Apply ``transform`` to a real weight, leaving dummy placeholders untouched."""
    return tensor if is_dummy_tensor(tensor) else transform(tensor)


def transform_weights(
    tensors: Sequence[torch.Tensor], transform: Callable[[torch.Tensor], torch.Tensor]
) -> list[torch.Tensor]:
    """Apply ``transform`` to real weights while preserving dummy placeholders."""
    return [transform_weight(tensor, transform) for tensor in tensors]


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

    This is a convenience wrapper around :meth:`_get_nested_attr` that allows specifying the attribute path as a single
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


def get_layer_weights(
    layers: Sequence[nn.Module],
    /,
    *layer_attrs: str,
    mask: Sequence[bool] | None = None,
    secondary_flattening: str | slice | None = None,
    post_processor: Callable[[torch.Tensor], torch.Tensor] | None = None,
    check_is_contiguous: bool = True,
    **kwargs: Any,
) -> list[torch.Tensor]:
    """Extract specified weights from a sequence of layers with optional secondary flattening and post-processing.

    This function retrieves the specified attribute (e.g., "self_attn.q_proj.weight") from each layer in the provided
    sequence. If `secondary_flattening` is specified, it will further expand the retrieved attribute as a list and
    collect all items from these lists across layers. An optional `post_processor` can be applied to each retrieved
    tensor before returning the final list of weights.

    Args:
        layers (Sequence[nn.Module]): Sequence of layers to retrieve weights from.
        *layer_attrs (str): Dotted attribute string(s) specifying the layer attribute candidate(s) to check and
            retrieve (`layers[i].[layer_attr]`), e.g., "self_attn.q_norm.weight".

            For a list of string candidates, the first one returning a non-empty list of weights is used.
        mask (Sequence[bool] | None, optional): Per layer mask. If specified, a boolean mask indicating which layers to
            include in the weight retrieval; mask must be a list of booleans with the same length as `layers`.

            When `mask` is specified, the returned list of weights will have the same length as `layers`, with
            missing weights replaced by a placeholder tensor (:data:`_DUMMY_TENSOR`).

            Cannot be specified at the same time as `secondary_flattening`.
        secondary_flattening (str | slice | None, optional): If specified, indicates that the retrieved layer attribute
            is a list of tensors and we need to further flatten it. The expansion can be specified as:

            - `str`: A dotted attribute string such that `layers[i].[secondary_flattening]` gives the number of items
              to flatten for that layer.
            - `slice`: A slice specifying how to slice `layers[i].[layer_attr]` and then flatten the sliced part.
            - `None`: No secondary flattening; `layers[i].[layer_attr]` is directly collected.

            Cannot be specified at the same time as `mask`.
        post_processor (Callable[[torch.Tensor], torch.Tensor] | None, optional): An optional function to apply to
            each retrieved tensor before returning the final list of weights. Dummy placeholders are left unchanged.
        check_is_contiguous (bool, optional): If True, checks that each retrieved tensor is contiguous in memory. If
            any tensor is not contiguous, a ValueError is raised. Default is True.
        **kwargs: Additional keyword arguments for future extensions.

    Returns:
        list[torch.Tensor]: List of retrieved weights.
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
            weights = [
                weight
                if wt_mask and (weight := get_dotted_attr(layer, layer_attr, default=None)) is not None
                else _DUMMY_TENSOR
                for layer, wt_mask in zip(layers, mask)
            ]
        elif not secondary_flattening:  # and mask is None
            weights = [
                weight for layer in layers if (weight := get_dotted_attr(layer, layer_attr, default=None)) is not None
            ]
        elif isinstance(secondary_flattening, str):
            weights = [
                weight
                for layer in layers
                if (weight_lst := get_dotted_attr(layer, layer_attr, default=[])) is not None
                for weight in weight_lst[: get_dotted_attr(layer, secondary_flattening, default=0)]
            ]
        elif isinstance(secondary_flattening, slice):
            weights = [
                weight
                for layer in layers
                if (weight_lst := get_dotted_attr(layer, layer_attr, default=[])) is not None
                for weight in weight_lst[secondary_flattening]
            ]
        else:
            raise ValueError(
                f"Invalid type for secondary_flattening: {type(secondary_flattening)}. Expected str, slice, or None."
            )

        if post_processor:
            weights = transform_weights(weights, post_processor)
        if check_is_contiguous and not all(weight.is_contiguous() for weight in weights):
            raise ValueError("xlite: Found non-contiguous tensor in the retrieved weights.")

        if weights:
            return weights
    return []


def _ensure_nd(t: torch.Tensor) -> torch.Tensor:
    """Return ``t`` in ND layout (row ops on FRACTAL_NZ tensors would corrupt data)."""
    if torch_npu.get_npu_format(t) == torch_npu.Format.FRACTAL_NZ:  # type: ignore[attr-defined]
        return torch_npu.npu_format_cast(t, torch_npu.Format.ND)  # type: ignore[attr-defined]
    return t


def _to_fp32(t: torch.Tensor) -> torch.Tensor:
    """Cast a weight/bias tensor to fp32 (GLM5 indexer / MHC params are fp32-native)."""
    return _ensure_nd(t).to(torch.float32)


@dataclass(frozen=True)
class MatmulSlot:
    """One matmul binding: source path plus its row/dtype/quant contract."""

    xlite: str
    source: str
    row_slice: tuple[int, int] | None = None
    row_repack: Callable[[torch.Tensor], torch.Tensor] | None = None
    weight_dtype: torch.dtype | None = None
    allow_quant: bool = True


def transform_deq_scale(deq_scale: torch.Tensor) -> torch.Tensor:
    """Repack a dequantization scale into the fixpipe hardware's expected format.

    Data is stored in ``uint64_t``: the upper 32 bits are 0 and the lower 32 bits hold an FP32 value whose lower 10
    bits are not involved in computation, making the effective data format TF32.

    Args:
        deq_scale (torch.Tensor): The original dequantization scale tensor.

    Returns:
        torch.Tensor: The repacked scale tensor for fixpipe computation.
    """
    if deq_scale.dtype == torch.int64:
        return deq_scale
    deq_scale_fp32 = deq_scale.to(torch.float32)
    scale = deq_scale_fp32.new_zeros(deq_scale.shape[0] * 2)
    scale[0::2] = deq_scale_fp32[0::1]
    return scale


def slot_transform(slot: MatmulSlot, tensor: torch.Tensor) -> torch.Tensor:
    """Apply the slot's row contract to one weight/side tensor (slice, then repack, then cast)."""
    if tensor.ndim == 0 or tensor.numel() == 0:
        return tensor

    def _apply(t: torch.Tensor) -> torch.Tensor:
        if slot.row_slice is not None:
            start, length = slot.row_slice
            t = _ensure_nd(t)[start : start + length].contiguous()
        if slot.row_repack is not None:
            t = slot.row_repack(t)
        if slot.weight_dtype is not None:
            t = _ensure_nd(t).to(slot.weight_dtype)
        return t

    return transform_weight(tensor, _apply)


def slot_deq_transform(slot: MatmulSlot, tensor: torch.Tensor) -> torch.Tensor:
    """Slot row contract followed by the fixpipe repack, for deq_scale-like side tensors."""
    return transform_weight(tensor, lambda t: transform_deq_scale(slot_transform(slot, t)))


def init_matmul_weights(
    model: Model,
    layers: Sequence[nn.Module],
    slot: MatmulSlot,
    *,
    mask: Sequence[bool] | None = None,
    quantized: bool,
) -> None:
    """Bind one matmul slot: main weight plus quant side tensors (when ``quantized``).

    Args:
        model (Model): The xlite model to write the bound weights into.
        layers (Sequence[nn.Module]): The transformer layers to extract weights from.
        slot (MatmulSlot): The slot to bind (xlite attribute name, source path, row/dtype/quant contract).
        mask (Sequence[bool] | None): Optional mask to select specific layers for weight extraction. See
            :meth:`get_layer_weights` for details.
        quantized (bool): Whether the checkpoint serves quantized matmuls (binds the side tensors when True).
    """
    source = slot.source
    row_contract = partial(slot_transform, slot)
    deq_contract = partial(slot_deq_transform, slot)
    setattr(model, slot.xlite, get_layer_weights(layers, f"{source}.weight", mask=mask, post_processor=row_contract))
    if not quantized:
        return

    # DSA's indexer has shared layers (no own weights), so `mask` pads them with `_DUMMY_TENSOR`; the list is
    # thus never empty and a naive `len() > 0` check would misclassify dynamic-quant matmuls as static. Static
    # quant is when `aclnn_input_scale_reciprocal` exists and at least one entry is a real (non-dummy) tensor.
    input_scale = get_layer_weights(layers, f"{source}.aclnn_input_scale_reciprocal", mask=mask)
    if not slot.allow_quant:
        scale_path = f"{source}.weight_scale"
        scales = input_scale if has_real_tensor(input_scale) else get_layer_weights(layers, scale_path, mask=mask)
        if has_real_tensor(scales):
            raise ValueError(
                f"xlite: {source} is quantized in this checkpoint, but this slot only supports native-dtype weights"
            )
    static = has_real_tensor(input_scale)
    if static:
        setattr(model, f"{slot.xlite}_input_scale", input_scale)
        setattr(
            model,
            f"{slot.xlite}_input_offset",
            get_layer_weights(layers, f"{source}.aclnn_input_offset", mask=mask),
        )
        setattr(
            model,
            f"{slot.xlite}_quant_bias",
            get_layer_weights(layers, f"{source}.quant_bias", mask=mask, post_processor=row_contract),
        )
    deq_source = f"{source}.deq_scale" if static else f"{source}.weight_scale"
    setattr(
        model,
        f"{slot.xlite}_deq_scale",
        get_layer_weights(layers, deq_source, mask=mask, post_processor=deq_contract),
    )
