"""Specification, graph, device, and container classes for `zero_tensorflow`."""

from __future__ import annotations

import builtins
import contextlib
import enum
import threading
import weakref
from collections.abc import Callable, Iterator, Mapping, Sequence
from types import TracebackType
from typing import Optional, TypeAlias, TypeVar

from zero_tensorflow._typing import ArrayLikeProtocol, GradFnProtocol, TensorOperand
from zero_tensorflow.core_tensor import (
    _ACTIVE_MODULE_STACK,
    Tensor,
    Variable,
    _ModuleTrackerProtocol,
    _to_tensor,
    _wrap_tensor,
    to_dtype,
)
from zero_tensorflow.dtypes import DType
from zero_tensorflow.ragged import RaggedTensor
from zero_tensorflow.sparse import SparseTensor

from ml_switcheroo_compiler.core.config import EagerMode
from ml_switcheroo_compiler.core.tensor import Tensor as _CompilerTensor
from ml_switcheroo_compiler.tracing.state import global_tracing_state as _tracer
from ml_switcheroo_compiler.transforms.autodiff_rules.common import (
    UnconnectedGradients as _MscUnconnectedGradients,
)
from ml_switcheroo_compiler.transforms.autodiff_rules.vjp_registry import _VJP_REGISTRY
from ml_switcheroo_ir import LogicalGraph, LogicalNode
from ml_switcheroo_types import (
    Device as Tier0Device,
)
from ml_switcheroo_types import (
    DeviceType as Tier0DeviceType,
)
from ml_switcheroo_types import (
    Ok,
    parse_device_spec,
)
from ml_switcheroo_types import (
    TensorShape as Tier0TensorShape,
)
from ml_switcheroo_types import (
    TensorSpec as Tier0TensorSpec,
)
from zero_keras import ops as _k_ops
from zero_keras.contracts import _collect_layer_hierarchy, _extract_var_tensor
from zero_keras.layers import Layer as _KerasLayer
from zero_keras.tensors import KerasTensor
from zero_keras.tensors import Variable as _KerasVariable

__all__ = [
    "AggregationMethod",
    "CriticalSection",
    "DeviceSpec",
    "Graph",
    "IndexedSlices",
    "IndexedSlicesSpec",
    "Module",
    "Operation",
    "OptionalSpec",
    "RaggedTensorSpec",
    "RegisterGradient",
    "SparseTensorSpec",
    "TensorArray",
    "TensorArraySpec",
    "TensorShape",
    "TensorSpec",
    "TypeSpec",
    "UnconnectedGradients",
    "VariableAggregation",
    "VariableSynchronization",
    "type_spec_from_value",
]

_R = TypeVar("_R")
_GRADIENT_REGISTRY: dict[str, GradFnProtocol] = {}
_NAME_SCOPE_STACK: list[str] = []


def _normalize_dims(
    dims: TensorShape | Sequence[int | None] | int | TensorOperand,
) -> tuple[tuple[int | None, ...], bool]:
    """Normalize a shape specification into `(dims_tuple, is_unknown_rank)`.

    Args:
        dims: Input `TensorShape`, sequence of dimensions, scalar dimension, or `None`.

    Returns:
        tuple[tuple[int | None, ...], bool]: Normalized dimensions and unknown-rank flag.
    """
    if isinstance(dims, TensorShape):
        return (builtins.tuple(dims), dims._unknown_rank)
    if dims is None:
        return ((), True)
    if isinstance(dims, Tensor):
        dims = dims.numpy()
    if isinstance(dims, ArrayLikeProtocol):
        dims = dims.tolist()
    if isinstance(dims, int) and not isinstance(dims, bool):
        return ((dims,), False)
    if isinstance(dims, Sequence) and not isinstance(dims, (str, bytes)):
        parsed: list[int | None] = [
            int(d) if isinstance(d, int) and not isinstance(d, bool) else None for d in dims
        ]
        return (builtins.tuple(parsed), False)
    return ((), False)


class TensorShape(builtins.tuple[Optional[int], ...]):
    """Represents the shape of a `Tensor`."""

    _unknown_rank: bool

    def __new__(
        cls,
        dims: TensorShape | Sequence[int | None] | int | TensorOperand = (),
        *args: TensorOperand,
        **kwargs: TensorOperand,
    ) -> TensorShape:
        """Create a new `TensorShape` instance.

        Args:
            dims: A sequence of dimensions, an `int`, a `TensorShape`, or `None` for unknown rank.
            *args: Additional positional arguments.
            **kwargs: Additional keyword arguments.

        Returns:
            TensorShape: Constructed `TensorShape`.
        """
        del args, kwargs
        norm_dims, unknown = _normalize_dims(dims)
        instance = super().__new__(cls, norm_dims)
        instance._unknown_rank = unknown
        return instance

    @property
    def dims(self) -> list[int | None] | None:
        """Return list of dimensions, or `None` if rank is unknown.

        Returns:
            list[int | None] | None: Dimension list or `None`.
        """
        return None if self._unknown_rank else list(self)

    @property
    def ndims(self) -> int | None:
        """Return rank of this shape, or `None` if unknown.

        Returns:
            int | None: Number of dimensions or `None`.
        """
        return None if self._unknown_rank else len(self)

    @property
    def rank(self) -> int | None:
        """Return rank of this shape, or `None` if unknown.

        Returns:
            int | None: Number of dimensions or `None`.
        """
        return self.ndims

    def as_list(self) -> list[int | None]:
        """Return a list of integers or `None` for each dimension.

        Returns:
            list[int | None]: Dimension sizes.

        Raises:
            ValueError: If `self` has unknown rank (`dims is None`).
        """
        if self._unknown_rank:
            raise ValueError("as_list() is not defined on an unknown TensorShape.")
        return list(self)

    def is_compatible_with(
        self,
        other: TensorShape | Sequence[int | None] | int | TensorOperand,
    ) -> bool:
        """Return `True` if `self` is compatible with `other`.

        Args:
            other: Another `TensorShape` or shape-like sequence.

        Returns:
            bool: `True` if shapes have the same rank and compatible dimensions.
        """
        other_shape = other if isinstance(other, TensorShape) else TensorShape(other)
        if self._unknown_rank or other_shape._unknown_rank:
            return True
        if len(self) != len(other_shape):
            return False
        return all(
            d1 is None or d2 is None or d1 == d2 for d1, d2 in zip(self, other_shape, strict=False)
        )

    def merge_with(
        self,
        other: TensorShape | Sequence[int | None] | int | TensorOperand,
    ) -> TensorShape:
        """Return a `TensorShape` combining the information in `self` and `other`.

        Args:
            other: Another `TensorShape` or shape-like sequence.

        Returns:
            TensorShape: Merged `TensorShape`.

        Raises:
            ValueError: If `self` and `other` are not compatible.
        """
        other_shape = other if isinstance(other, TensorShape) else TensorShape(other)
        if not self.is_compatible_with(other_shape):
            raise ValueError(f"Shapes {self} and {other_shape} are not compatible.")
        if self._unknown_rank:
            return other_shape
        if other_shape._unknown_rank:
            return self
        return TensorShape(
            [d1 if d1 is not None else d2 for d1, d2 in zip(self, other_shape, strict=False)]
        )

    def concatenate(
        self,
        other: TensorShape | Sequence[int | None] | int | TensorOperand,
    ) -> TensorShape:
        """Return the concatenation of the dimension in `self` and `other`.

        Args:
            other: Another `TensorShape` or shape-like sequence.

        Returns:
            TensorShape: Concatenated `TensorShape`.
        """
        other_shape = other if isinstance(other, TensorShape) else TensorShape(other)
        if self._unknown_rank or other_shape._unknown_rank:
            return TensorShape(None)
        return TensorShape([*self, *other_shape])

    def is_fully_defined(self) -> bool:
        """Return `True` iff `self` is known rank and every dimension is specified.

        Returns:
            bool: `True` if rank and all dimensions are non-`None` integers.
        """
        return not self._unknown_rank and all(isinstance(d, int) for d in self)

    def assert_is_fully_defined(self) -> None:
        """Raise `ValueError` if `self` is not fully defined.

        Raises:
            ValueError: If `self` has unknown rank or any `None` dimension.
        """
        if not self.is_fully_defined():
            raise ValueError(f"Shape {self} is not fully defined")

    def assert_has_rank(self, rank: int) -> None:
        """Raise `ValueError` if `self` is not compatible with the given `rank`.

        Args:
            rank: Expected rank integer.

        Raises:
            ValueError: If `self` has a known rank not equal to `rank`.
        """
        if not self._unknown_rank and len(self) != rank:
            raise ValueError(f"Shape {self} must have rank {rank}")

    def assert_is_compatible_with(
        self,
        other: TensorShape | Sequence[int | None] | int | TensorOperand,
    ) -> None:
        """Raise `ValueError` if `self` is not compatible with `other`.

        Args:
            other: Another `TensorShape` or shape-like sequence.

        Raises:
            ValueError: If `self` and `other` are incompatible.
        """
        if not self.is_compatible_with(other):
            raise ValueError(f"Shapes {self} and {other!r} are incompatible")

    def with_rank(self, rank: int) -> TensorShape:
        """Return a shape based on `self` with the given `rank`.

        Args:
            rank: Required rank integer.

        Returns:
            TensorShape: Merged `TensorShape` of rank `rank`.
        """
        return self.merge_with(TensorShape([None] * rank))

    def with_rank_at_least(self, rank: int) -> TensorShape:
        """Return `self` if its rank is unknown or at least `rank`.

        Args:
            rank: Minimum required rank.

        Returns:
            TensorShape: `self`.

        Raises:
            ValueError: If `self` has known rank `< rank`.
        """
        if not self._unknown_rank and len(self) < rank:
            raise ValueError(f"Shape {self} must have rank at least {rank}")
        return self

    def with_rank_at_most(self, rank: int) -> TensorShape:
        """Return `self` if its rank is unknown or at most `rank`.

        Args:
            rank: Maximum allowed rank.

        Returns:
            TensorShape: `self`.

        Raises:
            ValueError: If `self` has known rank `> rank`.
        """
        if not self._unknown_rank and len(self) > rank:
            raise ValueError(f"Shape {self} must have rank at most {rank}")
        return self

    def num_elements(self) -> int | None:
        """Return the total number of elements, or `None` if shape is not fully defined.

        Returns:
            int | None: Product of dimensions if fully defined, else `None`.
        """
        if not self.is_fully_defined():
            return None
        prod = 1
        for d in self:
            prod *= int(d) if isinstance(d, int) else 0
        return prod

    def to_tier0_shape(self) -> Tier0TensorShape:
        """Project this `TensorShape` into a validated Tier-0 `ml_switcheroo_types.TensorShape`.

        Unknown (`None`) dimensions are encoded as `-1` dynamic dimensions in Tier-0 `TensorShape`.

        Returns:
            Tier0TensorShape: Validated Tier-0 `TensorShape` instance.
        """
        if self._unknown_rank:
            return Tier0TensorShape((-1,))
        return Tier0TensorShape(tuple(d if isinstance(d, int) else -1 for d in self))


class TypeSpec:
    """Specifies a TensorFlow value type."""

    @property
    def value_type(self) -> type:
        """Return the Python type for values that are compatible with this `TypeSpec`.

        Returns:
            type: Compatible Python value class.
        """
        return Tensor

    def is_compatible_with(self, spec_or_value: TypeSpec | Tensor | TensorOperand) -> bool:
        """Return `True` if `spec_or_value` is compatible with this `TypeSpec`.

        Args:
            spec_or_value: Candidate `TypeSpec` or value.

        Returns:
            bool: `True` if compatible.
        """
        return isinstance(spec_or_value, (type(self), self.value_type))

    def most_specific_compatible_type(self, other: TypeSpec) -> TypeSpec:
        """Return the most specific `TypeSpec` compatible with both `self` and `other`.

        Args:
            other: Another `TypeSpec`.

        Returns:
            TypeSpec: Compatible `TypeSpec`.

        Raises:
            ValueError: If `other` is not compatible with `self`.
        """
        if not isinstance(other, type(self)):
            raise ValueError(f"Types {self} and {other} are not compatible.")
        return self


class TensorSpec(TypeSpec):
    """Describes the shape and dtype of a dense `tf.Tensor`."""

    def __init__(
        self,
        shape: TensorShape | Sequence[int | None] | int | TensorOperand = (),
        dtype: DType | str | TensorOperand = DType.Float32,
        name: str | None = None,
        *args: TensorOperand,
        **kwargs: TensorOperand,
    ) -> None:
        """Initialize `TensorSpec`.

        Args:
            shape: Shape of the tensor (`TensorShape`, tuple, list, or `None`).
            dtype: Data type of the tensor (`DType` or string alias).
            name: Optional name for the tensor specification.
            *args: Additional positional arguments.
            **kwargs: Additional keyword arguments.
        """
        del args, kwargs
        self.shape: TensorShape = shape if isinstance(shape, TensorShape) else TensorShape(shape)
        self.dtype: DType = to_dtype(dtype)
        self.name: str | None = name

    @property
    def value_type(self) -> type[Tensor]:
        """Return the Python type represented by `TensorSpec`.

        Returns:
            type[Tensor]: `Tensor` class.
        """
        return Tensor

    def to_tier0_spec(self) -> Tier0TensorSpec:
        """Project this `TensorSpec` into a validated Tier-0 `ml_switcheroo_types.TensorSpec`.

        Returns:
            Tier0TensorSpec: Validated Tier-0 `TensorSpec` combining `shape` and `dtype`.
        """
        return Tier0TensorSpec(
            shape=self.shape.to_tier0_shape(),
            dtype=self.dtype.as_tier0_dtype,
        )

    def is_compatible_with(
        self,
        spec_or_tensor: TypeSpec | Tensor | Variable | TensorOperand,
    ) -> bool:
        """Return `True` if `spec_or_tensor` is compatible with this `TensorSpec`.

        Args:
            spec_or_tensor: Candidate `TensorSpec`, `Tensor`, or tensor-like value.

        Returns:
            bool: `True` if both `dtype` and `shape` are compatible.
        """
        if isinstance(spec_or_tensor, TensorSpec):
            return self.dtype == spec_or_tensor.dtype and self.shape.is_compatible_with(
                spec_or_tensor.shape
            )
        if isinstance(spec_or_tensor, (Tensor, Variable)):
            t_dt = to_dtype(spec_or_tensor.dtype)
            return t_dt == self.dtype and self.shape.is_compatible_with(spec_or_tensor.shape)
        return False

    @classmethod
    def from_tensor(
        cls,
        tensor: Tensor | Variable | TensorOperand,
        name: str | None = None,
    ) -> TensorSpec:
        """Return a `TensorSpec` that describes `tensor`.

        Args:
            tensor: Input `Tensor` or `Variable`.
            name: Optional specification name.

        Returns:
            TensorSpec: Specification matching `tensor`'s shape and dtype.
        """
        t = tensor if isinstance(tensor, (Tensor, Variable)) else Tensor(tensor)
        return cls(shape=t.shape, dtype=t.dtype or DType.Float32, name=name)

    from_value = from_tensor


class RaggedTensorSpec(TypeSpec):
    """Type specification for a `tf.RaggedTensor`."""

    def __init__(
        self,
        shape: TensorShape | Sequence[int | None] | TensorOperand = None,
        dtype: DType | str | TensorOperand = DType.Float32,
        ragged_rank: int | None = None,
        row_splits_dtype: DType | str | TensorOperand = DType.Int64,
        *args: TensorOperand,
        **kwargs: TensorOperand,
    ) -> None:
        """Initialize `RaggedTensorSpec`.

        Args:
            shape: Shape of the ragged tensor.
            dtype: Data type of flat values.
            ragged_rank: Number of ragged dimensions.
            row_splits_dtype: Data type of `row_splits` (`int32` or `int64`).
            *args: Additional positional arguments.
            **kwargs: Additional keyword arguments.
        """
        del args, kwargs
        self.shape = shape if isinstance(shape, TensorShape) else TensorShape(shape)
        self.dtype = to_dtype(dtype) or DType.Float32
        self.ragged_rank = ragged_rank if ragged_rank is not None else 1
        self.row_splits_dtype = to_dtype(row_splits_dtype) or DType.Int64

    @property
    def value_type(self) -> type[RaggedTensor]:
        """Return `RaggedTensor` as the value type.

        Returns:
            type[RaggedTensor]: `RaggedTensor` class.
        """
        return RaggedTensor

    @classmethod
    def from_value(cls, value: RaggedTensor) -> RaggedTensorSpec:
        """Construct a `RaggedTensorSpec` from a `RaggedTensor`.

        Args:
            value: Input `RaggedTensor`.

        Returns:
            RaggedTensorSpec: Specification describing `value`.
        """
        return cls(
            shape=value.shape,
            dtype=value.dtype,
            ragged_rank=value.ragged_rank,
        )


class SparseTensorSpec(TypeSpec):
    """Type specification for a `tf.SparseTensor`."""

    def __init__(
        self,
        shape: TensorShape | Sequence[int | None] | TensorOperand = None,
        dtype: DType | str | TensorOperand = DType.Float32,
        *args: TensorOperand,
        **kwargs: TensorOperand,
    ) -> None:
        """Initialize `SparseTensorSpec`.

        Args:
            shape: Dense shape of the sparse tensor.
            dtype: Data type of non-zero values.
            *args: Additional positional arguments.
            **kwargs: Additional keyword arguments.
        """
        del args, kwargs
        self.shape = shape if isinstance(shape, TensorShape) else TensorShape(shape)
        self.dtype = to_dtype(dtype) or DType.Float32

    @property
    def value_type(self) -> type[SparseTensor]:
        """Return `SparseTensor` as the value type.

        Returns:
            type[SparseTensor]: `SparseTensor` class.
        """
        return SparseTensor

    @classmethod
    def from_value(cls, value: SparseTensor) -> SparseTensorSpec:
        """Construct a `SparseTensorSpec` from a `SparseTensor`.

        Args:
            value: Input `SparseTensor`.

        Returns:
            SparseTensorSpec: Specification describing `value`.
        """
        return cls(shape=value.shape, dtype=_to_tensor(value.values).dtype)


class IndexedSlices:
    """Sparse representation of a set of tensor slices at given indices."""

    def __init__(
        self,
        values: Tensor | TensorOperand = None,
        indices: Tensor | TensorOperand = None,
        dense_shape: Tensor | Sequence[int] | TensorOperand = None,
        name: str | None = None,
    ) -> None:
        """Initialize `IndexedSlices`.

        Args:
            values: `Tensor` of any dtype with shape `[D0, D1, ..., Dn]`.
            indices: 1-D integer `Tensor` with shape `[D0]`.
            dense_shape: Optional 1-D integer `Tensor` or tuple containing the dense shape.
            name: Optional name for the `IndexedSlices`.
        """
        self.values: Tensor = (
            values if isinstance(values, Tensor) else Tensor(values if values is not None else [])
        )
        self.indices: Tensor = (
            indices
            if isinstance(indices, Tensor)
            else Tensor(indices if indices is not None else [], dtype=DType.Int32)
        )
        self.dense_shape: Tensor | None = (
            (
                dense_shape
                if isinstance(dense_shape, Tensor)
                else Tensor(dense_shape, dtype=DType.Int32)
            )
            if dense_shape is not None
            else None
        )
        self.name = name

    @property
    def shape(self) -> builtins.tuple[int, ...]:
        """Return the dense shape if known, else `self.values.shape`.

        Returns:
            tuple[int, ...]: Shape tuple.
        """
        if self.dense_shape is not None:
            raw = self.dense_shape.numpy()
            raw_list = raw.tolist() if isinstance(raw, ArrayLikeProtocol) else raw
            if isinstance(raw_list, list):
                return builtins.tuple(int(d) for d in raw_list if isinstance(d, (int, float)))
        return self.values.shape

    @property
    def dtype(self) -> DType | None:
        """Return the `DType` of `self.values`.

        Returns:
            DType | None: Value data type.
        """
        return self.values.dtype

    @property
    def device(self) -> str:
        """Return the device of `self.values`.

        Returns:
            str: Device string.
        """
        return self.values.device


class IndexedSlicesSpec(TypeSpec):
    """Type specification for `tf.IndexedSlices`."""

    def __init__(
        self,
        shape: TensorShape | Sequence[int | None] | TensorOperand = None,
        dtype: DType | str | TensorOperand = DType.Float32,
        indices_dtype: DType | str | TensorOperand = DType.Int64,
        dense_shape_dtype: DType | str | TensorOperand = None,
        *args: TensorOperand,
        **kwargs: TensorOperand,
    ) -> None:
        """Initialize `IndexedSlicesSpec`.

        Args:
            shape: Dense shape of the `IndexedSlices`.
            dtype: Data type of slice values.
            indices_dtype: Data type of slice indices.
            dense_shape_dtype: Optional data type of `dense_shape`.
            *args: Additional positional arguments.
            **kwargs: Additional keyword arguments.
        """
        del args, kwargs
        self.shape = shape if isinstance(shape, TensorShape) else TensorShape(shape)
        self.dtype = to_dtype(dtype) or DType.Float32
        self.indices_dtype = to_dtype(indices_dtype) or DType.Int64
        self.dense_shape_dtype = (
            to_dtype(dense_shape_dtype) if dense_shape_dtype is not None else None
        )

    @property
    def value_type(self) -> type[IndexedSlices]:
        """Return `IndexedSlices` as the value type.

        Returns:
            type[IndexedSlices]: `IndexedSlices` class.
        """
        return IndexedSlices


class OptionalSpec(TypeSpec):
    """Type specification for `tf.experimental.Optional` / `tf.data.experimental.Optional`."""

    def __init__(
        self,
        element_spec: TypeSpec | TensorOperand = None,
        *args: TensorOperand,
        **kwargs: TensorOperand,
    ) -> None:
        """Initialize `OptionalSpec`.

        Args:
            element_spec: Type specification of the wrapped optional element.
            *args: Additional positional arguments.
            **kwargs: Additional keyword arguments.
        """
        del args, kwargs
        self.element_spec = element_spec

    @classmethod
    def from_value(cls, value: TensorOperand) -> OptionalSpec:
        """Create an `OptionalSpec` from an optional value container.

        Args:
            value: Input optional value.

        Returns:
            OptionalSpec: Constructed `OptionalSpec`.
        """
        return cls(element_spec=type_spec_from_value(value))


class TensorArray:
    """Class wrapping dynamic-sized, per-time-step, write-once Tensor arrays."""

    def __init__(
        self,
        dtype: DType | str | TensorOperand = DType.Float32,
        size: int = 0,
        dynamic_size: bool = False,
        clear_after_read: bool = True,
        tensor_array_name: str | None = None,
        handle: TensorOperand = None,
        flow: TensorOperand = None,
        infer_shape: bool = True,
        element_shape: TensorShape | Sequence[int | None] | None = None,
        colocate_with_first_write_call: bool = True,
        name: str | None = None,
    ) -> None:
        """Initialize `TensorArray`.

        Args:
            dtype: Data type of elements in the array.
            size: Initial array size.
            dynamic_size: Whether writes past `size` dynamically grow the array.
            clear_after_read: Whether reading an element clears its slot.
            tensor_array_name: Optional array name.
            handle: Optional handle tensor.
            flow: Optional control-flow float scalar.
            infer_shape: Whether to infer uniform element shape from writes.
            element_shape: Optional expected shape of each element.
            colocate_with_first_write_call: Whether to colocate on first write.
            name: Optional operation name.
        """
        self.dtype: DType = to_dtype(dtype)
        self._size: int = max(0, size)
        self.dynamic_size = dynamic_size
        self.clear_after_read = clear_after_read
        self.tensor_array_name = tensor_array_name
        self.handle = handle
        self.flow = flow if isinstance(flow, Tensor) else Tensor(0.0, dtype=DType.Float32)
        self.infer_shape = infer_shape
        self.element_shape: TensorShape = (
            element_shape if isinstance(element_shape, TensorShape) else TensorShape(element_shape)
        )
        self.colocate_with_first_write_call = colocate_with_first_write_call
        self.name = name
        self._closed: bool = False
        self._buffer: list[Tensor | None] = [None] * self._size

    def size(self, name: str | None = None) -> Tensor:
        """Return the current number of slots in the `TensorArray`.

        Args:
            name: Optional operation name.

        Returns:
            Tensor: Scalar `int32` tensor containing the array size.
        """
        del name
        return Tensor(len(self._buffer), dtype=DType.Int32)

    def write(
        self,
        index: int,
        value: Tensor | TensorOperand,
        name: str | None = None,
    ) -> TensorArray:
        """Write `value` into `index` of the `TensorArray`.

        Args:
            index: Non-negative integer slot index.
            value: Value to write as a `Tensor`.
            name: Optional operation name.

        Returns:
            TensorArray: `self` with updated slot.

        Raises:
            IndexError: If `index` is out of bounds and `dynamic_size` is `False`.
        """
        del name
        if index < 0 or (index >= len(self._buffer) and not self.dynamic_size):
            raise IndexError(
                f"TensorArray index {index} out of bounds for size {len(self._buffer)}."
            )
        while index >= len(self._buffer):
            self._buffer.append(None)
        t_val = _wrap_tensor(_to_tensor(value, dtype=self.dtype))
        if self.infer_shape and self.element_shape.rank is None:
            self.element_shape = TensorShape(t_val.shape)
        self._buffer[index] = t_val
        return self

    def read(self, index: int, name: str | None = None) -> Tensor:
        """Read the value at `index` in the `TensorArray`.

        Args:
            index: Slot index to read.
            name: Optional operation name.

        Returns:
            Tensor: Tensor stored at `index` (or scalar zero if unwritten).

        Raises:
            IndexError: If `index` is out of bounds.
        """
        del name
        if index < 0 or index >= len(self._buffer):
            raise IndexError(
                f"TensorArray index {index} out of bounds for size {len(self._buffer)}."
            )
        item = self._buffer[index]
        res = item if item is not None else Tensor(0, dtype=self.dtype)
        if self.clear_after_read:
            self._buffer[index] = None
        return res

    def stack(self, name: str | None = None) -> Tensor:
        """Return the values in the `TensorArray` as a stacked `Tensor`.

        Args:
            name: Optional operation name.

        Returns:
            Tensor: Stacked tensor across all slots.
        """
        del name
        if not self._buffer:
            return Tensor([], dtype=self.dtype)
        elem_dims = [d if isinstance(d, int) else 1 for d in self.element_shape]
        default_t = (
            _k_ops.zeros(builtins.tuple(elem_dims), dtype=self.dtype.value)
            if elem_dims
            else _to_tensor(Tensor(0, dtype=self.dtype))
        )
        tensors = [_to_tensor(item) if item is not None else default_t for item in self._buffer]
        return _wrap_tensor(_k_ops.stack(tensors, axis=0))

    def unstack(
        self,
        value: Tensor | Sequence[TensorOperand],
        name: str | None = None,
    ) -> TensorArray:
        """Populate the `TensorArray` by unstacking `value` along dimension 0.

        Args:
            value: N-D `Tensor` or sequence to unstack.
            name: Optional operation name.

        Returns:
            TensorArray: `self` populated with unstacked slices.
        """
        del name
        slices = _k_ops.unstack(_to_tensor(value, dtype=self.dtype), axis=0)
        slice_seq = slices if isinstance(slices, Sequence) else [slices]
        self._buffer = [_wrap_tensor(s) for s in slice_seq]
        self._size = len(self._buffer)
        return self

    def concat(self, name: str | None = None) -> Tensor:
        """Concatenate all elements in the `TensorArray` along dimension 0.

        Args:
            name: Optional operation name.

        Returns:
            Tensor: Concatenated tensor.
        """
        del name
        valid = [_to_tensor(item) for item in self._buffer if item is not None]
        if not valid:
            return Tensor([], dtype=self.dtype)
        return _wrap_tensor(_k_ops.concatenate(valid, axis=0))

    def gather(
        self,
        indices: Sequence[int] | Tensor,
        name: str | None = None,
    ) -> Tensor:
        """Return selected elements from the `TensorArray` stacked into a `Tensor`.

        Args:
            indices: 1-D sequence or `Tensor` of slot indices.
            name: Optional operation name.

        Returns:
            Tensor: Gathered and stacked `Tensor`.
        """
        del name
        raw_idx = indices.numpy() if isinstance(indices, Tensor) else indices
        unwrapped_idx = raw_idx.tolist() if isinstance(raw_idx, ArrayLikeProtocol) else raw_idx
        idx_list = (
            [int(i) for i in unwrapped_idx if isinstance(i, (int, float))]
            if isinstance(unwrapped_idx, Sequence) and not isinstance(unwrapped_idx, (str, bytes))
            else []
        )
        picked = [
            _to_tensor(
                self._buffer[i]
                if 0 <= i < len(self._buffer) and self._buffer[i] is not None
                else Tensor(0, dtype=self.dtype)
            )
            for i in idx_list
        ]
        if not picked:
            return Tensor([], dtype=self.dtype)
        return _wrap_tensor(_k_ops.stack(picked, axis=0))

    def scatter(
        self,
        indices: Sequence[int] | Tensor,
        value: Tensor | Sequence[TensorOperand],
        name: str | None = None,
    ) -> TensorArray:
        """Scatter slices of `value` at `indices` into the `TensorArray`.

        Args:
            indices: 1-D sequence or `Tensor` of target slot indices.
            value: Tensor or sequence whose leading dimension matches `len(indices)`.
            name: Optional operation name.

        Returns:
            TensorArray: `self` after scattering values.
        """
        del name
        raw_idx = indices.numpy() if isinstance(indices, Tensor) else indices
        unwrapped_idx = raw_idx.tolist() if isinstance(raw_idx, ArrayLikeProtocol) else raw_idx
        idx_list = (
            [int(i) for i in unwrapped_idx if isinstance(i, (int, float))]
            if isinstance(unwrapped_idx, Sequence) and not isinstance(unwrapped_idx, (str, bytes))
            else []
        )
        slices = _k_ops.unstack(_to_tensor(value, dtype=self.dtype), axis=0)
        slice_seq = slices if isinstance(slices, Sequence) else [slices]
        for idx, sl in zip(idx_list, slice_seq, strict=False):
            self.write(idx, _wrap_tensor(sl))
        return self

    def close(self, name: str | None = None) -> None:
        """Close the `TensorArray` and release buffered tensors.

        Args:
            name: Optional operation name.
        """
        del name
        self._closed = True
        self._buffer.clear()

    def identity(self) -> TensorArray:
        """Return a shallow reference to `self`.

        Returns:
            TensorArray: `self`.
        """
        return self


class TensorArraySpec(TypeSpec):
    """Type specification for a `tf.TensorArray`."""

    def __init__(
        self,
        element_shape: TensorShape | Sequence[int | None] | TensorOperand = None,
        dtype: DType | str | TensorOperand = DType.Float32,
        dynamic_size: bool = False,
        infer_shape: bool = True,
        *args: TensorOperand,
        **kwargs: TensorOperand,
    ) -> None:
        """Initialize `TensorArraySpec`.

        Args:
            element_shape: Shape of each element in the `TensorArray`.
            dtype: Data type of the elements.
            dynamic_size: Whether the `TensorArray` can dynamically grow.
            infer_shape: Whether element shapes are inferred.
            *args: Additional positional arguments.
            **kwargs: Additional keyword arguments.
        """
        del args, kwargs
        self.element_shape = (
            element_shape if isinstance(element_shape, TensorShape) else TensorShape(element_shape)
        )
        self.dtype = to_dtype(dtype) or DType.Float32
        self.dynamic_size = dynamic_size
        self.infer_shape = infer_shape

    @property
    def value_type(self) -> type[TensorArray]:
        """Return `TensorArray` as the value type.

        Returns:
            type[TensorArray]: `TensorArray` class.
        """
        return TensorArray


def type_spec_from_value(
    value: Tensor
    | Variable
    | RaggedTensor
    | SparseTensor
    | IndexedSlices
    | TensorArray
    | TensorOperand = None,
) -> TypeSpec:
    """Return a `TypeSpec` that represents the given `value`.

    Args:
        value: A value that can be accepted or returned by TensorFlow APIs.

    Returns:
        TypeSpec: Concrete `TypeSpec` subclass describing `value`.
    """
    if isinstance(value, RaggedTensor):
        return RaggedTensorSpec.from_value(value)
    if isinstance(value, SparseTensor):
        return SparseTensorSpec.from_value(value)
    if isinstance(value, IndexedSlices):
        return IndexedSlicesSpec(shape=value.shape, dtype=value.dtype or DType.Float32)
    if isinstance(value, TensorArray):
        return TensorArraySpec(
            element_shape=value.element_shape,
            dtype=value.dtype,
            dynamic_size=value.dynamic_size,
            infer_shape=value.infer_shape,
        )
    return TensorSpec.from_tensor(value if value is not None else 0.0)


class Operation:
    """Represents a graph node that performs computation on tensors."""

    def __init__(
        self,
        node_def: LogicalNode | str | TensorOperand = None,
        op_type: str = "NoOp",
        inputs: Sequence[Tensor] | None = None,
        outputs: Sequence[Tensor] | None = None,
        device: str = "/device:CPU:0",
        name: str | None = None,
        *args: TensorOperand,
        **kwargs: TensorOperand,
    ) -> None:
        """Initialize `Operation`.

        Args:
            node_def: `LogicalNode` or operation name string.
            op_type: Operation type name (e.g., `'MatMul'`, `'Add'`, `'NoOp'`).
            inputs: Sequence of input `Tensor` objects.
            outputs: Sequence of output `Tensor` objects.
            device: Device specification string.
            name: Optional operation name.
            *args: Additional positional arguments.
            **kwargs: Additional keyword arguments.
        """
        del args, kwargs
        if isinstance(node_def, LogicalNode):
            self._node = node_def
        else:
            node_id = (
                node_def if isinstance(node_def, str) and node_def else (name if name else op_type)
            )
            self._node = LogicalNode(id=node_id, op_type=op_type)
        self._inputs: list[Tensor] = list(inputs) if inputs is not None else []
        self._outputs: list[Tensor] = list(outputs) if outputs is not None else []
        self._device = device

    @property
    def name(self) -> str:
        """Return the full name of this operation.

        Returns:
            str: Operation name.
        """
        return self._node.id

    @property
    def type(self) -> str:
        """Return the operation type string (e.g. `'MatMul'`).

        Returns:
            str: Operation type.
        """
        return self._node.op_type

    @property
    def inputs(self) -> list[Tensor]:
        """Return the list of `Tensor` objects representing the inputs of this op.

        Returns:
            list[Tensor]: Input tensors.
        """
        return list(self._inputs)

    @property
    def outputs(self) -> list[Tensor]:
        """Return the list of `Tensor` objects representing the outputs of this op.

        Returns:
            list[Tensor]: Output tensors.
        """
        return list(self._outputs)

    @property
    def device(self) -> str:
        """Return the device string of this operation.

        Returns:
            str: Device string.
        """
        return self._device

    @property
    def node_def(self) -> LogicalNode:
        """Return the underlying `LogicalNode` IR representation.

        Returns:
            LogicalNode: IR node definition.
        """
        return self._node


class _GraphDefaultContext:
    """Context manager installing a `Graph` as the active tracing graph."""

    def __init__(self, graph: Graph) -> None:
        """Initialize `_GraphDefaultContext`.

        Args:
            graph: Target `Graph` instance.
        """
        self._graph = graph
        self._prev_graph: LogicalGraph | None = None

    def __enter__(self) -> Graph:
        """Activate `self._graph` on the global tracing state.

        Returns:
            Graph: Activated `Graph`.
        """
        self._prev_graph = _tracer.active_graph
        _tracer.active_graph = self._graph._logical_graph
        return self._graph

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        """Restore the previous active graph.

        Args:
            exc_type: Exception type if raised.
            exc_val: Exception instance if raised.
            exc_tb: Traceback if raised.
        """
        del exc_type, exc_val, exc_tb
        _tracer.active_graph = self._prev_graph


class Graph:
    """A TensorFlow computation, represented as a dataflow `LogicalGraph`."""

    def __init__(self, name: str = "Graph", *args: TensorOperand, **kwargs: TensorOperand) -> None:
        """Initialize `Graph`.

        Args:
            name: Optional graph identifier.
            *args: Additional positional arguments.
            **kwargs: Additional keyword arguments.
        """
        del args, kwargs
        self._logical_graph = LogicalGraph(name=name)

    def as_default(self) -> _GraphDefaultContext:
        """Return a context manager that makes this `Graph` the default graph.

        Returns:
            _GraphDefaultContext: Graph activation context manager.
        """
        return _GraphDefaultContext(self)

    def as_graph_def(self) -> LogicalGraph:
        """Return the underlying `LogicalGraph` representation of this graph.

        Returns:
            LogicalGraph: IR graph container.
        """
        return self._logical_graph

    def get_operations(self) -> list[Operation]:
        """Return the list of operations in the graph.

        Returns:
            list[Operation]: Operations corresponding to nodes in the graph.
        """
        return [
            Operation(node, op_type=node.op_type) for node in self._logical_graph.nodes.values()
        ]

    def get_operation_by_name(self, name: str) -> Operation:
        """Return the `Operation` with the given `name`.

        Args:
            name: Operation name to look up.

        Returns:
            Operation: Matching `Operation`.

        Raises:
            KeyError: If `name` is not in the graph.
        """
        if name not in self._logical_graph.nodes:
            raise KeyError(f"The name '{name}' refers to an Operation not in the graph.")
        node = self._logical_graph.nodes[name]
        return Operation(node, op_type=node.op_type)

    def get_tensor_by_name(self, name: str) -> Tensor:
        """Return the `Tensor` with the given `name` (e.g. `'op_name:0'`).

        Args:
            name: Tensor name to look up.

        Returns:
            Tensor: Symbolic `Tensor` backed by the named graph node.

        Raises:
            KeyError: If the node is not found in the graph.
        """
        node_name = name.split(":")[0]
        if node_name not in self._logical_graph.nodes:
            raise KeyError(f"The name '{name}' refers to a Tensor which does not exist.")
        return Tensor(_traced_node=self._logical_graph.nodes[node_name])

    @contextlib.contextmanager
    def name_scope(self, name: str | None) -> Iterator[str]:
        """Return a context manager that creates hierarchical names for operations.

        Args:
            name: Scope prefix string.

        Yields:
            str: Active hierarchical scope path.
        """
        clean = name.strip("/") if isinstance(name, str) else ""
        if clean:
            _NAME_SCOPE_STACK.append(clean)
        try:
            yield "/".join(_NAME_SCOPE_STACK) + ("/" if _NAME_SCOPE_STACK else "")
        finally:
            if clean:
                _NAME_SCOPE_STACK.pop()

    @contextlib.contextmanager
    def control_dependencies(
        self,
        control_inputs: Sequence[Operation | Tensor] | None,
    ) -> Iterator[None]:
        """Return a context manager that specifies control dependencies.

        Args:
            control_inputs: List of `Operation` or `Tensor` objects.

        Yields:
            None: Control dependency scope.
        """
        del control_inputs
        yield

    @contextlib.contextmanager
    def device(self, device_name_or_function: str | None) -> Iterator[None]:
        """Return a context manager that specifies the default device.

        Args:
            device_name_or_function: Device specification string.

        Yields:
            None: Device scope.
        """
        del device_name_or_function
        yield


class DeviceSpec:
    """Represents a (possibly partial) specification for a TensorFlow device."""

    def __init__(
        self,
        job: str | None = None,
        replica: int | None = None,
        task: int | None = None,
        device_type: str | None = None,
        device_index: int | None = None,
    ) -> None:
        """Initialize `DeviceSpec`.

        Args:
            job: Optional job name string.
            replica: Optional replica index integer.
            task: Optional task index integer.
            device_type: Optional device type string (e.g., `'CPU'`, `'GPU'`).
            device_index: Optional device index integer.
        """
        self.job = job
        self.replica = replica
        self.task = task
        self.device_type = device_type.upper() if isinstance(device_type, str) else None
        self.device_index = device_index

    @classmethod
    def from_string(cls, spec: str) -> DeviceSpec:
        """Construct a `DeviceSpec` from a string representation.

        Args:
            spec: Device string of the form `'/job:.../replica:.../task:.../device:CPU:0'`.

        Returns:
            DeviceSpec: Parsed `DeviceSpec`.
        """
        return cls().parse_from_string(spec)

    def parse_from_string(self, spec: str) -> DeviceSpec:
        """Parse a `DeviceSpec` name into its components, delegating device tokens to Tier-0 `parse_device_spec`.

        Supports TensorFlow multi-segment device paths (`'/job:worker/task:0/device:GPU:1'`),
        wildcard device ordinals (`'/device:TPU'`), and Tier-0 specs (`'/CPU:0'`, `'/GPU:0'`,
        `'cpu:0'`, `'cuda:0'`).

        Args:
            spec: Device specification string.

        Returns:
            DeviceSpec: Updated `DeviceSpec` instance (`self`).
        """
        self.job = None
        self.replica = None
        self.task = None
        self.device_type = None
        self.device_index = None
        parts = [p for p in spec.split("/") if p]
        for part in parts:
            tokens = part.split(":")
            key = tokens[0].lower()
            if key == "job" and len(tokens) >= 2:
                self.job = tokens[1]
            elif key == "replica" and len(tokens) >= 2 and tokens[1].isdigit():
                self.replica = int(tokens[1])
            elif key == "task" and len(tokens) >= 2 and tokens[1].isdigit():
                self.task = int(tokens[1])
            elif key == "device" and len(tokens) >= 2:
                has_explicit_idx = len(tokens) >= 3 and tokens[2].isdigit()
                parsed_dev = parse_device_spec(":".join(tokens[1:]))
                if isinstance(parsed_dev, Ok):
                    dt_val = parsed_dev.value.device_type
                    self.device_type = (
                        "GPU"
                        if dt_val in (Tier0DeviceType.CUDA, Tier0DeviceType.ROCM)
                        else dt_val.value.upper()
                    )
                    self.device_index = parsed_dev.value.index if has_explicit_idx else None
                else:
                    self.device_type = tokens[1].upper()
                    if has_explicit_idx:
                        self.device_index = int(tokens[2])
            else:
                has_short_idx = len(tokens) >= 2 and tokens[1].isdigit()
                parsed_short = parse_device_spec(part)
                if isinstance(parsed_short, Ok):
                    dt_short = parsed_short.value.device_type
                    self.device_type = (
                        "GPU"
                        if dt_short in (Tier0DeviceType.CUDA, Tier0DeviceType.ROCM)
                        else dt_short.value.upper()
                    )
                    self.device_index = parsed_short.value.index if has_short_idx else None
        return self

    def to_tier0_device(self) -> Tier0Device:
        """Convert this `DeviceSpec` into a canonical Tier-0 `ml_switcheroo_types.Device`.

        Returns:
            Tier0Device: Validated Tier-0 `Device` descriptor.
        """
        dev_str = f"{self.device_type or 'CPU'}:{self.device_index if self.device_index is not None else 0}"
        parsed = parse_device_spec(dev_str)
        if isinstance(parsed, Ok):
            return parsed.value
        return Tier0Device(device_type=Tier0DeviceType.CPU, index=0)

    def to_string(self) -> str:
        """Return the canonical string representation of this `DeviceSpec`.

        Returns:
            str: Canonical device string.
        """
        segments: list[str] = []
        if self.job is not None:
            segments.append(f"/job:{self.job}")
        if self.replica is not None:
            segments.append(f"/replica:{self.replica}")
        if self.task is not None:
            segments.append(f"/task:{self.task}")
        if self.device_type is not None:
            idx_suffix = f":{self.device_index}" if self.device_index is not None else ":*"
            segments.append(f"/device:{self.device_type}{idx_suffix}")
        return "".join(segments)

    def make_merged_spec(self, dev: DeviceSpec) -> DeviceSpec:
        """Return a new `DeviceSpec` combining `self` with overrides from `dev`.

        Args:
            dev: Overriding `DeviceSpec`.

        Returns:
            DeviceSpec: Merged `DeviceSpec`.
        """
        return DeviceSpec(
            job=dev.job if dev.job is not None else self.job,
            replica=dev.replica if dev.replica is not None else self.replica,
            task=dev.task if dev.task is not None else self.task,
            device_type=dev.device_type if dev.device_type is not None else self.device_type,
            device_index=dev.device_index if dev.device_index is not None else self.device_index,
        )


class CriticalSection:
    """Execute a function mutually exclusively across threads."""

    def __init__(
        self,
        name: str | None = None,
        shared_name: str | None = None,
        *args: TensorOperand,
        **kwargs: TensorOperand,
    ) -> None:
        """Initialize `CriticalSection`.

        Args:
            name: Optional critical section name.
            shared_name: Optional shared resource name.
            *args: Additional positional arguments.
            **kwargs: Additional keyword arguments.
        """
        del args, kwargs
        self.name = name or shared_name or "critical_section"
        self._lock = threading.Lock()

    def execute(
        self,
        fn: Callable[[], _R],
        exclusive_resource_access: bool = True,
        name: str | None = None,
    ) -> _R:
        """Execute `fn()` while holding the critical section mutex.

        Args:
            fn: Zero-argument callable to execute under mutual exclusion.
            exclusive_resource_access: Whether resource access is exclusive.
            name: Optional operation name.

        Returns:
            _R: Return value of `fn()`.
        """
        del exclusive_resource_access, name
        with self._lock:
            return fn()


class VariableAggregation(str, enum.Enum):
    """Indicates how a distributed variable will be aggregated."""

    NONE = "none"
    SUM = "sum"
    MEAN = "mean"
    ONLY_FIRST_REPLICA = "only_first_replica"


class VariableSynchronization(str, enum.Enum):
    """Indicates when a distributed variable will be synced."""

    AUTO = "auto"
    NONE = "none"
    ON_WRITE = "on_write"
    ON_READ = "on_read"


class UnconnectedGradients(str, enum.Enum):
    """Controls how `GradientTape.gradient` handles unconnected target/source pairs."""

    NONE = "none"
    ZERO = "zero"


class AggregationMethod:
    """A class listing aggregation methods used to combine gradients."""

    ADD_N: int = 0
    DEFAULT: int = 0
    EXPERIMENTAL_TREE: int = 1
    EXPERIMENTAL_ACCUMULATE_N: int = 2


class RegisterGradient:
    """Decorator for registering the gradient function for an op type."""

    def __init__(self, op_type: str = "") -> None:
        """Initialize `RegisterGradient`.

        Args:
            op_type: String operation type for which to register a gradient.
        """
        self.op_type = op_type

    def __call__(self, f: GradFnProtocol) -> GradFnProtocol:
        """Register `f` as the gradient function for `self.op_type`.

        Args:
            f: Gradient callback function `(op, *grads) -> input_grads`.

        Returns:
            GradFnProtocol: Unmodified `f`.
        """
        _GRADIENT_REGISTRY[self.op_type] = f

        def _vjp_rule(
            graph: LogicalGraph,
            node: LogicalNode,
            cotangent: str,
            /,
        ) -> Sequence[str | _MscUnconnectedGradients | None] | str:
            """Evaluate registered TF gradient callback on IR `node`.

            Args:
                graph: Target IR graph.
                node: Target IR node.
                cotangent: Incoming cotangent node ID.

            Returns:
                Sequence[str | _MscUnconnectedGradients | None] | str: Cotangent IDs for inputs.
            """
            del graph
            f(node.op_type, cotangent)
            return [cotangent for _ in node.inputs]

        if self.op_type:
            _VJP_REGISTRY[self.op_type] = _vjp_rule
        return f


_MODULE_CALL_DEPTH: int = 0


def _module_default_name(obj: Module) -> str:
    """Derive the lowercase class name of `obj` without accessing `.__name__`.

    Args:
        obj: `Module` instance to inspect.

    Returns:
        str: Lowercase unqualified class name.
    """
    raw = str(type(obj))
    return raw.rsplit("'", 2)[-2].rsplit(".", 1)[-1].lower()


class _ModuleMeta(type):
    """Metaclass wrapping ``Module`` subclass instantiation within ``_ACTIVE_MODULE_STACK``."""

    def __call__(
        cls,
        *args: TensorOperand,
        **kwargs: TensorOperand,
    ) -> Module:
        """Instantiate a ``Module`` subclass and track parent/child and container arguments.

        Args:
            *args: Positional arguments forwarded to ``__new__`` and ``__init__``.
            **kwargs: Keyword arguments forwarded to ``__new__`` and ``__init__``.

        Returns:
            Module: Instantiated ``Module`` object.
        """
        global _MODULE_CALL_DEPTH
        prev_len = len(_ACTIVE_MODULE_STACK)
        _MODULE_CALL_DEPTH += 1
        try:
            res = super().__call__(*args, **kwargs)
            if isinstance(res, Module):
                res._sync_state()
                visited: set[int] = set()
                for arg_item in args:
                    res._scan_tracked_entry(arg_item, visited)
                for kw_item in kwargs.values():
                    res._scan_tracked_entry(kw_item, visited)
        finally:
            _MODULE_CALL_DEPTH -= 1
            while len(_ACTIVE_MODULE_STACK) > prev_len:
                _ACTIVE_MODULE_STACK.pop()
        return res if isinstance(res, Module) else Module()


_KerasWeightRef: TypeAlias = "weakref.ReferenceType[_CompilerTensor | KerasTensor | _KerasVariable]"
_KERAS_WEIGHT_VAR_CACHE: dict[int, builtins.tuple[_KerasWeightRef, Variable]] = {}


def _ensure_keras_weight_tensor(
    weight_obj: _CompilerTensor | KerasTensor | _KerasVariable,
) -> _CompilerTensor:
    """Materialize and cache the backing `_CompilerTensor` on a `zero_keras` weight object.

    Args:
        weight_obj: `_CompilerTensor`, `KerasTensor`, or `_KerasVariable` weight entry.

    Returns:
        _CompilerTensor: Backing compiler `Tensor` stored in-place on `weight_obj`.
    """
    if isinstance(weight_obj, _CompilerTensor):
        return weight_obj
    if isinstance(weight_obj, _KerasVariable):
        if isinstance(weight_obj._value, _CompilerTensor):
            return weight_obj._value
        prev_tr = _tracer.is_tracing
        _tracer.is_tracing = False
        try:
            with EagerMode():
                ct = _extract_var_tensor(weight_obj)
        finally:
            _tracer.is_tracing = prev_tr
        weight_obj._value = ct
        return ct
    if isinstance(weight_obj.data, _CompilerTensor):
        return weight_obj.data
    prev_tr_kt = _tracer.is_tracing
    _tracer.is_tracing = False
    try:
        with EagerMode():
            ct_kt = _extract_var_tensor(weight_obj)
    finally:
        _tracer.is_tracing = prev_tr_kt
    weight_obj.data = ct_kt
    return ct_kt


class _KerasWeightSyncHook:
    """Eager weight-rebind callback keeping a hybrid `KerasLayer` synchronized with its `Variable` wrapper."""

    def __init__(self, owner: Module, layer: _KerasLayer, wrapper: Variable) -> None:
        """Initialize `_KerasWeightSyncHook`.

        Args:
            owner: Owning `Module` caching `wrapper`.
            layer: Hybrid `zero_keras.layers.Layer` owning the underlying weight slot.
            wrapper: Zero-copy `Variable` wrapper around the weight tensor.
        """
        self._owner = owner
        self._layer = layer
        self._wrapper = wrapper

    def __call__(self, old_ct: _CompilerTensor, new_ct: _CompilerTensor) -> None:
        """Replace `old_ct` with `new_ct` across `self._layer` and its sublayer hierarchy.

        Args:
            old_ct: Previous compiler `Tensor` backing the weight slot.
            new_ct: Updated compiler `Tensor` assigned to `self._wrapper`.
        """
        old_id = id(old_ct)
        for sub in _collect_layer_hierarchy(self._layer):
            for w_entry in builtins.list(sub._weights):
                if isinstance(w_entry, _KerasVariable) and id(w_entry._value) == old_id:
                    w_entry._value = new_ct
                elif isinstance(w_entry, KerasTensor) and id(w_entry.data) == old_id:
                    w_entry.data = new_ct
                elif id(w_entry) == old_id:
                    sub._replace_own_weight(w_entry, new_ct)
                    new_id = id(new_ct)
                    new_ref: _KerasWeightRef = weakref.ref(new_ct)
                    self._owner._keras_var_cache[new_id] = (new_ref, self._wrapper)
                    _KERAS_WEIGHT_VAR_CACHE[new_id] = (new_ref, self._wrapper)


class Module(_ModuleTrackerProtocol, metaclass=_ModuleMeta):
    """Base neural network module class for tracking variables, buffers, submodules, and hybrid Keras layers."""

    _direct_variables: list[Variable]
    _direct_tensor_buffers: list[Tensor]
    _direct_submodules: list[Module]
    _direct_keras_layers: list[_KerasLayer]
    _keras_var_cache: dict[int, builtins.tuple[_KerasWeightRef, Variable]]
    _tracked_attrs: dict[str, TensorOperand | Module | _KerasLayer]

    def __new__(
        cls,
        *args: TensorOperand,
        **kwargs: TensorOperand,
    ) -> Module:
        """Allocate a `Module` instance with initialized tracking lists.

        Args:
            *args: Positional arguments forwarded to `__init__`.
            **kwargs: Keyword arguments forwarded to `__init__`.

        Returns:
            Module: Allocated `Module` instance.
        """
        del args, kwargs
        instance = super().__new__(cls)
        instance._direct_variables = []
        instance._direct_tensor_buffers = []
        instance._direct_submodules = []
        instance._direct_keras_layers = []
        instance._keras_var_cache = {}
        instance._tracked_attrs = {}
        if len(_ACTIVE_MODULE_STACK) < _MODULE_CALL_DEPTH:
            if _ACTIVE_MODULE_STACK and isinstance(_ACTIVE_MODULE_STACK[-1], Module):
                _ACTIVE_MODULE_STACK[-1]._direct_submodules.append(instance)
            _ACTIVE_MODULE_STACK.append(instance)
        return instance

    def __init__(
        self,
        name: str | TensorOperand = None,
        *args: TensorOperand,
        **kwargs: TensorOperand,
    ) -> None:
        """Initialize `Module`.

        Args:
            name: Optional module name string.
            *args: Optional subclass positional arguments.
            **kwargs: Optional subclass keyword arguments.
        """
        del args, kwargs
        self.name = name if isinstance(name, str) and name else _module_default_name(self)

    def _register_variable(self, var: Variable) -> None:
        """Register a newly created `Variable` on this `Module`.

        Args:
            var: Newly created `Variable` instance.
        """
        self._direct_variables.append(var)

    def _scan_tracked_entry(
        self,
        entry: TensorOperand | Module | _KerasLayer,
        visited_containers: set[int],
        *,
        record_tensors: builtins.bool = False,
    ) -> None:
        """Recursively register `Module`, `Variable`, `Tensor` buffer, and hybrid `KerasLayer` objects.

        Args:
            entry: Candidate attribute or constructor argument value.
            visited_containers: Set of container object IDs already traversed.
            record_tensors: Whether non-`Variable` `Tensor` leaves should be recorded in `_direct_tensor_buffers`.
        """
        if entry is self:
            return
        if isinstance(entry, Module):
            if all(existing is not entry for existing in self._direct_submodules):
                self._direct_submodules.append(entry)
            return
        if isinstance(entry, Variable):
            if all(existing is not entry for existing in self._direct_variables):
                self._direct_variables.append(entry)
            return
        if isinstance(entry, Tensor):
            if (
                record_tensors
                and entry._tensor is not None
                and all(existing is not entry for existing in self._direct_tensor_buffers)
            ):
                self._direct_tensor_buffers.append(entry)
            return
        if isinstance(entry, _KerasLayer):
            for sub_kl in _collect_layer_hierarchy(entry):
                for w_item in sub_kl._weights:
                    _ensure_keras_weight_tensor(w_item)
            if all(existing is not entry for existing in self._direct_keras_layers):
                self._direct_keras_layers.append(entry)
            return
        if isinstance(entry, (builtins.list, builtins.tuple)):
            cid = id(entry)
            if cid in visited_containers:
                return
            visited_containers.add(cid)
            for item in entry:
                self._scan_tracked_entry(item, visited_containers, record_tensors=record_tensors)
            return
        if isinstance(entry, Mapping):
            cid_m = id(entry)
            if cid_m in visited_containers:
                return
            visited_containers.add(cid_m)
            for val in entry.values():
                self._scan_tracked_entry(val, visited_containers, record_tensors=record_tensors)

    def _sync_state(self) -> None:
        """Synchronize tracked submodules, variables, non-`Variable` `Tensor` buffers, and Keras layers."""
        red = super().__reduce_ex__(4)
        raw_state = red[2] if isinstance(red, builtins.tuple) and len(red) > 2 else None
        state_map: Mapping[str, TensorOperand | Module | _KerasLayer] = (
            raw_state if isinstance(raw_state, Mapping) else {}
        )
        self._direct_tensor_buffers = []
        self._tracked_attrs = {}
        visited: set[int] = set()
        for key, val in state_map.items():
            if not key.startswith("_") and key != "name":
                self._tracked_attrs[key] = val
                self._scan_tracked_entry(val, visited, record_tensors=True)

    def _collect_keras_layer_variables(self, layer: _KerasLayer) -> list[Variable]:
        """Wrap and cache weights of a hybrid `zero_keras.layers.Layer` as `Variable`s.

        Args:
            layer: Hybrid `zero_keras.layers.Layer` owned by this `Module`.

        Returns:
            list[Variable]: Zero-copy `Variable` wrappers sharing the layer's backing tensors.
        """
        out: list[Variable] = []
        pairs: list[
            builtins.tuple[_CompilerTensor | KerasTensor | _KerasVariable, builtins.bool]
        ] = [(w, True) for w in layer.trainable_variables] + [
            (b, False) for b in layer.non_trainable_weights
        ]
        for weight_obj, is_train in pairs:
            ct = _ensure_keras_weight_tensor(weight_obj)
            wid = id(weight_obj)
            local_hit = self._keras_var_cache.get(wid)
            global_hit = _KERAS_WEIGHT_VAR_CACHE.get(wid)
            cached: Variable | None = (
                local_hit[1]
                if local_hit is not None and local_hit[0]() is weight_obj
                else (
                    global_hit[1]
                    if global_hit is not None and global_hit[0]() is weight_obj
                    else None
                )
            )
            w_ref: _KerasWeightRef = weakref.ref(weight_obj)
            if cached is None:
                saved_stack = builtins.list(_ACTIVE_MODULE_STACK)
                _ACTIVE_MODULE_STACK.clear()
                prev_tr = _tracer.is_tracing
                _tracer.is_tracing = False
                try:
                    with EagerMode():
                        wrapper = Variable(
                            0.0,
                            trainable=is_train,
                            name=f"{layer.name}/weight_{len(self._keras_var_cache)}",
                        )
                finally:
                    _tracer.is_tracing = prev_tr
                    _ACTIVE_MODULE_STACK.extend(saved_stack)
                wrapper._rebind_tensor(ct)
                wrapper._on_eager_rebind = _KerasWeightSyncHook(self, layer, wrapper)
                self._keras_var_cache[wid] = (w_ref, wrapper)
                _KERAS_WEIGHT_VAR_CACHE[wid] = (w_ref, wrapper)
            else:
                wrapper = cached
                wrapper._rebind_tensor(ct)
                wrapper._on_eager_rebind = _KerasWeightSyncHook(self, layer, wrapper)
                self._keras_var_cache[wid] = (w_ref, wrapper)
            out.append(wrapper)
        return out

    def _collect_variables_dedup(
        self,
        visited_mods: set[int],
        seen_vars: set[int],
        acc: list[Variable],
    ) -> None:
        """Collect all owned and descendant `Variable`s in pre-order deduplicated by `id(var)`.

        Args:
            visited_mods: Set of visited `Module` object IDs.
            seen_vars: Set of collected `Variable` object IDs.
            acc: Output accumulator of unique `Variable`s.
        """
        mid = id(self)
        if mid in visited_mods:
            return
        visited_mods.add(mid)
        self._sync_state()
        for v in self._direct_variables:
            vid = id(v)
            if vid not in seen_vars:
                seen_vars.add(vid)
                acc.append(v)
        for kl in self._direct_keras_layers:
            for kv in self._collect_keras_layer_variables(kl):
                kvid = id(kv)
                if kvid not in seen_vars:
                    seen_vars.add(kvid)
                    acc.append(kv)
        for sub in self._direct_submodules:
            sub._collect_variables_dedup(visited_mods, seen_vars, acc)

    def _collect_submodules_dedup(
        self,
        visited_mods: set[int],
        acc: list[Module],
    ) -> None:
        """Collect all child and descendant `Module`s in pre-order deduplicated by `id(sub)`.

        Args:
            visited_mods: Set of visited `Module` object IDs.
            acc: Output accumulator of unique child `Module`s.
        """
        self._sync_state()
        for sub in self._direct_submodules:
            sid = id(sub)
            if sid not in visited_mods:
                visited_mods.add(sid)
                acc.append(sub)
                sub._collect_submodules_dedup(visited_mods, acc)

    def _iter_all_keras_layers(self) -> list[_KerasLayer]:
        """Return all hybrid `zero_keras.layers.Layer` children across this `Module` hierarchy.

        Returns:
            list[_KerasLayer]: Deduplicated hybrid Keras layers in pre-order.
        """
        self._sync_state()
        seen_kl: set[int] = set()
        layers: list[_KerasLayer] = []
        all_mods: list[Module] = [self, *self.submodules]
        for mod in all_mods:
            for kl in mod._direct_keras_layers:
                kl_id = id(kl)
                if kl_id not in seen_kl:
                    seen_kl.add(kl_id)
                    layers.append(kl)
        return layers

    @property
    def variables(self) -> builtins.tuple[Variable, ...]:
        """Return sequence of all unique `Variable` attributes owned by this module hierarchy.

        Returns:
            tuple[Variable, ...]: Owned variables deduplicated by object identity.
        """
        found: list[Variable] = []
        self._collect_variables_dedup(set(), set(), found)
        return builtins.tuple(found)

    @property
    def trainable_variables(self) -> builtins.tuple[Variable, ...]:
        """Return sequence of trainable `Variable` attributes owned by this module.

        Returns:
            tuple[Variable, ...]: Trainable variables.
        """
        return builtins.tuple(v for v in self.variables if v.trainable)

    @property
    def non_trainable_variables(self) -> builtins.tuple[Variable, ...]:
        """Return sequence of non-trainable `Variable` attributes owned by this module.

        Returns:
            tuple[Variable, ...]: Non-trainable variables.
        """
        return builtins.tuple(v for v in self.variables if not v.trainable)

    def _collect_tensor_buffers_dedup(
        self,
        visited_mods: set[int],
        seen_bufs: set[int],
        excluded_ct_ids: set[int],
        acc: list[Tensor],
    ) -> None:
        """Collect all owned and descendant non-`Variable` `Tensor` buffers in pre-order.

        Args:
            visited_mods: Set of visited `Module` object IDs.
            seen_bufs: Set of collected `Tensor` object IDs.
            excluded_ct_ids: Set of backing `_CompilerTensor` IDs already owned by `Variable`s.
            acc: Output accumulator of unique non-`Variable` `Tensor` buffers.
        """
        mid = id(self)
        if mid in visited_mods:
            return
        visited_mods.add(mid)
        self._sync_state()
        for tb in self._direct_tensor_buffers:
            tbid = id(tb)
            if (
                tbid not in seen_bufs
                and tb._tensor is not None
                and id(tb._tensor) not in excluded_ct_ids
            ):
                seen_bufs.add(tbid)
                acc.append(tb)
        for sub in self._direct_submodules:
            sub._collect_tensor_buffers_dedup(visited_mods, seen_bufs, excluded_ct_ids, acc)

    @property
    def _tensor_buffers(self) -> builtins.tuple[Tensor, ...]:
        """Return deduplicated non-`Variable` `Tensor` buffer attributes across this module hierarchy.

        Returns:
            tuple[Tensor, ...]: Owned non-`Variable` `Tensor` buffers in pre-order.
        """
        var_ct_ids: set[int] = {id(v._tensor) for v in self.variables if v._tensor is not None}
        found: list[Tensor] = []
        self._collect_tensor_buffers_dedup(set(), set(), var_ct_ids, found)
        return builtins.tuple(found)

    @property
    def submodules(self) -> builtins.tuple[Module, ...]:
        """Return sequence of child and descendant `Module` instances owned by this module.

        Returns:
            tuple[Module, ...]: Child modules deduplicated by object identity.
        """
        found: list[Module] = []
        self._collect_submodules_dedup({id(self)}, found)
        return builtins.tuple(found)
