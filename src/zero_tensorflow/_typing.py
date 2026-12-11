"""Centralized domain type aliases and structural protocols."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import Literal, Protocol, TypeAlias, TypeVar, runtime_checkable

import ml_switcheroo_compiler.core as msc_core
import ml_switcheroo_compiler.core.dtype as msc_dtype
from ml_switcheroo_compiler.core.shape import OpValue
from ml_switcheroo_compiler.interpreter.evaluator import InterpreterValue
from ml_switcheroo_compiler.tracing.tracer import ProxyTensor
from ml_switcheroo_ir import LogicalNode
from ml_switcheroo_ir.typeclasses import CodecError, Err, Ok, Result
from zero_keras.tensors import KerasTensor
from zero_keras.tensors import Variable as KerasVariable
from zero_keras.types import SupportsShapeAndDType as KerasShapeAndDTypeProtocol

_SeqItemT = TypeVar("_SeqItemT")
NestedSequence: TypeAlias = "_SeqItemT | Sequence[NestedSequence[_SeqItemT]]"
ScalarNumeric: TypeAlias = "int | float | bool | complex"
NumericScalar: TypeAlias = "int | float | bool | complex"
ScalarTensorValue: TypeAlias = "int | float | bool | complex | str | bytes"
ScalarValue: TypeAlias = "int | float | bool | complex | str | bytes | None"
NestedTensorData: TypeAlias = "ScalarValue | Sequence[NestedTensorData]"
ShapeTuple: TypeAlias = "tuple[int | None, ...]"
IntTuple: TypeAlias = "tuple[int, ...]"
ShapeLike: TypeAlias = "Sequence[int | None] | int | None"
DTypeLike: TypeAlias = (
    "msc_dtype.DType | str | type[int] | type[float] | type[bool] | type[complex] "
    "| type[str] | type[bytes] | None"
)
AxisLike: TypeAlias = "int | Sequence[int] | None"
PaddingSpec: TypeAlias = "Literal['VALID', 'SAME', 'EXPLICIT'] | Sequence[Sequence[int]] | str"
DataFormatSpec: TypeAlias = (
    "Literal['NHWC', 'NCHW', 'NWC', 'NCW', 'NDHWC', 'NCDHW', 'channels_last', 'channels_first'] "
    "| str | None"
)
SeedLike: TypeAlias = "int | Sequence[int] | msc_core.Tensor | None"
KernelAttrValue: TypeAlias = (
    "ScalarTensorValue | Sequence[ScalarTensorValue] | DTypeLike | ShapeLike | None"
)


@runtime_checkable
class ArrayLikeProtocol(Protocol):
    """Structural protocol for NumPy-like array objects."""

    @property
    def shape(self) -> tuple[int, ...]:
        """Return array dimensions.

        Returns:
            tuple[int, ...]: Shape tuple.
        """

    @property
    def size(self) -> int:
        """Return total number of elements.

        Returns:
            int: Element count.
        """

    def tolist(self) -> NestedTensorData:
        """Convert array contents to nested Python lists or scalar.

        Returns:
            NestedTensorData: Nested Python list or scalar value.
        """

    def item(self) -> ScalarValue:
        """Extract single scalar value from a 0D or 1-element array.

        Returns:
            ScalarValue: Extracted Python scalar.
        """


@runtime_checkable
class NumpyConvertibleProtocol(Protocol):
    """Structural protocol for objects exposing a `.numpy()` conversion method."""

    def numpy(self) -> OpValue | ArrayLikeProtocol | NestedTensorData | TensorOperand:
        """Convert tensor value to a NumPy-like array or Python scalar/sequence.

        Returns:
            OpValue | ArrayLikeProtocol | NestedTensorData | TensorOperand: Materialized value.
        """


@runtime_checkable
class ValuesHolderProtocol(Protocol):
    """Structural protocol for sparse or composite tensors exposing a `.values` attribute."""

    @property
    def values(self) -> TensorOperand:
        """Return underlying values tensor or data.

        Returns:
            TensorOperand: Underlying values.
        """


@runtime_checkable
class AssignableProtocol(Protocol):
    """Structural protocol for mutable variable-like objects supporting `.assign()`."""

    def assign(self, value: TensorOperand) -> TensorOperand:
        """Assign a new value to the variable.

        Args:
            value: New value to assign.

        Returns:
            TensorOperand: Updated variable or tensor value.
        """


@runtime_checkable
class TrackableContainerProtocol(Protocol):
    """Structural protocol for containers (like models/layers) exposing `.variables`."""

    @property
    def variables(self) -> Sequence[AssignableProtocol]:
        """Return tracked variables owned by this container.

        Returns:
            Sequence[AssignableProtocol]: Sequence of tracked variables.
        """


@runtime_checkable
class GradFnProtocol(Protocol):
    """Structural protocol for backward gradient callbacks."""

    def __call__(
        self,
        *args: TensorOperand,
        **kwargs: TensorOperand,
    ) -> TensorOperand:
        """Compute backward gradients given upstream gradients.

        Args:
            *args: Upstream gradient tensor(s).
            **kwargs: Optional keyword arguments (e.g., `variables`).

        Returns:
            TensorOperand: Input gradient(s) or `(input_grads, variable_grads)`.
        """


@runtime_checkable
class CustomGradientFnProtocol(Protocol):
    """Structural protocol for `@tf.custom_gradient` decorated forward functions."""

    def __call__(
        self,
        *args: TensorOperand,
        **kwargs: TensorOperand,
    ) -> tuple[TensorOperand, GradFnProtocol]:
        """Compute forward primal result and backward gradient callback.

        Args:
            *args: Forward positional arguments.
            **kwargs: Forward keyword arguments.

        Returns:
            tuple[TensorOperand, GradFnProtocol]: Pair of `(primal_output, grad_fn)`.
        """


@runtime_checkable
class DatasetMapFnProtocol(Protocol):
    """Structural protocol for dataset element transformation callables."""

    def __call__(self, *args: TensorOperand) -> TensorOperand:
        """Transform a dataset element.

        Args:
            *args: Dataset element components.

        Returns:
            TensorOperand: Transformed dataset element.
        """


@runtime_checkable
class CondBranchProtocol(Protocol):
    """Structural protocol for zero-argument `tf.cond` / `tf.case` branch callables."""

    def __call__(self) -> TensorOperand:
        """Evaluate the conditional branch.

        Returns:
            TensorOperand: Branch result tensor or structure.
        """


@runtime_checkable
class WhileCondProtocol(Protocol):
    """Structural protocol for `tf.while_loop` condition callables."""

    def __call__(self, *args: TensorOperand) -> TensorOperand:
        """Evaluate loop continuation condition on current loop state.

        Args:
            *args: Current loop state variables.

        Returns:
            TensorOperand: Boolean scalar or tensor condition result.
        """


@runtime_checkable
class WhileBodyProtocol(Protocol):
    """Structural protocol for `tf.while_loop` body step callables."""

    def __call__(self, *args: TensorOperand) -> TensorOperand:
        """Execute one loop body step on current loop state.

        Args:
            *args: Current loop state variables.

        Returns:
            TensorOperand: Updated loop state variables.
        """


@runtime_checkable
class CallableOperandProtocol(Protocol):
    """Structural protocol for callables passed as tensor or control-flow operands."""

    def __call__(
        self,
        *args: TensorOperand,
        **kwargs: TensorOperand,
    ) -> TensorOperand:
        """Invoke the callable operand.

        Args:
            *args: Positional arguments.
            **kwargs: Keyword arguments.

        Returns:
            TensorOperand: Result of the callable.
        """


@runtime_checkable
class TensorSpecProtocol(Protocol):
    """Structural protocol for `TensorSpec` and `TypeSpec` descriptors."""

    @property
    def shape(self) -> ShapeTuple:
        """Return expected tensor shape tuple.

        Returns:
            ShapeTuple: Dimension tuple.
        """

    @property
    def dtype(self) -> msc_dtype.DType | str:
        """Return expected tensor data type.

        Returns:
            msc_dtype.DType | str: Expected `DType`.
        """

    def is_compatible_with(self, spec_or_tensor: TensorOperand) -> bool:
        """Check whether `spec_or_tensor` is compatible with this specification.

        Args:
            spec_or_tensor: Candidate spec or tensor.

        Returns:
            bool: `True` if compatible.
        """


@runtime_checkable
class RaggedTensorProtocol(Protocol):
    """Structural protocol for `RaggedTensor` objects."""

    @property
    def flat_values(self) -> TensorOperand:
        """Return flattened innermost values.

        Returns:
            TensorOperand: Flat values.
        """

    @property
    def row_splits(self) -> tuple[int, ...]:
        """Return outermost row split offsets.

        Returns:
            tuple[int, ...]: Row split offsets.
        """


@runtime_checkable
class SparseTensorProtocol(Protocol):
    """Structural protocol for `SparseTensor` objects."""

    @property
    def indices(self) -> TensorOperand:
        """Return non-zero coordinate indices.

        Returns:
            TensorOperand: Coordinate indices.
        """

    @property
    def values(self) -> TensorOperand:
        """Return non-zero values vector.

        Returns:
            TensorOperand: Non-zero values.
        """

    @property
    def dense_shape(self) -> TensorOperand:
        """Return full dense tensor shape.

        Returns:
            TensorOperand: Dense shape.
        """


@runtime_checkable
class TrackableProtocol(Protocol):
    """Structural protocol for checkpoint-trackable objects."""

    @property
    def name(self) -> str:
        """Return trackable resource identifier.

        Returns:
            str: Resource name.
        """


EagerTensorOperand: TypeAlias = (
    "msc_core.Tensor | ArrayLikeProtocol | NumpyConvertibleProtocol "
    "| ScalarValue | Sequence[EagerTensorOperand]"
)

SymbolicTensorOperand: TypeAlias = "ProxyTensor | LogicalNode"

TensorLike: TypeAlias = (
    "msc_core.Tensor | ProxyTensor | KerasShapeAndDTypeProtocol "
    "| ArrayLikeProtocol | NumpyConvertibleProtocol | ValuesHolderProtocol "
    "| AssignableProtocol | ScalarNumeric | Sequence[TensorLike]"
)

TensorCompatible: TypeAlias = (
    "msc_core.Tensor | ProxyTensor | KerasShapeAndDTypeProtocol "
    "| msc_dtype.DType | ArrayLikeProtocol | NumpyConvertibleProtocol "
    "| ValuesHolderProtocol | AssignableProtocol | ScalarTensorValue | Sequence[TensorCompatible]"
)

NestedTensorStructure: TypeAlias = (
    "TensorCompatible | Sequence[NestedTensorStructure] "
    "| Mapping[str, NestedTensorStructure] | None"
)

StringTensorLike: TypeAlias = (
    "msc_core.Tensor | ProxyTensor | KerasShapeAndDTypeProtocol "
    "| ArrayLikeProtocol | NumpyConvertibleProtocol | str | bytes | Sequence[StringTensorLike]"
)

TrackableLike: TypeAlias = (
    "AssignableProtocol | TrackableContainerProtocol | TrackableProtocol | NumpyConvertibleProtocol"
)

TensorOperand: TypeAlias = (
    "msc_core.Tensor | ProxyTensor | KerasShapeAndDTypeProtocol "
    "| ArrayLikeProtocol | NumpyConvertibleProtocol | ValuesHolderProtocol "
    "| AssignableProtocol | TensorSpecProtocol | RaggedTensorProtocol "
    "| SparseTensorProtocol | ScalarValue | Sequence[TensorOperand] "
    "| Mapping[str, TensorOperand] | Iterable[TensorOperand]"
)

TwoTensorTuple: TypeAlias = "tuple[msc_core.Tensor, msc_core.Tensor]"


_NameArgT = TypeVar("_NameArgT")


def runtime_type_name(val: _NameArgT) -> str:
    """Return the unqualified runtime class name of `val` without accessing `.__name__`.

    Args:
        val: Candidate runtime value.

    Returns:
        str: Unqualified runtime type name string.
    """
    raw = str(type(val))
    return raw.rsplit("'", 2)[-2].rsplit(".", 1)[-1]


def ensure_tensor_compatible(
    val: OpValue | InterpreterValue | TensorOperand,
) -> TensorCompatible:
    """Narrow a candidate value to `TensorCompatible`.

    Args:
        val: Candidate value to validate.

    Returns:
        TensorCompatible: Validated tensor-compatible value.

    Raises:
        TypeError: If `val` cannot be represented as `TensorCompatible`.
    """
    if isinstance(
        val,
        (
            msc_core.Tensor,
            ProxyTensor,
            KerasTensor,
            KerasVariable,
            KerasShapeAndDTypeProtocol,
            msc_dtype.DType,
            ArrayLikeProtocol,
            NumpyConvertibleProtocol,
            ValuesHolderProtocol,
            AssignableProtocol,
            int,
            float,
            bool,
            complex,
            str,
            bytes,
        ),
    ) and not isinstance(val, Mapping):
        return val
    if isinstance(val, Sequence):
        return [ensure_tensor_compatible(item) for item in val]
    raise TypeError(f"Value of type {runtime_type_name(val)} is not TensorCompatible")


def parse_scalar_result(val: ScalarValue | TensorOperand) -> Result[CodecError, ScalarTensorValue]:
    """Parse a candidate scalar value into a total `Result[CodecError, ScalarTensorValue]`.

    Args:
        val: Candidate scalar value.

    Returns:
        Result[CodecError, ScalarTensorValue]: `Ok(ScalarTensorValue)` or `Err(CodecError)`.
    """
    if isinstance(val, (int, float, bool, complex, str, bytes)):
        return Ok(val)
    return Err(
        CodecError(
            path=("scalar",),
            expected="int | float | bool | complex | str | bytes",
            actual_description=runtime_type_name(val),
            message=f"Expected scalar value, got {runtime_type_name(val)}",
        )
    )


def ensure_scalar(val: ScalarValue | TensorOperand) -> ScalarTensorValue:
    """Narrow a candidate scalar value to `ScalarTensorValue`.

    Args:
        val: Candidate scalar value.

    Returns:
        ScalarTensorValue: Narrowed Python scalar (`int`, `float`, `bool`, `complex`, `str`, `bytes`).

    Raises:
        TypeError: If `val` is not a primitive scalar value.
    """
    parsed = parse_scalar_result(val)
    if isinstance(parsed, Err):
        raise TypeError(parsed.error.message)
    return parsed.value


def parse_shape_result(shape: ShapeLike | TensorOperand) -> Result[CodecError, ShapeTuple]:
    """Parse a `ShapeLike` value into a total `Result[CodecError, ShapeTuple]`.

    Args:
        shape: Shape integer, sequence of optional dimension sizes, or `None`.

    Returns:
        Result[CodecError, ShapeTuple]: `Ok(ShapeTuple)` or `Err(CodecError)` on invalid dimensions.
    """
    if shape is None:
        return Ok(())
    if isinstance(shape, int) and not isinstance(shape, bool):
        if shape < 0:
            return Err(
                CodecError(
                    path=("shape",),
                    expected="non-negative int",
                    actual_description=str(shape),
                    message=f"Negative dimension size {shape} is invalid.",
                )
            )
        return Ok((shape,))
    if isinstance(shape, Sequence) and not isinstance(shape, (str, bytes)):
        dims: list[int | None] = []
        for idx, dim in enumerate(shape):
            if dim is None:
                dims.append(None)
            elif isinstance(dim, int) and not isinstance(dim, bool):
                if dim < 0:
                    return Err(
                        CodecError(
                            path=("shape", str(idx)),
                            expected="non-negative int | None",
                            actual_description=str(dim),
                            message=f"Negative dimension size {dim} at axis {idx}.",
                        )
                    )
                dims.append(int(dim))
            else:
                return Err(
                    CodecError(
                        path=("shape", str(idx)),
                        expected="int | None",
                        actual_description=runtime_type_name(dim),
                        message=f"Invalid dimension element at axis {idx}.",
                    )
                )
        return Ok(tuple(dims))
    return Err(
        CodecError(
            path=("shape",),
            expected="ShapeLike",
            actual_description=runtime_type_name(shape),
            message=f"Cannot parse shape from {runtime_type_name(shape)}.",
        )
    )


def parse_int_shape_result(shape: ShapeLike | TensorOperand) -> Result[CodecError, IntTuple]:
    """Parse a static fully-defined integer shape into `Result[CodecError, IntTuple]`.

    Args:
        shape: Shape integer or sequence of concrete non-`None` integer dimensions.

    Returns:
        Result[CodecError, IntTuple]: `Ok(IntTuple)` or `Err(CodecError)` if dynamic/invalid.
    """
    parsed = parse_shape_result(shape)
    if isinstance(parsed, Err):
        return parsed
    concrete: list[int] = []
    for idx, dim in enumerate(parsed.value):
        if dim is None:
            return Err(
                CodecError(
                    path=("shape", str(idx)),
                    expected="concrete int",
                    actual_description="None",
                    message=f"Dynamic None dimension at axis {idx} is not allowed.",
                )
            )
        concrete.append(dim)
    return Ok(tuple(concrete))


def parse_axes_result(
    axis: AxisLike | TensorOperand,
    rank: int | None = None,
) -> Result[CodecError, IntTuple | None]:
    """Parse and optionally rank-normalize an `AxisLike` specification.

    Args:
        axis: Optional integer axis or sequence of integer axes.
        rank: Optional tensor rank used to normalize negative axes and check bounds.

    Returns:
        Result[CodecError, IntTuple | None]: `Ok(tuple[int, ...] | None)` or `Err(CodecError)`.
    """
    if axis is None:
        return Ok(None)
    raw_axes: list[int] = []
    if isinstance(axis, int) and not isinstance(axis, bool):
        raw_axes.append(axis)
    elif isinstance(axis, Sequence) and not isinstance(axis, (str, bytes)):
        for idx, item in enumerate(axis):
            if isinstance(item, int) and not isinstance(item, bool):
                raw_axes.append(item)
            else:
                return Err(
                    CodecError(
                        path=("axis", str(idx)),
                        expected="int",
                        actual_description=runtime_type_name(item),
                        message=f"Axis entry at index {idx} must be an integer.",
                    )
                )
    else:
        return Err(
            CodecError(
                path=("axis",),
                expected="int | Sequence[int] | None",
                actual_description=runtime_type_name(axis),
                message=f"Unsupported axis specification type {runtime_type_name(axis)}.",
            )
        )

    if rank is None:
        return Ok(tuple(raw_axes))
    normalized: list[int] = []
    for ax in raw_axes:
        norm = ax + rank if ax < 0 else ax
        if norm < 0 or norm >= rank:
            return Err(
                CodecError(
                    path=("axis",),
                    expected=f"axis in [{-rank}, {rank - 1}]",
                    actual_description=str(ax),
                    message=f"Axis {ax} is out of bounds for rank {rank}.",
                )
            )
        normalized.append(norm)
    return Ok(tuple(normalized))


def ensure_shape_tuple(shape: ShapeLike | TensorOperand) -> ShapeTuple:
    """Convert a `ShapeLike` value into a normalized `ShapeTuple`.

    Args:
        shape: Shape integer, sequence of optional dimension sizes, or `None`.

    Returns:
        ShapeTuple: Normalized tuple of `int | None` dimensions.
    """
    if shape is None:
        return ()
    if isinstance(shape, int) and not isinstance(shape, bool):
        return (shape,)
    if isinstance(shape, Sequence) and not isinstance(shape, (str, bytes)):
        return tuple(
            int(d) if isinstance(d, int) and not isinstance(d, bool) else None for d in shape
        )
    return ()


def as_operand(val: OpValue | InterpreterValue | TensorOperand) -> TensorOperand:
    """Narrow an `OpValue` or `InterpreterValue` to `TensorOperand`.

    Args:
        val: Candidate value returned by a compiler or array protocol method.

    Returns:
        TensorOperand: Narrowed operand value.

    Raises:
        TypeError: If `val` is not a valid `TensorOperand`.
    """
    if (
        isinstance(
            val,
            (
                msc_core.Tensor,
                ProxyTensor,
                KerasTensor,
                KerasVariable,
                KerasShapeAndDTypeProtocol,
                ArrayLikeProtocol,
                NumpyConvertibleProtocol,
                ValuesHolderProtocol,
                AssignableProtocol,
                TensorSpecProtocol,
                RaggedTensorProtocol,
                SparseTensorProtocol,
                int,
                float,
                bool,
                complex,
                str,
                bytes,
            ),
        )
        and not isinstance(val, Mapping)
    ) or val is None:
        return val
    if isinstance(val, Sequence):
        return [as_operand(item) for item in val]
    raise TypeError(f"Unsupported tensor operand type: {runtime_type_name(val)}")


__all__ = [
    "ArrayLikeProtocol",
    "AssignableProtocol",
    "AxisLike",
    "CallableOperandProtocol",
    "CondBranchProtocol",
    "CustomGradientFnProtocol",
    "DTypeLike",
    "DataFormatSpec",
    "DatasetMapFnProtocol",
    "EagerTensorOperand",
    "GradFnProtocol",
    "IntTuple",
    "KernelAttrValue",
    "NestedSequence",
    "NestedTensorData",
    "NestedTensorStructure",
    "NumericScalar",
    "NumpyConvertibleProtocol",
    "PaddingSpec",
    "RaggedTensorProtocol",
    "ScalarNumeric",
    "ScalarTensorValue",
    "ScalarValue",
    "SeedLike",
    "ShapeLike",
    "ShapeTuple",
    "SparseTensorProtocol",
    "StringTensorLike",
    "SymbolicTensorOperand",
    "TensorCompatible",
    "TensorLike",
    "TensorOperand",
    "TensorSpecProtocol",
    "TrackableContainerProtocol",
    "TrackableLike",
    "TrackableProtocol",
    "TwoTensorTuple",
    "ValuesHolderProtocol",
    "WhileBodyProtocol",
    "WhileCondProtocol",
    "as_operand",
    "ensure_scalar",
    "ensure_shape_tuple",
    "ensure_tensor_compatible",
    "parse_axes_result",
    "parse_int_shape_result",
    "parse_scalar_result",
    "parse_shape_result",
    "runtime_type_name",
]
