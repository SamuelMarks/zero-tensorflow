"""Closed algebraic domain error ADT and single unified boundary exception hierarchy for `zero_tensorflow`.

Models every internal domain failure as an immutable, frozen product variant inside the
closed sum type `ZeroTensorFlowDomainError` equipped with explicit GHC Core-style `Eq`
and `Pretty` witnesses, and bridges `Result` / `Validation` pipelines to upstream-compatible
Python and `tf.errors.OpError` exceptions through a single unified `ZeroTensorFlowError` root.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TypeVar

from zero_tensorflow._typing import ShapeTuple

from ml_switcheroo_compiler.core.errors import (
    CompilerDomainError,
    format_compiler_domain_error,
)
from ml_switcheroo_ir.typeclasses import (
    CodecError,
    Eq,
    Err,
    Invalid,
    NonEmpty,
    Pretty,
    Result,
    Validation,
)
from zero_keras.errors import (
    ZeroKerasDomainError,
    format_zero_keras_domain_error,
)

_T = TypeVar("_T")


@dataclass(frozen=True)
class ShapeUnificationFault:
    """Tensor shape mismatch or rank incompatibility fault."""

    operation: str
    expected: str
    actual: ShapeTuple
    reason: str


@dataclass(frozen=True)
class DTypeResolutionFault:
    """Unknown or incompatible TensorFlow `DType` resolution fault."""

    raw_dtype: str
    reason: str


@dataclass(frozen=True)
class AxisBoundsFault:
    """Out-of-bounds reduction, concatenation, or transpose axis fault."""

    axis: int
    rank: int
    operation: str


@dataclass(frozen=True)
class IndexBoundsFault:
    """Out-of-bounds element, slice, or scatter/gather index fault."""

    index: int
    limit: int
    operation: str


@dataclass(frozen=True)
class GraphTopologyFault:
    """Symbolic `Graph` / `LogicalGraph` connectivity or node lookup fault."""

    node_desc: str
    reason: str


@dataclass(frozen=True)
class AutodiffTapeFault:
    """`GradientTape` or `@tf.custom_gradient` differentiation fault."""

    operation: str
    reason: str


@dataclass(frozen=True)
class ControlFlowFault:
    """`tf.cond`, `tf.case`, `tf.while_loop`, or `tf.nest` invariant fault."""

    construct: str
    reason: str


@dataclass(frozen=True)
class SerializationFault:
    """`SavedModel`, `TypeSpec`, or `Example` `Codec` decoding fault."""

    codec_error: CodecError
    target_type: str


@dataclass(frozen=True)
class DatasetPipelineFault:
    """`tf.data.Dataset` or `TFRecord` framing/decoding pipeline fault."""

    stage: str
    reason: str


@dataclass(frozen=True)
class CheckpointFault:
    """`tf.train.Checkpoint` persistence or variable restoration fault."""

    prefix: str
    reason: str


@dataclass(frozen=True)
class ConfigurationFault:
    """Invalid hyperparameter or missing required public API argument fault."""

    component: str
    parameter: str
    reason: str


@dataclass(frozen=True)
class LookupKeyFault:
    """Missing named operation, lookup table key, or registry entry fault."""

    namespace: str
    key: str


@dataclass(frozen=True)
class KerasUpstreamFault:
    """`zero_keras` algebraic domain fault lifted into `ZeroTensorFlowDomainError`."""

    keras_error: ZeroKerasDomainError


@dataclass(frozen=True)
class CompilerUpstreamFault:
    """Tier-2 `ml-switcheroo-compiler` domain fault lifted into `ZeroTensorFlowDomainError`."""

    compiler_error: CompilerDomainError


ZeroTensorFlowDomainError = (
    ShapeUnificationFault
    | DTypeResolutionFault
    | AxisBoundsFault
    | IndexBoundsFault
    | GraphTopologyFault
    | AutodiffTapeFault
    | ControlFlowFault
    | SerializationFault
    | DatasetPipelineFault
    | CheckpointFault
    | ConfigurationFault
    | LookupKeyFault
    | KerasUpstreamFault
    | CompilerUpstreamFault
)


def format_zero_tf_domain_error(err: ZeroTensorFlowDomainError) -> str:
    """Render a `ZeroTensorFlowDomainError` variant deterministically into a diagnostic string.

    Args:
        err: Closed domain error variant to format.

    Returns:
        str: Human-readable diagnostic message.
    """
    if isinstance(err, ShapeUnificationFault):
        return (
            f"[{err.operation}] Shape mismatch: expected {err.expected}, "
            f"got {err.actual} ({err.reason})"
        )
    if isinstance(err, DTypeResolutionFault):
        return f"Cannot convert {err.raw_dtype!r} to a TensorFlow DType: {err.reason}"
    if isinstance(err, AxisBoundsFault):
        return f"[{err.operation}] Axis {err.axis} is out of bounds for tensor of rank {err.rank}."
    if isinstance(err, IndexBoundsFault):
        return f"[{err.operation}] Index {err.index} is out of bounds for limit {err.limit}."
    if isinstance(err, GraphTopologyFault):
        return f"Graph topology error at '{err.node_desc}': {err.reason}"
    if isinstance(err, AutodiffTapeFault):
        return f"Autodiff error in '{err.operation}': {err.reason}"
    if isinstance(err, ControlFlowFault):
        return f"Control-flow error in '{err.construct}': {err.reason}"
    if isinstance(err, SerializationFault):
        path_str = ".".join(str(p) for p in err.codec_error.path) or "<root>"
        return (
            f"Failed decoding {err.target_type} at '{path_str}': "
            f"expected {err.codec_error.expected}, got {err.codec_error.actual_description} "
            f"({err.codec_error.message})"
        )
    if isinstance(err, DatasetPipelineFault):
        return f"Dataset pipeline error in '{err.stage}': {err.reason}"
    if isinstance(err, CheckpointFault):
        return f"Checkpoint error at '{err.prefix}': {err.reason}"
    if isinstance(err, ConfigurationFault):
        return f"Invalid `{err.parameter}` for {err.component}: {err.reason}"
    if isinstance(err, LookupKeyFault):
        return f"Key '{err.key}' not found in {err.namespace}."
    if isinstance(err, KerasUpstreamFault):
        return f"Keras error: {format_zero_keras_domain_error(err.keras_error)}"
    return f"Compiler error: {format_compiler_domain_error(err.compiler_error)}"


ZERO_TF_ERROR_EQ: Eq[ZeroTensorFlowDomainError] = Eq(eq=lambda lhs, rhs: lhs == rhs)
ZERO_TF_ERROR_PRETTY: Pretty[ZeroTensorFlowDomainError] = Pretty(render=format_zero_tf_domain_error)


class ZeroTensorFlowError(Exception):
    """Single unified root exception wrapping a closed `ZeroTensorFlowDomainError` ADT value."""

    def __init__(
        self,
        fault: ZeroTensorFlowDomainError,
        message_override: str | None = None,
    ) -> None:
        """Initialize `ZeroTensorFlowError` with its structured algebraic `fault`.

        Args:
            fault: Closed `ZeroTensorFlowDomainError` variant describing the failure.
            message_override: Optional custom message string overriding default rendering.
        """
        self.fault: ZeroTensorFlowDomainError = fault
        rendered = (
            message_override if message_override is not None else format_zero_tf_domain_error(fault)
        )
        super().__init__(rendered)


class ZeroTensorFlowValueError(ZeroTensorFlowError, ValueError):
    """Unified `ZeroTensorFlowError` subtype compatible with upstream `ValueError` handlers."""


class ZeroTensorFlowTypeError(ZeroTensorFlowError, TypeError):
    """Unified `ZeroTensorFlowError` subtype compatible with upstream `TypeError` handlers."""


class ZeroTensorFlowKeyError(ZeroTensorFlowError, KeyError):
    """Unified `ZeroTensorFlowError` subtype compatible with upstream `KeyError` handlers."""


class ZeroTensorFlowIndexError(ZeroTensorFlowError, IndexError):
    """Unified `ZeroTensorFlowError` subtype compatible with upstream `IndexError` handlers."""


class ZeroTensorFlowRuntimeError(ZeroTensorFlowError, RuntimeError):
    """Unified `ZeroTensorFlowError` subtype compatible with upstream `RuntimeError` handlers."""


def fault_to_exception(fault: ZeroTensorFlowDomainError) -> ZeroTensorFlowError:
    """Map a closed `ZeroTensorFlowDomainError` variant to its typed `ZeroTensorFlowError` subclass.

    Args:
        fault: Closed `ZeroTensorFlowDomainError` variant.

    Returns:
        ZeroTensorFlowError: Typed exception instance matching upstream TensorFlow catch semantics.
    """
    if isinstance(fault, LookupKeyFault):
        return ZeroTensorFlowKeyError(fault)
    if isinstance(fault, IndexBoundsFault):
        return ZeroTensorFlowIndexError(fault)
    if isinstance(fault, DTypeResolutionFault):
        return ZeroTensorFlowTypeError(fault)
    if isinstance(
        fault,
        (
            GraphTopologyFault,
            AutodiffTapeFault,
            CheckpointFault,
            KerasUpstreamFault,
            CompilerUpstreamFault,
        ),
    ):
        return ZeroTensorFlowRuntimeError(fault)
    return ZeroTensorFlowValueError(fault)


def raise_on_fault(res: Result[ZeroTensorFlowDomainError, _T]) -> _T:
    """Unwrap an `Ok` value or raise the mapped `ZeroTensorFlowError` at an API boundary.

    Args:
        res: Total `Result[ZeroTensorFlowDomainError, _T]` outcome.

    Returns:
        _T: Unwrapped `Ok` payload.

    Raises:
        ZeroTensorFlowError: When `res` is `Err(fault)`.
    """
    if isinstance(res, Err):
        raise fault_to_exception(res.error)
    return res.value


def raise_on_invalid(val: Validation[NonEmpty[ZeroTensorFlowDomainError], _T]) -> _T:
    """Unwrap a `Valid` value or raise a `ZeroTensorFlowError` for accumulated validation faults.

    Args:
        val: Applicative `Validation[NonEmpty[ZeroTensorFlowDomainError], _T]` outcome.

    Returns:
        _T: Unwrapped `Valid` payload.

    Raises:
        ZeroTensorFlowError: When `val` is `Invalid(errors)` (raising the primary head fault).
    """
    if isinstance(val, Invalid):
        raise fault_to_exception(val.errors.head)
    return val.value


__all__ = [
    "AutodiffTapeFault",
    "AxisBoundsFault",
    "CheckpointFault",
    "CompilerUpstreamFault",
    "ConfigurationFault",
    "ControlFlowFault",
    "DTypeResolutionFault",
    "DatasetPipelineFault",
    "GraphTopologyFault",
    "IndexBoundsFault",
    "KerasUpstreamFault",
    "LookupKeyFault",
    "SerializationFault",
    "ShapeUnificationFault",
    "ZERO_TF_ERROR_EQ",
    "ZERO_TF_ERROR_PRETTY",
    "ZeroTensorFlowDomainError",
    "ZeroTensorFlowError",
    "ZeroTensorFlowIndexError",
    "ZeroTensorFlowKeyError",
    "ZeroTensorFlowRuntimeError",
    "ZeroTensorFlowTypeError",
    "ZeroTensorFlowValueError",
    "fault_to_exception",
    "format_zero_tf_domain_error",
    "raise_on_fault",
    "raise_on_invalid",
]
