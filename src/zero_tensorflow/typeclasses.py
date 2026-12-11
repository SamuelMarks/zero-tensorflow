"""GHC Core-style typeclass witness dictionaries, algebraic codecs, and monoids for `zero_tensorflow`.

Provides explicit frozen witness dictionaries built on `ml_switcheroo_ir.typeclasses` and
`zero_keras.typeclasses` for `TensorShape`, `Tensor`, `Variable`, `SparseTensor`, `RaggedTensor`,
`IndexedSlices`, `DType`, `DeviceSpec`, and serialization payloads without reflection or `cast`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TypeAlias

from zero_tensorflow._typing import ShapeTuple
from zero_tensorflow.core_tensor import Tensor, Variable, _to_tensor, to_dtype
from zero_tensorflow.dtypes import _DTYPE_LOOKUP, DType
from zero_tensorflow.ragged import RaggedTensor
from zero_tensorflow.sparse import SparseTensor
from zero_tensorflow.spec_types import DeviceSpec, IndexedSlices, TensorShape

from ml_switcheroo_compiler.core.device import Device, DeviceType
from ml_switcheroo_compiler.core.dtype import DType as MscDType
from ml_switcheroo_ir.typeclasses import (
    BOOL_ALL_MONOID,
    BOOL_ANY_MONOID,
    INT_EQ,
    INT_ORD,
    INT_SUM_MONOID,
    STR_EQ,
    STR_ORD,
    Codec,
    CodecError,
    Endo,
    Eq,
    Err,
    HashableWitness,
    Invalid,
    JsonCodec,
    Monoid,
    NonEmpty,
    Ok,
    Ord,
    Ordering,
    Pretty,
    Result,
    Semigroup,
    Valid,
    Validation,
    and_then,
    ap_validation,
    fold_result,
    fold_validation,
    map_err,
    map_result,
    map_validation,
    traverse_result,
    traverse_validation_ne,
    tuple_monoid,
    value_or,
    zip_validation2,
    zip_validation3,
)
from zero_keras.typeclasses import (
    COMPILER_TENSOR_EQ,
    SHAPE_TUPLE_EQ,
    SHAPE_TUPLE_HASH,
    SHAPE_TUPLE_MONOID,
    SHAPE_TUPLE_ORD,
    decode_opt_bool,
    decode_opt_float,
    decode_opt_int,
    decode_opt_shape,
    decode_opt_str,
    decode_req_float,
    decode_req_int,
)
from zero_keras.types import ConfigDict, ConfigValue

ConfigScalar: TypeAlias = "int | float | bool | str | None"
ConfigPayload: TypeAlias = "Mapping[str, ConfigValue]"


def _tf_shapes_equal(lhs: TensorShape, rhs: TensorShape) -> bool:
    """Compare two `TensorShape` instances accounting for unknown-rank states.

    Args:
        lhs: Left `TensorShape`.
        rhs: Right `TensorShape`.

    Returns:
        bool: `True` when unknown-rank flags and dimension tuples match.
    """
    if lhs._unknown_rank != rhs._unknown_rank:
        return False
    if lhs._unknown_rank:
        return True
    return SHAPE_TUPLE_EQ.eq(tuple(lhs), tuple(rhs))


def _compare_tf_shapes(lhs: TensorShape, rhs: TensorShape) -> Ordering:
    """Deterministically order `TensorShape` values (unknown rank ordered before known ranks).

    Args:
        lhs: Left `TensorShape`.
        rhs: Right `TensorShape`.

    Returns:
        Ordering: Total ordering relationship (`LT`, `EQ`, or `GT`).
    """
    if lhs._unknown_rank and rhs._unknown_rank:
        return Ordering.EQ
    if lhs._unknown_rank:
        return Ordering.LT
    if rhs._unknown_rank:
        return Ordering.GT
    return SHAPE_TUPLE_ORD.compare(tuple(lhs), tuple(rhs))


def _combine_tf_shapes(lhs: TensorShape, rhs: TensorShape) -> TensorShape:
    """Associatively concatenate two `TensorShape` values (unknown rank acts as absorbing).

    Args:
        lhs: Left `TensorShape`.
        rhs: Right `TensorShape`.

    Returns:
        TensorShape: Concatenated `TensorShape`.
    """
    return lhs.concatenate(rhs)


TF_TENSOR_SHAPE_EQ: Eq[TensorShape] = Eq(eq=_tf_shapes_equal)
TF_TENSOR_SHAPE_ORD: Ord[TensorShape] = Ord(
    eq_witness=TF_TENSOR_SHAPE_EQ,
    compare=_compare_tf_shapes,
)
TF_TENSOR_SHAPE_MONOID: Monoid[TensorShape] = Monoid(
    empty=lambda: TensorShape(()),
    semigroup=Semigroup(combine=_combine_tf_shapes),
)

DTYPE_EQ: Eq[DType] = Eq(eq=lambda lhs, rhs: lhs.name == rhs.name)


def _device_specs_equal(lhs: DeviceSpec, rhs: DeviceSpec) -> bool:
    """Compare two `DeviceSpec` instances structurally across all 5 coordinates.

    Args:
        lhs: Left `DeviceSpec`.
        rhs: Right `DeviceSpec`.

    Returns:
        bool: `True` when job, replica, task, device_type, and device_index match.
    """
    return (
        lhs.job == rhs.job
        and lhs.replica == rhs.replica
        and lhs.task == rhs.task
        and (lhs.device_type or "CPU") == (rhs.device_type or "CPU")
        and (lhs.device_index if lhs.device_index is not None else 0)
        == (rhs.device_index if rhs.device_index is not None else 0)
    )


DEVICE_SPEC_EQ: Eq[DeviceSpec] = Eq(eq=_device_specs_equal)


def _tf_tensors_equal(lhs: Tensor, rhs: Tensor) -> bool:
    """Compare two `zero_tensorflow.Tensor` values by shape, `DType`, and element values.

    Args:
        lhs: Left `Tensor`.
        rhs: Right `Tensor`.

    Returns:
        bool: `True` if both are uninitialized or share equal shape, `DType`, and payload.
    """
    if lhs._tensor is None and rhs._tensor is None:
        return True
    if lhs._tensor is None or rhs._tensor is None:
        return False
    if lhs.dtype.name != rhs.dtype.name:
        return False
    return COMPILER_TENSOR_EQ.eq(lhs._tensor, rhs._tensor)


TF_TENSOR_EQ: Eq[Tensor] = Eq(eq=_tf_tensors_equal)


def _tf_variables_equal(lhs: Variable, rhs: Variable) -> bool:
    """Compare two `zero_tensorflow.Variable` instances by trainability, `DType`, and payload.

    Args:
        lhs: Left `Variable`.
        rhs: Right `Variable`.

    Returns:
        bool: `True` when trainability and tensor values match.
    """
    if bool(lhs.trainable) != bool(rhs.trainable):
        return False
    return TF_TENSOR_EQ.eq(lhs, rhs)


TF_VARIABLE_EQ: Eq[Variable] = Eq(eq=_tf_variables_equal)


def _sparse_tensors_equal(lhs: SparseTensor, rhs: SparseTensor) -> bool:
    """Compare two `SparseTensor` instances by indices, values, and dense shape.

    Args:
        lhs: Left `SparseTensor`.
        rhs: Right `SparseTensor`.

    Returns:
        bool: `True` when `indices`, `values`, and `dense_shape` match.
    """
    return (
        COMPILER_TENSOR_EQ.eq(_to_tensor(lhs.indices), _to_tensor(rhs.indices))
        and COMPILER_TENSOR_EQ.eq(_to_tensor(lhs.values), _to_tensor(rhs.values))
        and tuple(lhs.shape) == tuple(rhs.shape)
    )


SPARSE_TENSOR_EQ: Eq[SparseTensor] = Eq(eq=_sparse_tensors_equal)


def _ragged_tensors_equal(lhs: RaggedTensor, rhs: RaggedTensor) -> bool:
    """Compare two `RaggedTensor` instances by `row_splits` and `flat_values`.

    Args:
        lhs: Left `RaggedTensor`.
        rhs: Right `RaggedTensor`.

    Returns:
        bool: `True` when `row_splits` and `flat_values` match.
    """
    return tuple(lhs.row_splits) == tuple(rhs.row_splits) and COMPILER_TENSOR_EQ.eq(
        _to_tensor(lhs.flat_values), _to_tensor(rhs.flat_values)
    )


RAGGED_TENSOR_EQ: Eq[RaggedTensor] = Eq(eq=_ragged_tensors_equal)


def _indexed_slices_equal(lhs: IndexedSlices, rhs: IndexedSlices) -> bool:
    """Compare two `IndexedSlices` instances by `values`, `indices`, and `dense_shape`.

    Args:
        lhs: Left `IndexedSlices`.
        rhs: Right `IndexedSlices`.

    Returns:
        bool: `True` when values, indices, and optional dense shape match.
    """
    if not TF_TENSOR_EQ.eq(lhs.values, rhs.values) or not TF_TENSOR_EQ.eq(lhs.indices, rhs.indices):
        return False
    if lhs.dense_shape is None and rhs.dense_shape is None:
        return True
    if lhs.dense_shape is None or rhs.dense_shape is None:
        return False
    return COMPILER_TENSOR_EQ.eq(_to_tensor(lhs.dense_shape), _to_tensor(rhs.dense_shape))


INDEXED_SLICES_EQ: Eq[IndexedSlices] = Eq(eq=_indexed_slices_equal)


def _encode_tf_dtype_to_compiler(tf_dt: DType) -> MscDType:
    """Encode a `zero_tensorflow.dtypes.DType` into its canonical compiler `DType`.

    Args:
        tf_dt: TensorFlow `DType` descriptor.

    Returns:
        MscDType: Canonical Tier-2 compiler `DType`.
    """
    return tf_dt.as_compiler_dtype


def _decode_compiler_dtype_to_tf(msc_dt: MscDType) -> Result[CodecError, DType]:
    """Decode a canonical compiler `DType` into a `zero_tensorflow.dtypes.DType`.

    Args:
        msc_dt: Compiler `DType` enum value.

    Returns:
        Result[CodecError, DType]: `Ok(DType)` when representable in TensorFlow, else `Err`.
    """
    key = msc_dt.value.strip().lower()
    if key in _DTYPE_LOOKUP:
        return Ok(_DTYPE_LOOKUP[key])
    return Err(
        CodecError(
            path=("dtype",),
            expected="TensorFlow-supported compiler DType",
            actual_description=repr(msc_dt.value),
            message=f"Compiler DType {msc_dt.value!r} has no TensorFlow DType mapping.",
        )
    )


TF_DTYPE_CODEC: Codec[MscDType, DType] = Codec(
    encode=_encode_tf_dtype_to_compiler,
    decode=_decode_compiler_dtype_to_tf,
)


def parse_tf_dtype_wire(wire: str) -> Result[CodecError, DType]:
    """Validate and decode a wire dtype name string into `Result[CodecError, DType]`.

    Args:
        wire: Candidate TensorFlow dtype string (e.g., `'float32'`, `'int64'`, `'bfloat16'`).

    Returns:
        Result[CodecError, DType]: `Ok(DType)` if valid, else `Err(CodecError)`.
    """
    clean = wire.strip().lower()
    if clean in _DTYPE_LOOKUP:
        return Ok(to_dtype(clean))
    return Err(
        CodecError(
            path=("dtype",),
            expected="valid TensorFlow DType name",
            actual_description=repr(wire),
            message=f"Unknown TensorFlow DType string {wire!r}.",
        )
    )


TF_DTYPE_WIRE_CODEC: Codec[str, DType] = Codec(
    encode=lambda dt: dt.name,
    decode=parse_tf_dtype_wire,
)


def _encode_tf_device_to_compiler(spec: DeviceSpec) -> Device:
    """Encode a `DeviceSpec` into a canonical compiler `Device`.

    Args:
        spec: TensorFlow `DeviceSpec`.

    Returns:
        Device: Compiler `Device` instance.
    """
    dev_kind = (spec.device_type or "CPU").upper()
    ordinal = int(spec.device_index) if isinstance(spec.device_index, int) else 0
    if dev_kind in ("GPU", "CUDA"):
        return Device(DeviceType.GPU, ordinal)
    if dev_kind == "WEBGPU":
        return Device(DeviceType.WEBGPU, ordinal)
    return Device(DeviceType.CPU, ordinal)


def _decode_compiler_device_to_tf(dev: Device) -> Result[CodecError, DeviceSpec]:
    """Decode a compiler `Device` into a canonical `DeviceSpec`.

    Args:
        dev: Compiler `Device` instance.

    Returns:
        Result[CodecError, DeviceSpec]: `Ok(DeviceSpec)` with uppercase `device_type` and ordinal.
    """
    return Ok(DeviceSpec(device_type=dev.type.upper(), device_index=int(dev.index)))


TF_DEVICE_CODEC: Codec[Device, DeviceSpec] = Codec(
    encode=_encode_tf_device_to_compiler,
    decode=_decode_compiler_device_to_tf,
)


def parse_tf_device_wire(wire: str) -> Result[CodecError, DeviceSpec]:
    """Validate and decode a TensorFlow device string into `Result[CodecError, DeviceSpec]`.

    Args:
        wire: Device string (`'/device:CPU:0'`, `'/job:worker/task:0/device:GPU:1'`, or `'CPU:0'`).

    Returns:
        Result[CodecError, DeviceSpec]: `Ok(DeviceSpec)` if valid, else `Err(CodecError)`.
    """
    clean = wire.strip()
    if not clean:
        return Err(
            CodecError(
                path=("device",),
                expected="non-empty TensorFlow device string",
                actual_description="''",
                message="Device string cannot be empty.",
            )
        )
    parsed = DeviceSpec.from_string(clean)
    if parsed.device_type not in ("CPU", "GPU", "TPU", "WEBGPU"):
        return Err(
            CodecError(
                path=("device", "device_type"),
                expected="'CPU', 'GPU', 'TPU', or 'WEBGPU'",
                actual_description=repr(wire),
                message=f"Could not resolve valid device_type from {wire!r}.",
            )
        )
    if parsed.device_index is None:
        parsed = DeviceSpec(
            job=parsed.job,
            replica=parsed.replica,
            task=parsed.task,
            device_type=parsed.device_type,
            device_index=0,
        )
    return Ok(parsed)


TF_DEVICE_WIRE_CODEC: Codec[str, DeviceSpec] = Codec(
    encode=lambda spec: (
        spec.to_string() or f"/device:{spec.device_type or 'CPU'}:{spec.device_index or 0}"
    ),
    decode=parse_tf_device_wire,
)


def decode_req_str(cfg: ConfigPayload, key: str) -> Result[CodecError, str]:
    """Decode a required string field `key` from a configuration mapping without `cast`.

    Args:
        cfg: Source configuration mapping.
        key: Required string field key.

    Returns:
        Result[CodecError, str]: `Ok(str)` or `Err(CodecError)`.
    """
    if key not in cfg:
        return Err(
            CodecError(
                path=(key,),
                expected="str",
                actual_description="missing",
                message=f"Required string field '{key}' is missing.",
            )
        )
    raw = cfg[key]
    if isinstance(raw, str):
        return Ok(raw)
    return Err(
        CodecError(
            path=(key,),
            expected="str",
            actual_description=str(type(raw)),
            message=f"Field '{key}' must be a str.",
        )
    )


def decode_numeric_list(cfg: ConfigPayload, key: str) -> Result[CodecError, list[float]]:
    """Decode a required sequence of numeric values at `key` into `list[float]`.

    Args:
        cfg: Source configuration mapping.
        key: Field key holding a list or tuple of numbers.

    Returns:
        Result[CodecError, list[float]]: `Ok(list[float])` or `Err(CodecError)`.
    """
    if key not in cfg:
        return Err(
            CodecError(
                path=(key,),
                expected="sequence of float",
                actual_description="missing",
                message=f"Required numeric list field '{key}' is missing.",
            )
        )
    raw = cfg[key]
    if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
        values: list[float] = []
        for idx, item in enumerate(raw):
            if isinstance(item, (int, float)) and not isinstance(item, bool):
                values.append(float(item))
            else:
                return Err(
                    CodecError(
                        path=(key, str(idx)),
                        expected="int | float",
                        actual_description=str(type(item)),
                        message=f"Invalid numeric element at {key}[{idx}].",
                    )
                )
        return Ok(values)
    return Err(
        CodecError(
            path=(key,),
            expected="sequence of float",
            actual_description=str(type(raw)),
            message=f"Field '{key}' must be a list or tuple of numbers.",
        )
    )


TENSOR_TUPLE_MONOID: Monoid[tuple[Tensor, ...]] = tuple_monoid()

__all__ = [
    "BOOL_ALL_MONOID",
    "BOOL_ANY_MONOID",
    "COMPILER_TENSOR_EQ",
    "Codec",
    "CodecError",
    "ConfigDict",
    "ConfigPayload",
    "ConfigScalar",
    "ConfigValue",
    "DEVICE_SPEC_EQ",
    "DTYPE_EQ",
    "Endo",
    "Eq",
    "Err",
    "HashableWitness",
    "INDEXED_SLICES_EQ",
    "INT_EQ",
    "INT_ORD",
    "INT_SUM_MONOID",
    "Invalid",
    "JsonCodec",
    "Monoid",
    "NonEmpty",
    "Ok",
    "Ord",
    "Ordering",
    "Pretty",
    "RAGGED_TENSOR_EQ",
    "Result",
    "SHAPE_TUPLE_EQ",
    "SHAPE_TUPLE_HASH",
    "SHAPE_TUPLE_MONOID",
    "SHAPE_TUPLE_ORD",
    "SPARSE_TENSOR_EQ",
    "STR_EQ",
    "STR_ORD",
    "Semigroup",
    "TENSOR_TUPLE_MONOID",
    "TF_DEVICE_CODEC",
    "TF_DEVICE_WIRE_CODEC",
    "TF_DTYPE_CODEC",
    "TF_DTYPE_WIRE_CODEC",
    "TF_TENSOR_EQ",
    "TF_TENSOR_SHAPE_EQ",
    "TF_TENSOR_SHAPE_MONOID",
    "TF_TENSOR_SHAPE_ORD",
    "TF_VARIABLE_EQ",
    "ShapeTuple",
    "Valid",
    "Validation",
    "and_then",
    "ap_validation",
    "decode_numeric_list",
    "decode_opt_bool",
    "decode_opt_float",
    "decode_opt_int",
    "decode_opt_shape",
    "decode_opt_str",
    "decode_req_float",
    "decode_req_int",
    "decode_req_str",
    "fold_result",
    "fold_validation",
    "map_err",
    "map_result",
    "map_validation",
    "parse_tf_device_wire",
    "parse_tf_dtype_wire",
    "traverse_result",
    "traverse_validation_ne",
    "value_or",
    "zip_validation2",
    "zip_validation3",
]
