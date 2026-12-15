"""Core `Tensor`, `Variable`, dtype conversion, and wrapping primitives."""

from __future__ import annotations

import builtins
import math
import uuid
from collections.abc import Callable, Iterator, Sequence
from typing import TypeAlias, TypeGuard, TypeVar

import zero_tensorflow.dtypes as _dtypes
from zero_tensorflow._typing import (
    ArrayLikeProtocol,
    DTypeLike,
    IntTuple,
    NestedTensorData,
    NumpyConvertibleProtocol,
    RaggedTensorProtocol,
    ShapeLike,
    ShapeTuple,
    TensorOperand,
    ValuesHolderProtocol,
    as_operand,
    ensure_shape_tuple,
    runtime_type_name,
)

import ml_switcheroo_compiler
import ml_switcheroo_compiler.ops as _msc_ops
import ml_switcheroo_compiler.ops.shape.indexing as _msc_indexing
import ml_switcheroo_compiler.ops.shape.scatter as _msc_scatter
from ml_switcheroo_compiler.backends.eager_registry import BackendArg
from ml_switcheroo_compiler.backends.numpy.generator import NumpyGenerator
from ml_switcheroo_compiler.core.config import config as _compiler_config
from ml_switcheroo_compiler.core.dtype import DType as _MscDType
from ml_switcheroo_compiler.core.shape import OpValue
from ml_switcheroo_compiler.core.tensor import TensorConfig, ensure_tensor
from ml_switcheroo_compiler.interpreter.evaluator import evaluate_graph
from ml_switcheroo_compiler.ops.dispatcher import dispatch_multi_op, dispatch_op
from ml_switcheroo_compiler.tracing import ProxyTensor
from ml_switcheroo_compiler.tracing.state import global_tracing_state as _tracer
from ml_switcheroo_ir import (
    AttributeValue,
    LogicalGraph,
    LogicalNode,
)
from ml_switcheroo_ir import (
    DType as _IrDType,
)
from ml_switcheroo_ir import (
    TensorSpec as _IrTensorSpec,
)

from zero_keras import ops as _ops  # isort: skip
from zero_keras.tensors import KerasTensor  # isort: skip
from zero_keras.tensors import Variable as KerasVariable  # isort: skip

_EqT = TypeVar("_EqT")
_SliceItem: TypeAlias = (
    "int | slice[int | None, int | None, int | None] | None | builtins.ellipsis | Tensor"
)
_SliceSpec: TypeAlias = "_SliceItem | builtins.tuple[_SliceItem, ...]"

_VALID_IR_DTYPES: frozenset[str] = frozenset(m.value for m in _IrDType)
_PURE_FUNCTIONAL_TRACE_DEPTH: int = 0
_GRAPH_INPUT_FEEDS: dict[int, dict[str, OpValue]] = {}
_ACTIVE_FUNCTION_CAPTURES: list[
    builtins.tuple[
        list[builtins.tuple[str, Variable]],
        dict[int, builtins.tuple[Variable, str]],
    ]
] = []

_ONNX_CODE_TO_DTYPE: dict[int, str] = {
    1: "float32",
    2: "uint8",
    3: "int8",
    4: "uint16",
    5: "int16",
    6: "int32",
    7: "int64",
    9: "bool",
    10: "float16",
    11: "float64",
    12: "uint32",
    13: "uint64",
    16: "bfloat16",
}

_EVAL_OP_ALIASES: dict[str, str] = {
    "GatherND": "GatherNd",
    "ScatterND": "ScatterNd",
    "LessOrEqual": "LessEqual",
    "GreaterOrEqual": "GreaterEqual",
}

_BINARY_MINMAX_ALIASES: dict[str, str] = {
    "Min": "Minimum",
    "Max": "Maximum",
}


class _TfGraphEvalBackend(NumpyGenerator):
    """NumPy graph interpreter backend adapter normalizing `ConvConfig` and ONNX op schemas."""

    @classmethod
    def execute_op(cls, op_type: str, *args: BackendArg, **kwargs: BackendArg) -> BackendArg:
        """Execute an IR operation, unpacking `ConvConfig` and normalizing ONNX/TF schemas.

        Args:
            op_type: Canonical IR operation name.
            *args: Positional operand buffers.
            **kwargs: Operation attributes.

        Returns:
            BackendArg: Computed array or scalar buffer.
        """
        if op_type == "ConvGeneralDilated" and "config" in kwargs and len(args) == 2:
            kw_conv = dict(kwargs)
            cfg = kw_conv.pop("config")
            return super().execute_op("ConvGeneralDilated", args[0], args[1], cfg, **kw_conv)
        if (
            op_type in ("Concat", "Concatenate")
            and len(args) >= 1
            and not isinstance(args[0], (builtins.list, builtins.tuple))
        ):
            return super().execute_op("Concatenate", builtins.list(args), **kwargs)
        if op_type == "BroadcastTo" and len(args) == 1 and "shape" in kwargs:
            return super().execute_op("BroadcastTo", args[0], kwargs["shape"])
        if op_type == "Gather" and len(args) == 2:
            return super().execute_op("Take", args[0], args[1], axis=kwargs.get("axis", 0))
        if op_type == "OneHot" and len(args) == 3:
            return super().execute_op("OneHot", args[0], args[1], **kwargs)
        if op_type == "NonZero":
            nz_tup = super().execute_op("Nonzero", *args)
            return super().execute_op("Asarray", nz_tup, dtype="int64")
        if op_type == "ScatterElements" and len(args) == 3:
            base, idx, upd = args[0], args[1], args[2]
            raw_ax = kwargs.get("axis", 0)
            ax = (
                int(raw_ax)
                if isinstance(raw_ax, int) and not isinstance(raw_ax, builtins.bool)
                else 0
            )
            base_sh = base.shape if isinstance(base, ArrayLikeProtocol) else ()
            idx_sh = idx.shape if isinstance(idx, ArrayLikeProtocol) else ()
            norm_ax = ax + len(base_sh) if ax < 0 else ax
            need_move = norm_ax != 0 and len(base_sh) > 1
            work_base = super().execute_op("Moveaxis", base, norm_ax, 0) if need_move else base
            idx_rank = len(idx_sh)
            upd_axes = [
                *builtins.range(norm_ax, norm_ax + idx_rank),
                *builtins.range(0, norm_ax),
                *builtins.range(norm_ax + idx_rank, len(base_sh) + idx_rank - 1),
            ]
            work_upd = super().execute_op("Transpose", upd, axes=upd_axes) if need_move else upd
            n_idx = max(1, math.prod(idx_sh))
            work_base_sh = work_base.shape if isinstance(work_base, ArrayLikeProtocol) else ()
            idx_2d = super().execute_op("Reshape", idx, (n_idx, 1))
            upd_flat = super().execute_op("Reshape", work_upd, (n_idx, *work_base_sh[1:]))
            scattered = super().execute_op("TensorScatterAdd", work_base, idx_2d, upd_flat)
            return super().execute_op("Moveaxis", scattered, 0, norm_ax) if need_move else scattered
        if op_type == "Reshape" and "orig_in_shape" in kwargs:
            kw_res = dict(kwargs)
            orig_in = kw_res.pop("orig_in_shape")
            x_arr = args[0]
            if (
                isinstance(x_arr, ArrayLikeProtocol)
                and builtins.list(x_arr.shape) == kw_res.get("shape")
                and builtins.list(x_arr.shape) != orig_in
            ):
                kw_res["shape"] = orig_in
            return super().execute_op("Reshape", *args, **kw_res)
        if op_type == "Cast" and "to" in kwargs and "dtype" not in kwargs:
            kw_cast = dict(kwargs)
            raw_to = kw_cast.pop("to")
            to_code = (
                int(raw_to)
                if isinstance(raw_to, int) and not isinstance(raw_to, builtins.bool)
                else 1
            )
            kw_cast["dtype"] = _ONNX_CODE_TO_DTYPE.get(to_code, "float32")
            return super().execute_op("Cast", *args, **kw_cast)
        if op_type in ("Squeeze", "Unsqueeze", "ExpandDims") and "axes" in kwargs:
            kw_ax = dict(kwargs)
            raw_sq_axes = kw_ax.pop("axes")
            kw_ax["axis"] = (
                builtins.tuple(int(a) if isinstance(a, int) else 0 for a in raw_sq_axes)
                if isinstance(raw_sq_axes, (builtins.list, builtins.tuple))
                else raw_sq_axes
            )
            target_sq_op = "Squeeze" if op_type == "Squeeze" else "ExpandDims"
            return super().execute_op(target_sq_op, *args, **kw_ax)
        if op_type.startswith("Reduce"):
            kw_red = dict(kwargs)
            if "axes" in kw_red and "axis" not in kw_red:
                raw_axes = kw_red.pop("axes")
                kw_red["axis"] = (
                    builtins.tuple(int(a) if isinstance(a, int) else 0 for a in raw_axes)
                    if isinstance(raw_axes, (builtins.list, builtins.tuple))
                    else raw_axes
                )
            if "keepdims" in kw_red:
                kw_red["keepdims"] = builtins.bool(kw_red["keepdims"])
            return super().execute_op(op_type, *args, **kw_red)
        mapped_op = (
            _BINARY_MINMAX_ALIASES[op_type]
            if op_type in _BINARY_MINMAX_ALIASES and len(args) >= 2
            else _EVAL_OP_ALIASES.get(op_type, op_type)
        )
        return super().execute_op(mapped_op, *args, **kwargs)


def enter_pure_functional_trace() -> None:
    """Increment the pure-functional module tracing depth to suppress state mutation nodes."""
    global _PURE_FUNCTIONAL_TRACE_DEPTH
    _PURE_FUNCTIONAL_TRACE_DEPTH += 1


def exit_pure_functional_trace() -> None:
    """Decrement the pure-functional module tracing depth."""
    global _PURE_FUNCTIONAL_TRACE_DEPTH
    _PURE_FUNCTIONAL_TRACE_DEPTH = max(0, _PURE_FUNCTIONAL_TRACE_DEPTH - 1)


def _int_shape(t: ml_switcheroo_compiler.Tensor | KerasTensor | Tensor) -> IntTuple:
    """Extract a concrete integer shape tuple `tuple[int, ...]` from `t`.

    Args:
        t: Compiler `Tensor`, `KerasTensor`, or `zero_tensorflow.Tensor`.

    Returns:
        IntTuple: Concrete integer dimensions (mapping symbolic dimensions to `0`).
    """
    return builtins.tuple(
        int(d) if isinstance(d, int) and not isinstance(d, builtins.bool) else 0
        for d in (t.shape or ())
    )


def to_dtype(x: DTypeLike | type | TensorOperand = None) -> _dtypes.DType:
    """Convert a string, Python type, compiler `DType`, or `tf.DType` to `zero_tensorflow.dtypes.DType`.

    Args:
        x: Input dtype representation (`DType`, `msc_dtype.DType`, string name, Python type, or `None`).

    Returns:
        _dtypes.DType: Corresponding `zero_tensorflow.dtypes.DType` (defaults to `float32` when `None`).

    Raises:
        TypeError: If `x` is not a recognized data type representation.
    """
    if x is None:
        return _dtypes.float32
    if isinstance(x, _dtypes.DType):
        return x
    lookup = _dtypes._DTYPE_LOOKUP
    if isinstance(x, (_MscDType, type)) and x in lookup:
        return lookup[x]
    if isinstance(x, str):
        normalized = x.strip().lower()
        if normalized in lookup:
            return lookup[normalized]
        raise TypeError(f"Cannot convert {x!r} to a TensorFlow DType.")
    if isinstance(x, type):
        raw_tp = str(x)
        type_key = (
            raw_tp.rsplit("'", 2)[-2].rsplit(".", 1)[-1].lower()
            if "'" in raw_tp
            else raw_tp.lower()
        )
        if type_key in lookup:
            return lookup[type_key]
    raise TypeError(f"Cannot convert {x!r} of type {runtime_type_name(x)} to a TensorFlow DType.")


def _to_attribute_value(val: NestedTensorData | OpValue) -> AttributeValue:
    """Convert a scalar or nested sequence into an `AttributeValue`.

    Args:
        val: Candidate constant value.

    Returns:
        AttributeValue: Validated IR attribute value.
    """
    if isinstance(val, Sequence) and not isinstance(val, (str, bytes)):
        return [_to_attribute_value(item) for item in val]
    if isinstance(val, (int, float, builtins.bool, str)) or val is None:
        return val
    return str(val)


def _extract_constant_value(
    data_obj: OpValue,
) -> AttributeValue:
    """Extract a serializable constant value from a tensor data payload.

    Args:
        data_obj: Underlying tensor data payload.

    Returns:
        AttributeValue: Python list or scalar value compatible with LogicalNode.
    """
    if isinstance(data_obj, ArrayLikeProtocol):
        return _to_attribute_value(data_obj.tolist())
    return _to_attribute_value(data_obj)


def _contains_traced_leaf(val: TensorOperand) -> builtins.bool:
    """Return whether `val` recursively contains any symbolic `ProxyTensor`-backed tensor.

    Args:
        val: Candidate tensor or nested sequence operand.

    Returns:
        bool: `True` when a leaf is a symbolic traced tensor.
    """
    if isinstance(val, ProxyTensor):
        return True
    if isinstance(val, ml_switcheroo_compiler.Tensor):
        return isinstance(val.data, ProxyTensor)
    if isinstance(val, Tensor):
        return val._tensor is not None and isinstance(val._tensor.data, ProxyTensor)
    if isinstance(val, Sequence) and not isinstance(val, (str, bytes)):
        return any(_contains_traced_leaf(item) for item in val)
    return False


def _extract_flat_1d_list(tensor_obj: ml_switcheroo_compiler.Tensor) -> list[AttributeValue]:
    """Extract a flat 1-D list of primitive scalar `AttributeValue`s from a concrete compiler tensor.

    Args:
        tensor_obj: Concrete compiler `Tensor` of rank `>= 1`.

    Returns:
        list[AttributeValue]: Flat 1-D list of scalar values suitable for ONNX `Constant`.
    """
    prev_tracing = _tracer.is_tracing
    _tracer.is_tracing = False
    prev_eager = _compiler_config.eager_mode
    _compiler_config.eager_mode = True
    try:
        raveled = ensure_tensor(_ops.ravel(tensor_obj))
        count = (
            raveled.shape[0] if len(raveled.shape) > 0 and isinstance(raveled.shape[0], int) else 0
        )
        out: list[AttributeValue] = []
        for idx in range(count):
            el = ensure_tensor(_ops.get_item(raveled, idx))
            raw_item = el.data.item() if isinstance(el.data, ArrayLikeProtocol) else el.data
            out.append(_to_attribute_value(raw_item))
        return out
    finally:
        _compiler_config.eager_mode = prev_eager
        _tracer.is_tracing = prev_tracing


def _extract_scalar_or_1d_attr(tensor_obj: ml_switcheroo_compiler.Tensor) -> AttributeValue:
    """Extract a scalar or 1-D list `AttributeValue` from a rank-0 or rank-1 concrete compiler tensor.

    Args:
        tensor_obj: Concrete compiler `Tensor` of rank `0` or `1`.

    Returns:
        AttributeValue: Scalar or 1-D list attribute payload.
    """
    shape = _int_shape(tensor_obj)
    if len(shape) == 0:
        raw_scalar = (
            tensor_obj.data.item()
            if isinstance(tensor_obj.data, ArrayLikeProtocol)
            else tensor_obj.data
        )
        return _to_attribute_value(raw_scalar)
    return _extract_flat_1d_list(tensor_obj)


def _unwrap_nested_operand(val: Tensor | TensorOperand) -> OpValue:
    """Recursively unwrap `Tensor` elements inside nested sequences without calling `.tolist()`.

    Args:
        val: Candidate `Tensor`, scalar, or nested sequence.

    Returns:
        OpValue: Raw compiler/backend operand or nested list of operands.
    """
    if isinstance(val, Tensor):
        t = _to_tensor(val)
        return t.data
    if isinstance(val, ml_switcheroo_compiler.Tensor):
        return val.data
    if isinstance(val, Sequence) and not isinstance(val, (str, bytes)):
        return [_unwrap_nested_operand(item) for item in val]
    if isinstance(val, (int, float, builtins.bool, str, bytes, complex)) or val is None:
        return val
    return _to_tensor(val).data


def _to_tensor(
    x: Tensor | TensorOperand,
    dtype: DTypeLike | TensorOperand = None,
) -> ml_switcheroo_compiler.Tensor:
    """Convert an input value or `Tensor` into a backend compiler `Tensor`.

    Args:
        x: Input tensor, array, scalar, or sequence.
        dtype: Optional target data type.

    Returns:
        ml_switcheroo_compiler.Tensor: Converted compiler tensor.
    """
    original_tensor: Tensor | None = None
    unwrapped: TensorOperand
    if isinstance(x, Tensor):
        original_tensor = x
        unwrapped = x._tensor
    else:
        unwrapped = x

    if isinstance(unwrapped, KerasVariable):
        unwrapped = as_operand(unwrapped.numpy())
    elif isinstance(unwrapped, KerasTensor):
        if isinstance(unwrapped.data, ml_switcheroo_compiler.Tensor):
            unwrapped = unwrapped.data
        elif unwrapped.data is not None:
            unwrapped = ensure_tensor(_ops.convert_to_tensor(unwrapped.data, dtype=unwrapped.dtype))
        else:
            concrete_dims = builtins.tuple(
                int(d) if isinstance(d, int) and not isinstance(d, builtins.bool) and d >= 0 else 1
                for d in (unwrapped.shape or ())
            )
            unwrapped = ensure_tensor(_ops.zeros(concrete_dims, dtype=unwrapped.dtype))

    if isinstance(unwrapped, ml_switcheroo_compiler.Tensor):
        if dtype is not None:
            target_msc_dt = to_dtype(dtype).as_compiler_dtype
            if unwrapped.dtype != target_msc_dt:
                unwrapped = ensure_tensor(_ops.cast(unwrapped, target_msc_dt.value))
        if _tracer.is_tracing and not isinstance(unwrapped.data, ProxyTensor):
            active_graph = _tracer.active_graph
            graph_id = id(active_graph)
            traced_map = original_tensor._traced_node_ids if original_tensor is not None else None
            if (
                traced_map is not None
                and graph_id in traced_map
                and active_graph is not None
                and (
                    str(traced_map[graph_id]) in active_graph.nodes
                    or str(traced_map[graph_id]) in active_graph.inputs
                )
            ):
                out_id = str(traced_map[graph_id])
                _tracer.constant_cache[id(unwrapped.data)] = out_id
                pt = ProxyTensor(
                    id=out_id,
                    shape=_int_shape(unwrapped),
                    dtype=unwrapped.dtype.value,
                )
                return ml_switcheroo_compiler.Tensor(
                    data=pt,
                    config=TensorConfig(
                        shape=unwrapped.shape,
                        dtype=unwrapped.dtype,
                        device=unwrapped.device,
                    ),
                )

            shape_tup = _int_shape(unwrapped)
            if isinstance(original_tensor, Variable) and active_graph is not None:
                out_id = f"var_{uuid.uuid4().hex[:8]}"
                active_graph.inputs.append(out_id)
                dt_str = unwrapped.dtype.value
                ir_dt = _IrDType(dt_str) if dt_str in _VALID_IR_DTYPES else _IrDType("float32")
                active_graph.input_specs[out_id] = _IrTensorSpec(shape=shape_tup, dtype=ir_dt)
                _GRAPH_INPUT_FEEDS.setdefault(graph_id, {})[out_id] = unwrapped.data
                _tracer.constant_cache[id(unwrapped.data)] = out_id
                original_tensor._traced_node_ids[graph_id] = out_id
                if _ACTIVE_FUNCTION_CAPTURES:
                    _ACTIVE_FUNCTION_CAPTURES[-1][0].append((out_id, original_tensor))
                pt = ProxyTensor(
                    id=out_id,
                    shape=shape_tup,
                    dtype=dt_str,
                )
                return ml_switcheroo_compiler.Tensor(
                    data=pt,
                    config=TensorConfig(
                        shape=unwrapped.shape,
                        dtype=unwrapped.dtype,
                        device=unwrapped.device,
                    ),
                )

            if len(shape_tup) <= 1:
                out_id = str(uuid.uuid4())
                node = LogicalNode(
                    id=out_id,
                    op_type="Constant",
                    domain="ai.onnx",
                    inputs=[],
                    outputs=[out_id],
                    attributes={"value": _extract_scalar_or_1d_attr(unwrapped)},
                    shape_metadata=shape_tup,
                )
                _tracer.add_node(node)
            else:
                flat_vals = _extract_flat_1d_list(unwrapped)
                flat_id = f"const_flat_{uuid.uuid4().hex[:8]}"
                sh_id = f"const_shape_{uuid.uuid4().hex[:8]}"
                out_id = str(uuid.uuid4())
                _tracer.add_node(
                    LogicalNode(
                        id=flat_id,
                        op_type="Constant",
                        domain="ai.onnx",
                        inputs=[],
                        outputs=[flat_id],
                        attributes={"value": flat_vals},
                        shape_metadata=(len(flat_vals),),
                    )
                )
                _tracer.add_node(
                    LogicalNode(
                        id=sh_id,
                        op_type="Constant",
                        domain="ai.onnx",
                        inputs=[],
                        outputs=[sh_id],
                        attributes={"value": builtins.list(shape_tup)},
                        shape_metadata=(len(shape_tup),),
                    )
                )
                _tracer.add_node(
                    LogicalNode(
                        id=out_id,
                        op_type="Reshape",
                        domain="ai.onnx",
                        inputs=[flat_id, sh_id],
                        outputs=[out_id],
                        attributes={},
                        shape_metadata=shape_tup,
                    )
                )

            _tracer.constant_cache[id(unwrapped.data)] = out_id
            if traced_map is not None:
                traced_map[graph_id] = out_id
            pt = ProxyTensor(
                id=out_id,
                shape=shape_tup,
                dtype=unwrapped.dtype.value,
            )
            return ml_switcheroo_compiler.Tensor(
                data=pt,
                config=TensorConfig(
                    shape=unwrapped.shape,
                    dtype=unwrapped.dtype,
                    device=unwrapped.device,
                ),
            )
        return unwrapped

    if isinstance(unwrapped, ProxyTensor):
        try:
            dt = (
                to_dtype(unwrapped.dtype).as_compiler_dtype
                if unwrapped.dtype
                else _compiler_config.default_float_dtype
            )
        except TypeError:
            dt = _compiler_config.default_float_dtype
        return ml_switcheroo_compiler.Tensor(
            data=unwrapped,
            config=TensorConfig(
                shape=unwrapped.shape,
                dtype=dt,
                device=_compiler_config.default_device,
            ),
        )

    dt_opt = to_dtype(dtype).as_compiler_dtype if dtype is not None else None
    if isinstance(unwrapped, ArrayLikeProtocol):
        cand_arr = ensure_tensor(_msc_ops.asarray(unwrapped, dtype=dt_opt))
        if cand_arr.shape != unwrapped.shape:
            return _to_tensor(unwrapped.tolist(), dtype=dtype)
        return _to_tensor(cand_arr, dtype=dtype)
    if isinstance(unwrapped, NumpyConvertibleProtocol):
        np_out = unwrapped.numpy()
        if isinstance(np_out, ml_switcheroo_compiler.Tensor):
            return _to_tensor(np_out, dtype=dtype)
        if isinstance(np_out, ArrayLikeProtocol):
            cand_np = ensure_tensor(_msc_ops.asarray(np_out, dtype=dt_opt))
            if cand_np.shape != np_out.shape:
                return _to_tensor(np_out.tolist(), dtype=dtype)
            return _to_tensor(cand_np, dtype=dtype)
        if isinstance(np_out, (int, float, builtins.bool, complex, str, bytes, Sequence)):
            return _to_tensor(as_operand(np_out), dtype=dtype)
    if isinstance(unwrapped, ValuesHolderProtocol):
        return _to_tensor(unwrapped.values, dtype=dtype)
    if isinstance(unwrapped, RaggedTensorProtocol):
        return _to_tensor(unwrapped.flat_values, dtype=dtype)
    if isinstance(unwrapped, (int, float, builtins.bool, complex, str, bytes)):
        return _to_tensor(ensure_tensor(_msc_ops.array(unwrapped, dtype=dt_opt)), dtype=dtype)
    if isinstance(unwrapped, Sequence):
        if _tracer.is_tracing and len(unwrapped) > 0 and _contains_traced_leaf(unwrapped):
            expanded_items = [
                _to_tensor(_ops.expand_dims(_to_tensor(item, dtype=dtype), axis=0))
                for item in unwrapped
            ]
            return ensure_tensor(_ops.concatenate(expanded_items, axis=0))
        prev_tracing = _tracer.is_tracing
        _tracer.is_tracing = False
        prev_eager = _compiler_config.eager_mode
        _compiler_config.eager_mode = True
        try:
            raw_nested = _unwrap_nested_operand(unwrapped)
            concrete_arr = ensure_tensor(_msc_ops.array(raw_nested, dtype=dt_opt))
        finally:
            _compiler_config.eager_mode = prev_eager
            _tracer.is_tracing = prev_tracing
        return _to_tensor(concrete_arr, dtype=dtype)
    return _to_tensor(ensure_tensor(_msc_ops.array(0.0, dtype=dt_opt)), dtype=dtype)


def _wrap(
    x: Tensor | TensorOperand,
) -> Tensor | builtins.tuple[Tensor, ...] | builtins.list[Tensor]:
    """Wrap a compiler tensor or sequence of compiler tensors into `Tensor`s.

    Args:
        x: Input compiler tensor, `Tensor`, tuple, or list.

    Returns:
        Tensor | tuple[Tensor, ...] | list[Tensor]: Wrapped tensor(s).
    """
    if isinstance(x, Tensor):
        return x
    if isinstance(x, builtins.tuple):
        return builtins.tuple(_wrap_tensor(i) for i in x)
    if isinstance(x, builtins.list):
        return [_wrap_tensor(i) for i in x]
    return Tensor(x)


def _wrap_tensor(x: Tensor | TensorOperand) -> Tensor:
    """Wrap `x` and guarantee a single `Tensor` return value.

    Args:
        x: Input value or compiler tensor.

    Returns:
        Tensor: Wrapped `Tensor` instance.
    """
    return x if isinstance(x, Tensor) else Tensor(x)


def _wrap_bool_tensor(x: Tensor | TensorOperand) -> Tensor:
    """Wrap `x` as a `Tensor` and force boolean `TensorConfig`/`ProxyTensor` metadata when traced.

    Args:
        x: Input comparison or logical result.

    Returns:
        Tensor: Wrapped boolean `Tensor` instance.
    """
    out = _wrap_tensor(x)
    if out._tensor is not None and isinstance(out._tensor.data, ProxyTensor):
        pt = out._tensor.data
        out._tensor = ml_switcheroo_compiler.Tensor(
            data=ProxyTensor(id=pt.id, shape=pt.shape, dtype=_MscDType.Bool),
            config=TensorConfig(
                shape=out._tensor.shape,
                dtype=_MscDType.Bool,
                device=out._tensor.device,
            ),
        )
    return out


def _is_bool_tensor(val: Tensor | None) -> TypeGuard[builtins.bool]:
    """Narrow a boolean `Tensor` comparison result for `object.__eq__` compatibility.

    Args:
        val: Optional boolean `Tensor` returned by an equality or inequality operation.

    Returns:
        bool: `True` when `val` is a `Tensor` instance, `False` when `None`.
    """
    return isinstance(val, Tensor)


def _is_numpy_result(
    val: OpValue,
) -> TypeGuard[float | int | builtins.bool | complex | builtins.list[float]]:
    """Narrow an eager tensor data buffer for `Tensor.numpy()`.

    Args:
        val: Underlying eager tensor data.

    Returns:
        bool: `True` for materialized eager data or `None`, `False` when symbolic.
    """
    return isinstance(val, (int, float, builtins.bool, complex, ArrayLikeProtocol)) or val is None


class _TensorRef:
    """Hashable object-identity reference to a `Tensor` or `Variable` (`tf.Tensor.ref()`)."""

    def __init__(self, tensor: Tensor) -> None:
        """Initialize a `_TensorRef` wrapping `tensor`.

        Args:
            tensor: Target `Tensor` or `Variable`.
        """
        self._tensor = tensor

    def deref(self) -> Tensor:
        """Dereference and return the underlying `Tensor`.

        Returns:
            Tensor: Referenced tensor instance.
        """
        return self._tensor

    def __hash__(self) -> int:
        """Return object-identity hash of the underlying `Tensor`.

        Returns:
            int: Identity hash value.
        """
        return id(self._tensor)

    def __eq__(self, other: _EqT) -> builtins.bool:
        """Compare identity equality with another `_TensorRef`.

        Args:
            other: Candidate `_TensorRef` to compare.

        Returns:
            bool: `True` when `other` references the exact same `Tensor` object.
        """
        return isinstance(other, _TensorRef) and self._tensor is other._tensor


class Tensor:
    """Dual-state Tensor primitive supporting both eager and traced execution."""

    def __init__(
        self,
        value: Tensor | TensorOperand = None,
        dtype: DTypeLike | TensorOperand = None,
        _traced_node: LogicalNode | None = None,
    ) -> None:
        """Initialize a `Tensor`.

        Args:
            value: Initial value, array, or tensor.
            dtype: Optional target data type.
            _traced_node: Optional traced IR `LogicalNode`.
        """
        self._traced_node_ids: dict[int, str] = {}
        self._origin_graph: LogicalGraph | None = _tracer.active_graph
        self._tensor: ml_switcheroo_compiler.Tensor | None
        if _traced_node is not None:
            pt = ProxyTensor(id=_traced_node.id, shape=())
            self._tensor = ml_switcheroo_compiler.Tensor(
                data=pt,
                config=TensorConfig(
                    shape=(),
                    dtype=_compiler_config.default_float_dtype,
                    device=_compiler_config.default_device,
                ),
            )
        elif isinstance(value, Tensor):
            self._tensor = _to_tensor(value, dtype=dtype) if dtype is not None else value._tensor
        elif value is None:
            self._tensor = None
        else:
            self._tensor = _to_tensor(value, dtype=dtype)

    @property
    def shape(self) -> IntTuple:
        """Return the shape tuple of the tensor.

        Returns:
            tuple[int, ...]: Tensor dimensions.
        """
        return _int_shape(self._tensor) if self._tensor is not None else ()

    @property
    def data(self) -> OpValue:
        """Return the underlying compiler tensor or raw data payload.

        Returns:
            OpValue: Underlying compiler tensor or None if uninitialized.
        """
        return self._tensor if self._tensor is not None else None

    @property
    def ndim(self) -> int:
        """Return the rank (number of dimensions) of the tensor.

        Returns:
            int: Number of dimensions.
        """
        return len(self.shape)

    @property
    def size(self) -> int:
        """Return the total number of elements in the tensor.

        Returns:
            int: Product of dimensions (`0` if uninitialized).
        """
        if self._tensor is None:
            return 0
        return math.prod(self.shape) if self.shape else 1

    @property
    def device(self) -> str:
        """Return the canonical placement device string for the tensor.

        Returns:
            str: Device placement string (e.g., `'/job:localhost/replica:0/task:0/device:CPU:0'`).
        """
        raw_dev = str(self._tensor.device) if self._tensor is not None else "cpu"
        return f"/job:localhost/replica:0/task:0/device:{raw_dev.upper()}:0"

    @property
    def backing_device(self) -> str:
        """Return the physical backing device string for the tensor.

        Returns:
            str: Backing device string.
        """
        return self.device

    @property
    def dtype(self) -> _dtypes.DType:
        """Return the `DType` of the tensor.

        Returns:
            _dtypes.DType: Tensor data type (defaults to `float32` when uninitialized).
        """
        return to_dtype(self._tensor.dtype.value) if self._tensor is not None else _dtypes.float32

    def consumers(self) -> list[LogicalNode]:
        """Return traced IR `LogicalNode`s that consume this tensor in the active graph.

        Returns:
            list[LogicalNode]: Consuming IR nodes in the active graph.
        """
        graph = _tracer.active_graph
        if graph is None or self._tensor is None:
            return []
        node_id = (
            self._tensor.data.id
            if isinstance(self._tensor.data, ProxyTensor)
            else self._traced_node_ids.get(id(graph))
        )
        return [n for n in graph.nodes.values() if node_id is not None and node_id in n.inputs]

    def ref(self) -> _TensorRef:
        """Return a hashable `_TensorRef` to this tensor for use in sets/dicts.

        Returns:
            _TensorRef: Hashable reference wrapper.
        """
        return _TensorRef(self)

    def experimental_ref(self) -> _TensorRef:
        """Return a hashable `_TensorRef` to this tensor (experimental alias for `ref()`).

        Returns:
            _TensorRef: Hashable reference wrapper.
        """
        return _TensorRef(self)

    def get_shape(self) -> IntTuple:
        """Return the static shape tuple of this tensor.

        Returns:
            tuple[int, ...]: Tensor dimensions.
        """
        return self.shape

    def set_shape(self, shape: IntTuple | Sequence[int | None] | None) -> None:
        """Update the static shape metadata of this tensor.

        Args:
            shape: Target shape tuple or sequence of dimensions, or `None`.
        """
        if shape is not None and self._tensor is not None:
            resolved = builtins.tuple(int(d) if d is not None else 0 for d in shape)
            self._tensor = ml_switcheroo_compiler.Tensor(
                data=self._tensor.data,
                config=TensorConfig(
                    shape=resolved,
                    dtype=self._tensor.dtype,
                    device=self._tensor.device,
                ),
            )

    def eval(
        self,
        feed_dict: TensorOperand = None,
        session: TensorOperand = None,
    ) -> float | int | builtins.bool | complex | builtins.list[float]:
        """Evaluate this tensor and return its materialized value.

        Args:
            feed_dict: Optional dictionary mapping tensors to feed values.
            session: Optional session in which to evaluate the tensor.

        Returns:
            float | int | bool | complex | list[float]: Materialized tensor value.
        """
        del feed_dict, session
        return self.numpy()

    def __call__(self) -> Tensor:
        """Return `self` when invoked as a callable value accessor.

        Returns:
            Tensor: Self tensor instance.
        """
        return self

    def numpy(
        self,
    ) -> float | int | builtins.bool | complex | builtins.list[float]:
        """Convert the tensor to a NumPy array or Python constant value.

        Returns:
            float | int | bool | complex | list[float]: Materialized array or constant value.

        Raises:
            ValueError: If called on an uninitialized or unmaterialized symbolic traced tensor.
        """
        if self._tensor is not None and isinstance(self._tensor.data, ProxyTensor):
            current_graph = _tracer.active_graph or self._origin_graph
            has_resolved = False
            resolved_val: OpValue = None
            if current_graph is not None and self._tensor.data.id in current_graph.nodes:
                node = current_graph.nodes[self._tensor.data.id]
                if node.op_type == "Constant":
                    resolved_val = node.attributes.get("value")
                    has_resolved = True
                elif node.inputs:
                    prev_outputs = builtins.list(current_graph.outputs)
                    prev_tracing = _tracer.is_tracing
                    _tracer.is_tracing = False
                    current_graph.outputs = [self._tensor.data.id]
                    try:
                        feeds = _GRAPH_INPUT_FEEDS.get(id(current_graph), {})
                        evaluated = evaluate_graph(
                            current_graph, feeds, backend=_TfGraphEvalBackend
                        )
                    finally:
                        current_graph.outputs = prev_outputs
                        _tracer.is_tracing = prev_tracing
                    resolved_val = evaluated[self._tensor.data.id]
                    has_resolved = True
            if has_resolved and _is_numpy_result(resolved_val):
                return resolved_val
            raise ValueError("Cannot call array conversion on a traced tensor")
        data: OpValue = self._tensor.data if self._tensor is not None else None
        return data if _is_numpy_result(data) else 0.0

    def tolist(self) -> NestedTensorData:
        """Convert the tensor contents into nested Python lists or a Python scalar.

        Returns:
            NestedTensorData: Nested Python list or scalar representation.
        """
        arr = self.numpy()
        if isinstance(arr, ArrayLikeProtocol):
            return arr.tolist()
        return arr

    def __getitem__(self, idx: _SliceSpec) -> Tensor:
        """Index or slice the tensor using integers, slices, `None`, `...`, or `Tensor` indices/masks.

        Args:
            idx: Index, slice, boolean mask `Tensor`, or tuple of slice items.

        Returns:
            Tensor: Sliced or indexed `Tensor`.
        """
        if isinstance(idx, Tensor) and idx.dtype == _dtypes.bool:
            if _tracer.is_tracing:
                nz_traced = dispatch_op("NonZero", _to_tensor(idx))
                coords_traced = _to_tensor(_ops.transpose(nz_traced, (1, 0)))
                return _wrap_tensor(dispatch_op("GatherND", _to_tensor(self), coords_traced))
            if self.ndim == 0:
                self_1d = _to_tensor(_ops.reshape(_to_tensor(self), (1,)))
                mask_1d = _to_tensor(_ops.reshape(_to_tensor(idx), (1,)))
                raw_nz0 = dispatch_multi_op("Nonzero", mask_1d)
                nz0 = raw_nz0[0] if isinstance(raw_nz0, builtins.tuple) else raw_nz0
                return _wrap_tensor(_ops.take(self_1d, nz0, axis=0))
            raw_nz = dispatch_multi_op("Nonzero", _to_tensor(idx))
            nz_cols = builtins.list(raw_nz) if isinstance(raw_nz, builtins.tuple) else [raw_nz]
            coords = _to_tensor(_ops.cast(_ops.stack(nz_cols, axis=-1), "int32"))
            trailing = self.shape[idx.ndim :]
            if len(coords.shape) > 0 and coords.shape[0] == 0:
                return _wrap_tensor(_ops.zeros((0, *trailing), dtype=self.dtype.value))
            return _wrap_tensor(as_operand(_msc_indexing.gather_nd(_to_tensor(self), coords)))

        items: builtins.tuple[_SliceItem, ...] = idx if isinstance(idx, builtins.tuple) else (idx,)
        if not _tracer.is_tracing and self.ndim == 0 and items == (0,):
            return self

        base = _to_tensor(self)
        raw_key: OpValue = (
            _to_tensor(idx)
            if isinstance(idx, Tensor)
            else (
                builtins.tuple(_to_tensor(it) if isinstance(it, Tensor) else it for it in idx)
                if isinstance(idx, builtins.tuple)
                else idx
            )
        )
        return _wrap_tensor(base[raw_key])

    def __iter__(self) -> Iterator[Tensor]:
        """Iterate over the first dimension of an eager tensor.

        Yields:
            Tensor: Sub-tensors along axis 0.

        Raises:
            TypeError: If called on a 0-D scalar tensor or a symbolic traced tensor.
        """
        if self._tensor is not None and isinstance(self._tensor.data, ProxyTensor):
            raise TypeError("Iterating over a symbolic `tf.Tensor` is not allowed.")
        n = len(self)
        for i in range(n):
            yield self[i]

    def __add__(self, other: Tensor | TensorOperand) -> Tensor:
        """Compute element-wise addition `self + other`.

        Args:
            other: Right-hand operand.

        Returns:
            Tensor: Sum tensor.
        """
        return _wrap_tensor(_ops.add(_to_tensor(self), _to_tensor(other)))

    def __sub__(self, other: Tensor | TensorOperand) -> Tensor:
        """Compute element-wise subtraction `self - other`.

        Args:
            other: Right-hand operand.

        Returns:
            Tensor: Difference tensor.
        """
        return _wrap_tensor(_ops.subtract(_to_tensor(self), _to_tensor(other)))

    def __mul__(self, other: Tensor | TensorOperand) -> Tensor:
        """Compute element-wise multiplication `self * other`.

        Args:
            other: Right-hand operand.

        Returns:
            Tensor: Product tensor.
        """
        return _wrap_tensor(_ops.multiply(_to_tensor(self), _to_tensor(other)))

    def __matmul__(self, other: Tensor | TensorOperand) -> Tensor:
        """Compute matrix multiplication `self @ other`.

        Args:
            other: Right-hand matrix/tensor operand.

        Returns:
            Tensor: Matrix product tensor.
        """
        return _wrap_tensor(_ops.matmul(_to_tensor(self), _to_tensor(other)))

    def __rmatmul__(self, other: Tensor | TensorOperand) -> Tensor:
        """Compute reflected matrix multiplication `other @ self`.

        Args:
            other: Left-hand matrix/tensor operand.

        Returns:
            Tensor: Matrix product tensor.
        """
        return _wrap_tensor(_ops.matmul(_to_tensor(other), _to_tensor(self)))

    def __truediv__(self, other: Tensor | TensorOperand) -> Tensor:
        """Compute element-wise true division `self / other`.

        Args:
            other: Right-hand operand.

        Returns:
            Tensor: Quotient tensor.
        """
        return _wrap_tensor(_ops.divide(_to_tensor(self), _to_tensor(other)))

    def __floordiv__(self, other: Tensor | TensorOperand) -> Tensor:
        """Compute element-wise floor division `self // other`.

        Args:
            other: Right-hand divisor operand.

        Returns:
            Tensor: Floor quotient tensor.
        """
        return _wrap_tensor(_ops.floor_divide(_to_tensor(self), _to_tensor(other)))

    def __rfloordiv__(self, other: Tensor | TensorOperand) -> Tensor:
        """Compute reflected element-wise floor division `other // self`.

        Args:
            other: Left-hand dividend operand.

        Returns:
            Tensor: Floor quotient tensor.
        """
        return _wrap_tensor(_ops.floor_divide(_to_tensor(other), _to_tensor(self)))

    def __mod__(self, other: Tensor | TensorOperand) -> Tensor:
        """Compute element-wise remainder `self % other`.

        Args:
            other: Right-hand divisor operand.

        Returns:
            Tensor: Remainder tensor.
        """
        return _wrap_tensor(_ops.mod(_to_tensor(self), _to_tensor(other)))

    def __rmod__(self, other: Tensor | TensorOperand) -> Tensor:
        """Compute reflected element-wise remainder `other % self`.

        Args:
            other: Left-hand dividend operand.

        Returns:
            Tensor: Remainder tensor.
        """
        return _wrap_tensor(_ops.mod(_to_tensor(other), _to_tensor(self)))

    def __neg__(self) -> Tensor:
        """Compute element-wise negation `-self`.

        Returns:
            Tensor: Negated tensor.
        """
        return _wrap_tensor(_ops.negative(_to_tensor(self)))

    def __pow__(self, other: Tensor | TensorOperand) -> Tensor:
        """Compute element-wise power `self ** other`.

        Args:
            other: Exponent operand.

        Returns:
            Tensor: Power tensor.
        """
        return _wrap_tensor(_ops.power(_to_tensor(self), _to_tensor(other)))

    def __rpow__(self, other: Tensor | TensorOperand) -> Tensor:
        """Compute reflected element-wise power `other ** self`.

        Args:
            other: Base operand.

        Returns:
            Tensor: Power tensor.
        """
        return _wrap_tensor(_ops.power(_to_tensor(other), _to_tensor(self)))

    def __and__(self, other: Tensor | TensorOperand) -> Tensor:
        """Compute element-wise bitwise/logical AND `self & other`.

        Args:
            other: Right-hand operand.

        Returns:
            Tensor: Bitwise/logical AND tensor.
        """
        if self.dtype == _dtypes.bool:
            return _wrap_bool_tensor(_ops.logical_and(_to_tensor(self), _to_tensor(other)))
        return _wrap_tensor(_msc_ops.bitwise_and(_to_tensor(self), _to_tensor(other)))

    def __rand__(self, other: Tensor | TensorOperand) -> Tensor:
        """Compute reflected element-wise bitwise/logical AND `other & self`.

        Args:
            other: Left-hand operand.

        Returns:
            Tensor: Bitwise/logical AND tensor.
        """
        if self.dtype == _dtypes.bool:
            return _wrap_bool_tensor(_ops.logical_and(_to_tensor(other), _to_tensor(self)))
        return _wrap_tensor(_msc_ops.bitwise_and(_to_tensor(other), _to_tensor(self)))

    def __or__(self, other: Tensor | TensorOperand) -> Tensor:
        """Compute element-wise bitwise/logical OR `self | other`.

        Args:
            other: Right-hand operand.

        Returns:
            Tensor: Bitwise/logical OR tensor.
        """
        if self.dtype == _dtypes.bool:
            return _wrap_bool_tensor(_ops.logical_or(_to_tensor(self), _to_tensor(other)))
        return _wrap_tensor(_msc_ops.bitwise_or(_to_tensor(self), _to_tensor(other)))

    def __ror__(self, other: Tensor | TensorOperand) -> Tensor:
        """Compute reflected element-wise bitwise/logical OR `other | self`.

        Args:
            other: Left-hand operand.

        Returns:
            Tensor: Bitwise/logical OR tensor.
        """
        if self.dtype == _dtypes.bool:
            return _wrap_bool_tensor(_ops.logical_or(_to_tensor(other), _to_tensor(self)))
        return _wrap_tensor(_msc_ops.bitwise_or(_to_tensor(other), _to_tensor(self)))

    def __xor__(self, other: Tensor | TensorOperand) -> Tensor:
        """Compute element-wise bitwise/logical XOR `self ^ other`.

        Args:
            other: Right-hand operand.

        Returns:
            Tensor: Bitwise/logical XOR tensor.
        """
        if self.dtype == _dtypes.bool:
            return _wrap_bool_tensor(_ops.logical_xor(_to_tensor(self), _to_tensor(other)))
        return _wrap_tensor(_msc_ops.bitwise_xor(_to_tensor(self), _to_tensor(other)))

    def __rxor__(self, other: Tensor | TensorOperand) -> Tensor:
        """Compute reflected element-wise bitwise/logical XOR `other ^ self`.

        Args:
            other: Left-hand operand.

        Returns:
            Tensor: Bitwise/logical XOR tensor.
        """
        if self.dtype == _dtypes.bool:
            return _wrap_bool_tensor(_ops.logical_xor(_to_tensor(other), _to_tensor(self)))
        return _wrap_tensor(_msc_ops.bitwise_xor(_to_tensor(other), _to_tensor(self)))

    def __invert__(self) -> Tensor:
        """Compute element-wise bitwise/logical inversion `~self`.

        Returns:
            Tensor: Inverted tensor.
        """
        if self.dtype == _dtypes.bool:
            return _wrap_bool_tensor(_ops.logical_not(_to_tensor(self)))
        return _wrap_tensor(_msc_ops.bitwise_not(_to_tensor(self)))

    def __lshift__(self, other: Tensor | TensorOperand) -> Tensor:
        """Compute element-wise bitwise left shift `self << other`.

        Args:
            other: Shift count operand.

        Returns:
            Tensor: Left-shifted tensor.
        """
        return _wrap_tensor(_msc_ops.left_shift(_to_tensor(self), _to_tensor(other)))

    def __rlshift__(self, other: Tensor | TensorOperand) -> Tensor:
        """Compute reflected element-wise bitwise left shift `other << self`.

        Args:
            other: Left-hand value operand.

        Returns:
            Tensor: Left-shifted tensor.
        """
        return _wrap_tensor(_msc_ops.left_shift(_to_tensor(other), _to_tensor(self)))

    def __rshift__(self, other: Tensor | TensorOperand) -> Tensor:
        """Compute element-wise bitwise right shift `self >> other`.

        Args:
            other: Shift count operand.

        Returns:
            Tensor: Right-shifted tensor.
        """
        return _wrap_tensor(_msc_ops.right_shift(_to_tensor(self), _to_tensor(other)))

    def __rrshift__(self, other: Tensor | TensorOperand) -> Tensor:
        """Compute reflected element-wise bitwise right shift `other >> self`.

        Args:
            other: Left-hand value operand.

        Returns:
            Tensor: Right-shifted tensor.
        """
        return _wrap_tensor(_msc_ops.right_shift(_to_tensor(other), _to_tensor(self)))

    def __radd__(self, other: Tensor | TensorOperand) -> Tensor:
        """Compute reflected element-wise addition `other + self`.

        Args:
            other: Left-hand operand.

        Returns:
            Tensor: Sum tensor.
        """
        return _wrap_tensor(_ops.add(_to_tensor(other), _to_tensor(self)))

    def __rsub__(self, other: Tensor | TensorOperand) -> Tensor:
        """Compute reflected element-wise subtraction `other - self`.

        Args:
            other: Left-hand operand.

        Returns:
            Tensor: Difference tensor.
        """
        return _wrap_tensor(_ops.subtract(_to_tensor(other), _to_tensor(self)))

    def __rmul__(self, other: Tensor | TensorOperand) -> Tensor:
        """Compute reflected element-wise multiplication `other * self`.

        Args:
            other: Left-hand operand.

        Returns:
            Tensor: Product tensor.
        """
        return _wrap_tensor(_ops.multiply(_to_tensor(other), _to_tensor(self)))

    def __rtruediv__(self, other: Tensor | TensorOperand) -> Tensor:
        """Compute reflected element-wise true division `other / self`.

        Args:
            other: Left-hand operand.

        Returns:
            Tensor: Quotient tensor.
        """
        return _wrap_tensor(_ops.divide(_to_tensor(other), _to_tensor(self)))

    def __eq__(self, other: _EqT) -> builtins.bool:
        """Compute element-wise equality `self == other`.

        Args:
            other: Right-hand operand.

        Returns:
            bool: Boolean equality tensor.
        """
        candidate: Tensor | None = (
            None
            if (
                not isinstance(
                    other,
                    (
                        Tensor,
                        ml_switcheroo_compiler.Tensor,
                        ProxyTensor,
                        ArrayLikeProtocol,
                        int,
                        float,
                        builtins.bool,
                        complex,
                        str,
                        bytes,
                        Sequence,
                    ),
                )
                and other is not None
            )
            else _wrap_bool_tensor(_ops.equal(_to_tensor(self), _to_tensor(other)))
        )
        if _is_bool_tensor(candidate):
            return candidate
        return False

    def __ne__(self, other: _EqT) -> builtins.bool:
        """Compute element-wise inequality `self != other`.

        Args:
            other: Right-hand operand.

        Returns:
            bool: Boolean inequality tensor.
        """
        candidate: Tensor | None = (
            None
            if (
                not isinstance(
                    other,
                    (
                        Tensor,
                        ml_switcheroo_compiler.Tensor,
                        ProxyTensor,
                        ArrayLikeProtocol,
                        int,
                        float,
                        builtins.bool,
                        complex,
                        str,
                        bytes,
                        Sequence,
                    ),
                )
                and other is not None
            )
            else _wrap_bool_tensor(_ops.not_equal(_to_tensor(self), _to_tensor(other)))
        )
        if _is_bool_tensor(candidate):
            return candidate
        return True

    def __lt__(self, other: Tensor | TensorOperand) -> Tensor:
        """Compute element-wise less-than `self < other`.

        Args:
            other: Right-hand operand.

        Returns:
            Tensor: Boolean comparison tensor.
        """
        return _wrap_bool_tensor(_ops.less(_to_tensor(self), _to_tensor(other)))

    def __le__(self, other: Tensor | TensorOperand) -> Tensor:
        """Compute element-wise less-than-or-equal `self <= other`.

        Args:
            other: Right-hand operand.

        Returns:
            Tensor: Boolean comparison tensor.
        """
        return _wrap_bool_tensor(_ops.less_equal(_to_tensor(self), _to_tensor(other)))

    def __gt__(self, other: Tensor | TensorOperand) -> Tensor:
        """Compute element-wise greater-than `self > other`.

        Args:
            other: Right-hand operand.

        Returns:
            Tensor: Boolean comparison tensor.
        """
        return _wrap_bool_tensor(_ops.greater(_to_tensor(self), _to_tensor(other)))

    def __ge__(self, other: Tensor | TensorOperand) -> Tensor:
        """Compute element-wise greater-than-or-equal `self >= other`.

        Args:
            other: Right-hand operand.

        Returns:
            Tensor: Boolean comparison tensor.
        """
        return _wrap_bool_tensor(_ops.greater_equal(_to_tensor(self), _to_tensor(other)))

    def __bool__(self) -> builtins.bool:
        """Convert a scalar eager tensor to a Python boolean.

        Returns:
            bool: Truth value of the scalar tensor.

        Raises:
            TypeError: If the tensor is a symbolic traced tensor.
            ValueError: If the tensor contains more than one element.
        """
        if self._tensor is not None and isinstance(self._tensor.data, ProxyTensor):
            raise TypeError(
                "Using a `tf.Tensor` as a Python `bool` is not allowed in Graph execution."
            )
        arr = self.numpy()
        if isinstance(arr, ArrayLikeProtocol) and arr.size == 1:
            return builtins.bool(arr.item())
        raise ValueError("The truth value of an array with more than one element is ambiguous.")

    __nonzero__ = __bool__

    def __len__(self) -> int:
        """Return the length of the first dimension of the tensor.

        Returns:
            int: First dimension size.

        Raises:
            TypeError: If called on a 0-D scalar tensor.
        """
        if len(self.shape) == 0:
            raise TypeError("Scalar tensor has no `len()`")
        return self.shape[0]


class _ValueDescriptor:
    """Descriptor exposing `Variable.value` as a callable `Variable` on both class and instances."""

    def __get__(
        self,
        instance: Variable | None,
        owner: type[Variable] | None = None,
    ) -> Variable:
        """Return a `Variable` sentinel on class access or `instance` on instance access.

        Args:
            instance: `Variable` instance, or `None` when accessed on `Variable`.
            owner: Owning `Variable` class.

        Returns:
            Variable: Bound `Variable` instance or class-level sentinel `Variable`.
        """
        del owner
        if instance is None:
            return Variable(0.0)
        return instance


class _ModuleTrackerProtocol:
    """Base protocol-compatible hook for registering created `Variable`s with an active `Module`."""

    def _register_variable(self, var: Variable) -> None:
        """Register a newly created `Variable` on the active `Module`.

        Args:
            var: Newly created `Variable` instance.
        """
        del var


_ACTIVE_MODULE_STACK: list[_ModuleTrackerProtocol] = []


class Variable(Tensor):
    """A mutable Tensor whose value can be updated via assign operations."""

    def __init__(
        self,
        initial_value: Tensor | TensorOperand,
        trainable: builtins.bool = True,
        name: str | None = None,
        dtype: DTypeLike | TensorOperand = None,
        synchronization: str = "AUTO",
        aggregation: str = "NONE",
        constraint: Callable[[Tensor], Tensor] | None = None,
        shape: ShapeLike = None,
    ) -> None:
        """Initialize a `Variable`.

        Args:
            initial_value: Initial value for the variable.
            trainable: Whether the variable is trainable.
            name: Optional name for the variable.
            dtype: Optional target data type.
            synchronization: Variable synchronization policy string.
            aggregation: Variable aggregation policy string.
            constraint: Optional projection function applied to variable values.
            shape: Optional explicit shape specification.
        """
        super().__init__(initial_value, dtype=dtype)
        if constraint is not None and self._tensor is not None:
            self._tensor = _to_tensor(constraint(Tensor(self._tensor)), dtype=self.dtype)
        self._trainable: builtins.bool = builtins.bool(trainable)
        self.name: str = name or "Variable:0"
        self._synchronization: str = str(synchronization)
        self._aggregation: str = str(aggregation)
        self._constraint: Callable[[Tensor], Tensor] | None = constraint
        self._explicit_shape: ShapeTuple | None = (
            ensure_shape_tuple(shape) if shape is not None else None
        )
        if _ACTIVE_MODULE_STACK:
            _ACTIVE_MODULE_STACK[-1]._register_variable(self)

    @property
    def trainable(self) -> builtins.bool:
        """Return whether this variable is trainable.

        Returns:
            bool: Trainable flag.
        """
        return self._trainable

    @trainable.setter
    def trainable(self, val: builtins.bool) -> None:
        """Set whether this variable is trainable.

        Args:
            val: New trainable boolean flag.
        """
        self._trainable = val

    @property
    def synchronization(self) -> str:
        """Return the variable synchronization policy.

        Returns:
            str: Synchronization policy string.
        """
        return self._synchronization

    @property
    def aggregation(self) -> str:
        """Return the variable aggregation policy.

        Returns:
            str: Aggregation policy string.
        """
        return self._aggregation

    @property
    def constraint(self) -> Callable[[Tensor], Tensor] | None:
        """Return the optional constraint projection function for this variable.

        Returns:
            Callable[[Tensor], Tensor] | None: Constraint callable or `None`.
        """
        return self._constraint

    value = _ValueDescriptor()

    def _rebind_tensor(self, new_tensor: ml_switcheroo_compiler.Tensor) -> None:
        """Rebind `self._tensor` directly without emitting traced state mutation nodes.

        Args:
            new_tensor: Replacement compiler `Tensor` (concrete or symbolic `ProxyTensor`).
        """
        self._tensor = new_tensor

    def _emit_traced_state_op(
        self,
        state_op: str,
        rhs_operand: Tensor | TensorOperand,
        graph: LogicalGraph,
    ) -> Tensor:
        """Emit a connected `ml.switcheroo.state` node (or pure functional update) during tracing.

        Args:
            state_op: Canonical state op (`'Assign'`, `'AssignAdd'`, or `'AssignSub'`).
            rhs_operand: Assigned value or delta operand.
            graph: Active traced `LogicalGraph`.

        Returns:
            Tensor: Symbolic `Tensor` representing the updated variable value.
        """
        cur_t = _to_tensor(self)
        rhs_t = _to_tensor(rhs_operand, dtype=self.dtype)
        if _PURE_FUNCTIONAL_TRACE_DEPTH > 0:
            if state_op == "AssignAdd":
                next_t = _to_tensor(_ops.add(cur_t, rhs_t), dtype=self.dtype)
            elif state_op == "AssignSub":
                next_t = _to_tensor(_ops.subtract(cur_t, rhs_t), dtype=self.dtype)
            else:
                next_t = rhs_t
            if self._constraint is not None:
                next_t = _to_tensor(self._constraint(_wrap_tensor(next_t)), dtype=self.dtype)
            self._rebind_tensor(next_t)
            next_nid = str(next_t.data.id) if isinstance(next_t.data, ProxyTensor) else ""
            self._traced_node_ids[id(graph)] = next_nid
            return _wrap_tensor(next_t)

        if self._constraint is not None:
            if state_op == "AssignAdd":
                constrained_in = _wrap_tensor(_ops.add(cur_t, rhs_t))
            elif state_op == "AssignSub":
                constrained_in = _wrap_tensor(_ops.subtract(cur_t, rhs_t))
            else:
                constrained_in = _wrap_tensor(rhs_t)
            rhs_t = _to_tensor(self._constraint(constrained_in), dtype=self.dtype)
            state_op = "Assign"

        var_nid = str(cur_t.data.id) if isinstance(cur_t.data, ProxyTensor) else ""
        val_nid = str(rhs_t.data.id) if isinstance(rhs_t.data, ProxyTensor) else ""
        nid = f"{state_op.lower()}_{uuid.uuid4().hex[:8]}"
        out_shape = self.shape
        _tracer.add_node(
            LogicalNode(
                id=nid,
                op_type=state_op,
                domain="ml.switcheroo.state",
                inputs=[var_nid, val_nid],
                outputs=[nid],
                attributes={"variable_name": self.name},
                shape_metadata=out_shape,
            )
        )
        self._traced_node_ids[id(graph)] = nid
        if _ACTIVE_FUNCTION_CAPTURES:
            _ACTIVE_FUNCTION_CAPTURES[-1][1][id(self)] = (self, nid)
        dt_comp = self.dtype.as_compiler_dtype
        proxy_t = ml_switcheroo_compiler.Tensor(
            data=ProxyTensor(id=nid, shape=out_shape, dtype=dt_comp.value),
            config=TensorConfig(
                shape=out_shape,
                dtype=dt_comp,
                device=_compiler_config.default_device,
            ),
        )
        return _wrap_tensor(proxy_t)

    def read_value(self) -> Tensor:
        """Return a `Tensor` snapshot of the current variable value.

        Returns:
            Tensor: Current variable value as a `Tensor`.
        """
        if _tracer.is_tracing and _tracer.active_graph is not None:
            return _wrap_tensor(_to_tensor(self))
        return Tensor(self._tensor)

    def initialized_value(self) -> Tensor:
        """Return the value of the initialized variable.

        Returns:
            Tensor: Current variable value as a `Tensor`.
        """
        return self.read_value()

    def load(
        self,
        value: Tensor | TensorOperand,
        session: TensorOperand = None,
    ) -> None:
        """Load a new value into this variable.

        Args:
            value: New value to load into the variable.
            session: Optional session parameter (ignored in eager execution).
        """
        del session
        self.assign(value)

    def count_up_to(self, limit: int) -> Tensor:
        """Increment this variable by `1` until it reaches `limit`.

        Args:
            limit: Exclusive upper bound for the counter variable.

        Returns:
            Tensor: Value of the variable prior to incrementing.

        Raises:
            IndexError: If the variable value has already reached `limit`.
        """
        cur = self.read_value()
        raw = cur.numpy()
        scalar = (
            int(float(str(raw.item())))
            if isinstance(raw, ArrayLikeProtocol)
            else int(float(str(raw)))
        )
        if scalar >= limit:
            raise IndexError(f"Variable count_up_to reached limit {limit}")
        self.assign_add(1)
        return cur

    def gather_nd(
        self,
        indices: Tensor | TensorOperand,
        name: str | None = None,
    ) -> Tensor:
        """Gather slices from this variable according to `indices`.

        Args:
            indices: Index tensor or sequence.
            name: Optional operation name.

        Returns:
            Tensor: Gathered tensor slices.
        """
        del name
        return self.sparse_read(indices)

    def to_proto(self, export_scope: str | None = None) -> dict[str, str]:
        """Convert this `Variable` to a serialized dictionary representation.

        Args:
            export_scope: Optional scope prefix to strip from the variable name.

        Returns:
            dict[str, str]: Dictionary containing `variable_name` and `export_scope`.
        """
        return {"variable_name": self.name, "export_scope": export_scope or ""}

    @classmethod
    def from_proto(
        cls,
        variable_def: TensorOperand,
        import_scope: str | None = None,
    ) -> Variable:
        """Construct a `Variable` from a `variable_def` representation.

        Args:
            variable_def: Serialized variable definition or initial value.
            import_scope: Optional scope prefix to prepend to the variable name.

        Returns:
            Variable: Reconstructed `Variable` instance.
        """
        scope_prefix = f"{import_scope}/" if import_scope else ""
        init_val: TensorOperand = 0.0 if isinstance(variable_def, (str, dict)) else variable_def
        return cls(init_val, name=f"{scope_prefix}Variable:0")

    def assign(
        self,
        value: Tensor | TensorOperand,
        use_locking: builtins.bool = False,
        name: str | None = None,
        read_value: builtins.bool = True,
    ) -> Variable | Tensor:
        """Assign a new value to this variable.

        Args:
            value: New value to assign.
            use_locking: If `True`, use locking during assignment.
            name: Optional name for the operation.
            read_value: If `True`, return updated `Variable`; else return a `Tensor` snapshot.

        Returns:
            Variable | Tensor: Updated variable (`self`) or `Tensor` snapshot.
        """
        del use_locking, name
        if _tracer.is_tracing and _tracer.active_graph is not None:
            snap = self._emit_traced_state_op("Assign", value, _tracer.active_graph)
            return self if read_value else snap
        target_val: Tensor | TensorOperand = (
            self._constraint(_wrap_tensor(value)) if self._constraint is not None else value
        )
        self._rebind_tensor(_to_tensor(target_val, dtype=self.dtype))
        return self if read_value else Tensor(self._tensor)

    def assign_add(
        self,
        delta: Tensor | TensorOperand,
        use_locking: builtins.bool = False,
        name: str | None = None,
        read_value: builtins.bool = True,
    ) -> Variable | Tensor:
        """Add `delta` to this variable in-place.

        Args:
            delta: Tensor or scalar delta to add.
            use_locking: If `True`, use locking during update.
            name: Optional name for the operation.
            read_value: If `True`, return updated `Variable`; else return a `Tensor` snapshot.

        Returns:
            Variable | Tensor: Updated variable (`self`) or `Tensor` snapshot.
        """
        del use_locking, name
        if _tracer.is_tracing and _tracer.active_graph is not None:
            snap = self._emit_traced_state_op("AssignAdd", delta, _tracer.active_graph)
            return self if read_value else snap
        added = ensure_tensor(_msc_ops.add(_to_tensor(self), _to_tensor(delta, dtype=self.dtype)))
        final_t = (
            _to_tensor(self._constraint(_wrap_tensor(added)), dtype=self.dtype)
            if self._constraint is not None
            else added
        )
        self._rebind_tensor(final_t)
        return self if read_value else Tensor(self._tensor)

    def assign_sub(
        self,
        delta: Tensor | TensorOperand,
        use_locking: builtins.bool = False,
        name: str | None = None,
        read_value: builtins.bool = True,
    ) -> Variable | Tensor:
        """Subtract `delta` from this variable in-place.

        Args:
            delta: Tensor or scalar delta to subtract.
            use_locking: If `True`, use locking during update.
            name: Optional name for the operation.
            read_value: If `True`, return updated `Variable`; else return a `Tensor` snapshot.

        Returns:
            Variable | Tensor: Updated variable (`self`) or `Tensor` snapshot.
        """
        del use_locking, name
        if _tracer.is_tracing and _tracer.active_graph is not None:
            snap = self._emit_traced_state_op("AssignSub", delta, _tracer.active_graph)
            return self if read_value else snap
        subbed = ensure_tensor(
            _msc_ops.subtract(_to_tensor(self), _to_tensor(delta, dtype=self.dtype))
        )
        final_t = (
            _to_tensor(self._constraint(_wrap_tensor(subbed)), dtype=self.dtype)
            if self._constraint is not None
            else subbed
        )
        self._rebind_tensor(final_t)
        return self if read_value else Tensor(self._tensor)

    def _scatter_op(
        self,
        indices: Tensor | TensorOperand,
        updates: Tensor | TensorOperand,
        mode: str,
    ) -> Variable:
        """Apply in-place scatter operation (`mode`) to this variable via compiler scatter ops.

        Args:
            indices: Indices tensor or sequence.
            updates: Updates tensor or sequence.
            mode: Scatter mode (`'update'`, `'add'`, or `'sub'`).

        Returns:
            Variable: Updated variable (`self`).
        """
        base_t = _to_tensor(self)
        raw_idx = _to_tensor(indices, dtype=_dtypes.int32)
        raw_upd = _to_tensor(updates, dtype=self.dtype)
        idx_shape = _int_shape(raw_idx)
        upd_shape = _int_shape(raw_upd)
        base_shape = _int_shape(base_t)
        if len(idx_shape) == 0:
            idx_t = _to_tensor(_ops.reshape(raw_idx, (1, 1)))
            upd_t = _to_tensor(_ops.reshape(raw_upd, (1, *upd_shape)))
        elif len(idx_shape) == 1 and len(upd_shape) == 1 + max(0, len(base_shape) - 1):
            idx_t = _to_tensor(_ops.reshape(raw_idx, (idx_shape[0], 1)))
            upd_t = raw_upd
        else:
            idx_t = raw_idx
            upd_t = raw_upd

        if mode == "add":
            scattered_t = ensure_tensor(_msc_scatter.tensor_scatter_add(base_t, idx_t, upd_t))
        elif mode == "sub":
            neg_upd = ensure_tensor(_msc_ops.negative(upd_t))
            scattered_t = ensure_tensor(_msc_scatter.tensor_scatter_add(base_t, idx_t, neg_upd))
        else:
            scattered_t = ensure_tensor(_msc_scatter.tensor_scatter_update(base_t, idx_t, upd_t))

        if _tracer.is_tracing and _tracer.active_graph is not None:
            self._emit_traced_state_op("Assign", scattered_t, _tracer.active_graph)
        else:
            self._rebind_tensor(scattered_t)
        return self

    def scatter_nd_update(
        self,
        indices: Tensor | TensorOperand,
        updates: Tensor | TensorOperand,
        name: str | None = None,
    ) -> Variable:
        """Apply sparse updates to individual values or slices in this variable.

        Args:
            indices: Index tensor or sequence.
            updates: Replacement values tensor or sequence.
            name: Optional operation name.

        Returns:
            Variable: Updated variable (`self`).
        """
        del name
        return self._scatter_op(indices, updates, mode="update")

    def scatter_nd_add(
        self,
        indices: Tensor | TensorOperand,
        updates: Tensor | TensorOperand,
        name: str | None = None,
    ) -> Variable:
        """Apply sparse addition to individual values or slices in this variable.

        Args:
            indices: Index tensor or sequence.
            updates: Delta values tensor or sequence to add.
            name: Optional operation name.

        Returns:
            Variable: Updated variable (`self`).
        """
        del name
        return self._scatter_op(indices, updates, mode="add")

    def scatter_nd_sub(
        self,
        indices: Tensor | TensorOperand,
        updates: Tensor | TensorOperand,
        name: str | None = None,
    ) -> Variable:
        """Apply sparse subtraction to individual values or slices in this variable.

        Args:
            indices: Index tensor or sequence.
            updates: Delta values tensor or sequence to subtract.
            name: Optional operation name.

        Returns:
            Variable: Updated variable (`self`).
        """
        del name
        return self._scatter_op(indices, updates, mode="sub")

    def batch_scatter_update(
        self,
        sparse_delta: Tensor | TensorOperand,
        use_locking: builtins.bool = False,
        name: str | None = None,
    ) -> Variable:
        """Assign `IndexedSlices` or tensor updates to this variable.

        Args:
            sparse_delta: Update tensor or sequence.
            use_locking: Whether to lock during assignment.
            name: Optional operation name.

        Returns:
            Variable: Updated variable (`self`).
        """
        del use_locking, name
        self._tensor = _to_tensor(sparse_delta, dtype=self.dtype)
        return self

    def scatter_update(
        self,
        sparse_delta: Tensor | TensorOperand,
        use_locking: builtins.bool = False,
        name: str | None = None,
    ) -> Variable:
        """Assign sparse delta updates to this variable.

        Args:
            sparse_delta: Sparse delta or tensor value to assign.
            use_locking: If `True`, use locking during the operation.
            name: Optional operation name.

        Returns:
            Variable: Updated variable (`self`).
        """
        del use_locking, name
        self._tensor = _to_tensor(sparse_delta, dtype=self.dtype)
        return self

    def scatter_add(
        self,
        sparse_delta: Tensor | TensorOperand,
        use_locking: builtins.bool = False,
        name: str | None = None,
    ) -> Variable:
        """Add sparse delta updates to this variable.

        Args:
            sparse_delta: Sparse delta or tensor value to add.
            use_locking: If `True`, use locking during the operation.
            name: Optional operation name.

        Returns:
            Variable: Updated variable (`self`).
        """
        del use_locking, name
        self._tensor = _msc_ops.add(_to_tensor(self), _to_tensor(sparse_delta))
        return self

    def scatter_sub(
        self,
        sparse_delta: Tensor | TensorOperand,
        use_locking: builtins.bool = False,
        name: str | None = None,
    ) -> Variable:
        """Subtract sparse delta updates from this variable.

        Args:
            sparse_delta: Sparse delta or tensor value to subtract.
            use_locking: If `True`, use locking during the operation.
            name: Optional operation name.

        Returns:
            Variable: Updated variable (`self`).
        """
        del use_locking, name
        self._tensor = _msc_ops.subtract(_to_tensor(self), _to_tensor(sparse_delta))
        return self

    def scatter_mul(
        self,
        sparse_delta: Tensor | TensorOperand,
        use_locking: builtins.bool = False,
        name: str | None = None,
    ) -> Variable:
        """Multiply this variable by sparse delta updates.

        Args:
            sparse_delta: Sparse delta or tensor value to multiply by.
            use_locking: If `True`, use locking during the operation.
            name: Optional operation name.

        Returns:
            Variable: Updated variable (`self`).
        """
        del use_locking, name
        self._tensor = _msc_ops.multiply(_to_tensor(self), _to_tensor(sparse_delta))
        return self

    def scatter_div(
        self,
        sparse_delta: Tensor | TensorOperand,
        use_locking: builtins.bool = False,
        name: str | None = None,
    ) -> Variable:
        """Divide this variable by sparse delta updates.

        Args:
            sparse_delta: Sparse delta or tensor divisor.
            use_locking: If `True`, use locking during the operation.
            name: Optional operation name.

        Returns:
            Variable: Updated variable (`self`).
        """
        del use_locking, name
        self._tensor = _msc_ops.divide(_to_tensor(self), _to_tensor(sparse_delta))
        return self

    def scatter_max(
        self,
        sparse_delta: Tensor | TensorOperand,
        use_locking: builtins.bool = False,
        name: str | None = None,
    ) -> Variable:
        """Update this variable with the element-wise maximum of `sparse_delta`.

        Args:
            sparse_delta: Sparse delta or tensor value.
            use_locking: If `True`, use locking during the operation.
            name: Optional operation name.

        Returns:
            Variable: Updated variable (`self`).
        """
        del use_locking, name
        self._tensor = _msc_ops.maximum(_to_tensor(self), _to_tensor(sparse_delta))
        return self

    def scatter_min(
        self,
        sparse_delta: Tensor | TensorOperand,
        use_locking: builtins.bool = False,
        name: str | None = None,
    ) -> Variable:
        """Update this variable with the element-wise minimum of `sparse_delta`.

        Args:
            sparse_delta: Sparse delta or tensor value.
            use_locking: If `True`, use locking during the operation.
            name: Optional operation name.

        Returns:
            Variable: Updated variable (`self`).
        """
        del use_locking, name
        self._tensor = _msc_ops.minimum(_to_tensor(self), _to_tensor(sparse_delta))
        return self

    def sparse_read(
        self,
        indices: Tensor | TensorOperand,
        name: str | None = None,
    ) -> Tensor:
        """Gather slices from this variable along axis 0 according to `indices`.

        Args:
            indices: Index integer or sequence of indices.
            name: Optional operation name.

        Returns:
            Tensor: Gathered tensor slices.
        """
        del name
        return _wrap_tensor(_ops.take(_to_tensor(self), _to_tensor(indices), axis=0))


class _TracingContext:
    """Context manager tracking active graph tracing state synchronized with `_tracer`."""

    _current_context: _TracingContext | None = None

    def __init__(self) -> None:
        """Initialize a `_TracingContext` instance."""
        self.active: builtins.bool = _tracer.is_tracing

    @classmethod
    def enter(cls) -> _TracingContext:
        """Enter a new `_TracingContext` and set it as current.

        Returns:
            _TracingContext: Activated tracing context.
        """
        ctx = cls()
        ctx.active = True
        cls._current_context = ctx
        return ctx

    @classmethod
    def exit(cls) -> None:
        """Exit the current `_TracingContext` and clear `_current_context`."""
        cls._current_context = None

    @classmethod
    def get(cls) -> _TracingContext | None:
        """Return the currently active `_TracingContext`, if any.

        Returns:
            _TracingContext | None: Current context or None.
        """
        return cls._current_context


def tf_to_keras_tensor(
    x: Tensor | TensorOperand,
    dtype: DTypeLike | TensorOperand = None,
) -> KerasTensor:
    """Convert a `zero_tensorflow.Tensor` or operand into a backed `zero_keras.KerasTensor`.

    Args:
        x: Input `Tensor`, `Variable`, or tensor-compatible operand.
        dtype: Optional target data type override.

    Returns:
        KerasTensor: Concrete `KerasTensor` carrying the underlying compiler `Tensor`.
    """
    msc_t = _to_tensor(x, dtype=dtype)
    dt_name = to_dtype(msc_t.dtype.value).name
    return KerasTensor(shape=msc_t.shape, dtype=dt_name, data=msc_t)


def keras_to_tf_tensor(
    kt: KerasTensor | KerasVariable | Tensor | TensorOperand,
    dtype: DTypeLike | TensorOperand = None,
) -> Tensor:
    """Convert a `zero_keras` tensor or variable into a `zero_tensorflow.Tensor`.

    Args:
        kt: Input `KerasTensor`, `zero_keras.Variable`, or tensor-compatible value.
        dtype: Optional target data type override.

    Returns:
        Tensor: Wrapped `zero_tensorflow.Tensor`.
    """
    if isinstance(kt, Tensor) and dtype is None:
        return kt
    return _wrap_tensor(_to_tensor(kt, dtype=dtype))


def wrap_keras_output(
    out: KerasTensor | KerasVariable | Tensor | TensorOperand,
) -> Tensor:
    """Wrap the output of a `zero_keras.ops` or `zero_keras.activations` call as `Tensor`.

    Args:
        out: Output value returned by a `zero_keras` operation.

    Returns:
        Tensor: Wrapped `zero_tensorflow.Tensor`.
    """
    return keras_to_tf_tensor(out)


__all__ = [
    "Tensor",
    "Variable",
    "_ACTIVE_FUNCTION_CAPTURES",
    "_ACTIVE_MODULE_STACK",
    "_GRAPH_INPUT_FEEDS",
    "_ModuleTrackerProtocol",
    "_TensorRef",
    "_TracingContext",
    "_extract_constant_value",
    "_int_shape",
    "_to_attribute_value",
    "_to_tensor",
    "_wrap",
    "_wrap_tensor",
    "enter_pure_functional_trace",
    "exit_pure_functional_trace",
    "keras_to_tf_tensor",
    "tf_to_keras_tensor",
    "to_dtype",
    "wrap_keras_output",
]
