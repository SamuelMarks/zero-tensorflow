"""Automatic differentiation (`GradientTape`, `function`, `hessians`, `custom_gradient`, `stop_gradient`)."""

from __future__ import annotations

import builtins
import copy
import functools
import inspect
import itertools
import math
import operator
import uuid
from collections.abc import Callable, Mapping, Sequence
from types import TracebackType
from typing import Generic, ParamSpec, TypeAlias, TypeVar, overload

from zero_tensorflow._typing import (
    ArrayLikeProtocol,
    CallableOperandProtocol,
    GradFnProtocol,
    TensorOperand,
    TensorSpecProtocol,
    as_operand,
    runtime_type_name,
)
from zero_tensorflow.core_tensor import (
    _ACTIVE_FUNCTION_CAPTURES,
    _GRAPH_INPUT_FEEDS,
    _VALID_IR_DTYPES,
    Tensor,
    Variable,
    _extract_constant_value,
    _extract_flat_1d_list,
    _TfGraphEvalBackend,
    _to_tensor,
    _wrap_tensor,
    to_dtype,
)
from zero_tensorflow.errors_adt import ConfigurationFault, ZeroTensorFlowError
from zero_tensorflow.spec_types import Graph, TensorSpec

import ml_switcheroo_compiler
import ml_switcheroo_compiler.ops as _ops
import ml_switcheroo_compiler.ops.random_stateless as _random_stateless
from ml_switcheroo_compiler.core.config import EagerMode
from ml_switcheroo_compiler.core.config import config as _compiler_config
from ml_switcheroo_compiler.core.shape import OpValue
from ml_switcheroo_compiler.core.tensor import TensorConfig
from ml_switcheroo_compiler.interpreter.evaluator import InterpreterValue, evaluate_graph
from ml_switcheroo_compiler.ir.core import ensure_attrs
from ml_switcheroo_compiler.ops.configs import ConvConfig
from ml_switcheroo_compiler.tracing import ProxyTensor, TracerSession, TracerTape
from ml_switcheroo_compiler.tracing.state import global_tracing_state as _tracer
from ml_switcheroo_compiler.transforms import (
    PassManager,
    common_subexpression_elimination_pass,
    constant_folding_pass,
    dead_code_elimination_pass,
)
from ml_switcheroo_compiler.transforms.autodiff import grad as _symbolic_grad
from ml_switcheroo_ir import (
    AttributeValue,
    FullyVerifiedPhase,
    LogicalGraph,
    LogicalNode,
    ProvenGraph,
    prove_fully_verified,
)
from ml_switcheroo_ir import (
    DType as _IrDType,
)
from ml_switcheroo_ir import (
    TensorSpec as _IrTensorSpec,
)
from ml_switcheroo_ir.typeclasses import Err
from zero_keras import ops as _k_ops
from zero_keras.contracts import _canonicalize_traced_keras_graph

_P = ParamSpec("_P")
_R = TypeVar("_R")
_TreeInT = TypeVar("_TreeInT")
_PyTreeValue: TypeAlias = (
    "Tensor | TensorOperand | TensorSpecProtocol "
    "| Sequence[_PyTreeValue] | Mapping[str, _PyTreeValue]"
)
_CustomGradOut = TypeVar(
    "_CustomGradOut",
    bound="Tensor | TensorOperand | tuple[Tensor | TensorOperand, GradFnProtocol]",
)


def _to_pytree_value(val: _TreeInT) -> _PyTreeValue:
    """Normalize an arbitrary argument or return value into a typed `_PyTreeValue`.

    Preserves `Tensor` leaf identities and `tuple` / `list` / `dict` container kinds for
    in-place symbolic input binding and evaluated buffer rebinding.

    Args:
        val: Candidate positional/keyword argument or return PyTree.

    Returns:
        _PyTreeValue: Typed PyTree representation of `val`.
    """
    if isinstance(val, (Tensor, TensorSpecProtocol)):
        return val
    if isinstance(val, builtins.tuple):
        return builtins.tuple(_to_pytree_value(item) for item in val)
    if isinstance(val, builtins.list):
        return [_to_pytree_value(item) for item in val]
    if isinstance(val, Mapping):
        return {str(k): _to_pytree_value(v) for k, v in val.items()}
    if isinstance(
        val,
        (
            ml_switcheroo_compiler.Tensor,
            ArrayLikeProtocol,
            int,
            float,
            builtins.bool,
            complex,
            str,
            bytes,
        ),
    ):
        return val
    return None


_TAPE_STACK: list[GradientTape] = []


class _CustomGradRecord:
    """Record storing a `@custom_gradient` forward output node and its backward callback."""

    def __init__(
        self,
        out_node_id: str,
        out_tensor: Tensor,
        in_tensors: list[Tensor],
        in_node_ids: list[str],
        grad_fn: GradFnProtocol,
        variables: list[Variable] | None = None,
    ) -> None:
        """Initialize `_CustomGradRecord`.

        Args:
            out_node_id: Node ID of the primal output in the active `LogicalGraph`.
            out_tensor: Primal output `Tensor`.
            in_tensors: Input `Tensor` operands passed to the custom-gradient function.
            in_node_ids: Node IDs of `in_tensors` in the active `LogicalGraph`.
            grad_fn: Backward gradient callback returned by the custom-gradient function.
            variables: Optional list of `Variable`s accessed during the forward pass.
        """
        self.out_node_id = out_node_id
        self.out_tensor = out_tensor
        self.in_tensors = in_tensors
        self.in_node_ids = in_node_ids
        self.grad_fn = grad_fn
        self.variables: list[Variable] = list(variables) if variables is not None else []


_CUSTOM_GRAD_RECORDS: dict[int, list[_CustomGradRecord]] = {}


def _extract_seed_float_from_inputs(node: LogicalNode, graph: LogicalGraph) -> float:
    """Extract a deterministic float seed attribute from a traced RNG node's seed input.

    Args:
        node: Traced RNG `LogicalNode`.
        graph: Enclosing `LogicalGraph`.

    Returns:
        float: Extracted seed value (defaults to `0.0`).
    """
    if node.inputs and node.inputs[0] in graph.nodes:
        raw_val = graph.nodes[node.inputs[0]].attributes.get("value")
        first = (
            raw_val[0]
            if isinstance(raw_val, Sequence)
            and not isinstance(raw_val, (str, bytes))
            and len(raw_val) > 0
            else raw_val
        )
        if isinstance(first, (int, float)) and not isinstance(first, builtins.bool):
            return float(first)
    return 0.0


def _iter_logical_subgraphs(node: LogicalNode) -> list[LogicalGraph]:
    """Return attached `LogicalGraph` subgraphs on `node`.

    Args:
        node: Source `LogicalNode`.

    Returns:
        list[LogicalGraph]: Attached `LogicalGraph` instances.
    """
    out: list[LogicalGraph] = []
    for sub_g in node.subgraphs.values():
        if isinstance(sub_g, LogicalGraph):
            out.append(sub_g)
    return out


def _canonicalize_traced_tf_graph(graph: LogicalGraph) -> dict[str, str]:
    """Normalize traced TensorFlow/Keras nodes in `graph` (and subgraphs) to grounded ONNX/TF schemas.

    Args:
        graph: Traced `LogicalGraph` to canonicalize in-place.

    Returns:
        dict[str, str]: Mapping from elided identity `Cast` node IDs to their upstream source SSA IDs.
    """
    for pre_node in builtins.list(graph.nodes.values()):
        if pre_node.op_type in ("Max", "Min", "Maximum", "Minimum") and len(pre_node.inputs) == 1:
            raw_ax = pre_node.attributes.get("axis", pre_node.attributes.get("axes"))
            keep_flag = 1 if builtins.bool(pre_node.attributes.get("keepdims", False)) else 0
            ax_seq: list[AttributeValue] | None = (
                [raw_ax]
                if isinstance(raw_ax, int) and not isinstance(raw_ax, builtins.bool)
                else (
                    [int(a) if isinstance(a, int) else 0 for a in raw_ax]
                    if isinstance(raw_ax, (builtins.list, builtins.tuple))
                    else None
                )
            )
            red_attrs: dict[str, AttributeValue] = {"keepdims": keep_flag}
            if ax_seq is not None:
                red_attrs["axes"] = ax_seq
            pre_node.domain = "ai.onnx"
            pre_node.op_type = (
                "ReduceMax" if pre_node.op_type in ("Max", "Maximum") else "ReduceMin"
            )
            pre_node.attributes = red_attrs

    cast_remap = _canonicalize_traced_keras_graph(graph)
    extra_nodes: dict[str, LogicalNode] = {}
    for node in builtins.list(graph.nodes.values()):
        for sub_g in _iter_logical_subgraphs(node):
            _canonicalize_traced_tf_graph(sub_g)

        if node.op_type in ("Full", "Zeros", "Ones"):
            raw_dt = str(node.attributes.get("dtype", ""))
            if node.op_type == "Zeros":
                fill_num: int | float = 0 if "int" in raw_dt else 0.0
            elif node.op_type == "Ones":
                fill_num = 1 if "int" in raw_dt else 1.0
            else:
                raw_fill = node.attributes.get("fill_value", node.attributes.get("value", 0.0))
                fill_num = (
                    raw_fill
                    if isinstance(raw_fill, (int, float))
                    and not isinstance(raw_fill, builtins.bool)
                    else 0.0
                )
            shape_tup = builtins.tuple(
                int(d) if isinstance(d, int) and not isinstance(d, builtins.bool) else 1
                for d in (node.shape_metadata or ())
            )
            if len(shape_tup) == 0:
                node.op_type = "Constant"
                node.domain = "ai.onnx"
                node.inputs = []
                node.attributes = {"value": fill_num}
            elif len(shape_tup) == 1:
                node.op_type = "Constant"
                node.domain = "ai.onnx"
                node.inputs = []
                node.attributes = {"value": [fill_num] * max(0, shape_tup[0])}
            else:
                total = max(0, math.prod(shape_tup))
                flat_cid = f"{node.id}_flat"
                sh_cid = f"{node.id}_shape"
                extra_nodes[flat_cid] = LogicalNode(
                    id=flat_cid,
                    op_type="Constant",
                    domain="ai.onnx",
                    inputs=[],
                    outputs=[flat_cid],
                    attributes={"value": [fill_num] * total},
                    shape_metadata=(total,),
                )
                extra_nodes[sh_cid] = LogicalNode(
                    id=sh_cid,
                    op_type="Constant",
                    domain="ai.onnx",
                    inputs=[],
                    outputs=[sh_cid],
                    attributes={"value": builtins.list(shape_tup)},
                    shape_metadata=(len(shape_tup),),
                )
                node.op_type = "Reshape"
                node.domain = "ai.onnx"
                node.inputs = [flat_cid, sh_cid]
                node.attributes = {}
            continue

        if node.op_type in ("RandomNormal", "RandomUniform"):
            seed_f = _extract_seed_float_from_inputs(node, graph)
            shape_list: list[AttributeValue] = [
                int(d) if isinstance(d, int) and not isinstance(d, builtins.bool) else 1
                for d in (node.shape_metadata or (1,))
            ]
            node.domain = "ai.onnx"
            node.inputs = []
            node.attributes = {"shape": shape_list, "seed": seed_f}
            continue

        if node.op_type == "ParameterizedTruncatedNormal":
            new_attrs: dict[str, AttributeValue] = {}
            for k, v in node.attributes.items():
                new_attrs["stdevs" if k == "stddevs" else k] = v
            node.attributes = new_attrs

    graph.nodes.update(extra_nodes)
    return cast_remap


_INDEX_SECOND_INPUT_OPS: frozenset[str] = frozenset(
    {
        "Gather",
        "GatherND",
        "GatherNd",
        "ScatterElements",
        "ScatterND",
        "ScatterNd",
        "Take",
        "TensorScatterAdd",
        "TensorScatterUpdate",
    }
)


def _normalize_folded_constants(graph: LogicalGraph) -> None:
    """Rewrite `Constant` payloads produced by `PassManager` so shapes/dtypes match ONNX schemas.

    Args:
        graph: Post-pass `LogicalGraph` to normalize in-place.
    """
    index_nids: set[str] = set()
    for consumer in graph.nodes.values():
        if consumer.op_type in _INDEX_SECOND_INPUT_OPS and len(consumer.inputs) >= 2:
            index_nids.add(consumer.inputs[1])
        elif consumer.op_type == "OneHot" and len(consumer.inputs) >= 1:
            index_nids.add(consumer.inputs[0])

    extra_nodes: dict[str, LogicalNode] = {}
    for node in builtins.list(graph.nodes.values()):
        for sub_g in _iter_logical_subgraphs(node):
            _normalize_folded_constants(sub_g)
        if node.op_type != "Constant":
            continue
        raw_val: AttributeValue | OpValue = node.attributes.get("value")
        if (
            isinstance(raw_val, (int, float, builtins.bool))
            and node.shape_metadata is not None
            and len(node.shape_metadata) >= 1
        ):
            meta_shape = builtins.tuple(
                int(d) if isinstance(d, int) and not isinstance(d, builtins.bool) else 1
                for d in node.shape_metadata
            )
            elem_val: AttributeValue = (
                int(raw_val)
                if node.id in index_nids and not isinstance(raw_val, builtins.bool)
                else raw_val
            )
            if len(meta_shape) == 1:
                node.domain = "ai.onnx"
                node.attributes = {"value": [elem_val] * max(0, meta_shape[0])}
            else:
                s_flat_cid = f"{node.id}_folded_flat"
                s_sh_cid = f"{node.id}_folded_shape"
                total_meta = max(0, math.prod(meta_shape))
                extra_nodes[s_flat_cid] = LogicalNode(
                    id=s_flat_cid,
                    op_type="Constant",
                    domain="ai.onnx",
                    inputs=[],
                    outputs=[s_flat_cid],
                    attributes={"value": [elem_val] * total_meta},
                    shape_metadata=(total_meta,),
                )
                extra_nodes[s_sh_cid] = LogicalNode(
                    id=s_sh_cid,
                    op_type="Constant",
                    domain="ai.onnx",
                    inputs=[],
                    outputs=[s_sh_cid],
                    attributes={"value": builtins.list(meta_shape)},
                    shape_metadata=(len(meta_shape),),
                )
                node.op_type = "Reshape"
                node.domain = "ai.onnx"
                node.inputs = [s_flat_cid, s_sh_cid]
                node.attributes = {}
            continue
        if not isinstance(raw_val, ArrayLikeProtocol):
            continue
        arr_shape = builtins.tuple(int(d) for d in raw_val.shape)
        prev_tr = _tracer.is_tracing
        _tracer.is_tracing = False
        try:
            with EagerMode():
                ct = _to_tensor(as_operand(raw_val))
        finally:
            _tracer.is_tracing = prev_tr
        flat_vals = _extract_flat_1d_list(ct)
        if node.id in index_nids:
            flat_vals = [
                int(v) if isinstance(v, (int, float)) and not isinstance(v, builtins.bool) else v
                for v in flat_vals
            ]
        if len(arr_shape) <= 1:
            node.domain = "ai.onnx"
            node.attributes = {
                "value": flat_vals if len(arr_shape) == 1 else (flat_vals[0] if flat_vals else 0.0)
            }
            continue
        flat_cid = f"{node.id}_folded_flat"
        sh_cid = f"{node.id}_folded_shape"
        extra_nodes[flat_cid] = LogicalNode(
            id=flat_cid,
            op_type="Constant",
            domain="ai.onnx",
            inputs=[],
            outputs=[flat_cid],
            attributes={"value": flat_vals},
            shape_metadata=(math.prod(arr_shape),),
        )
        extra_nodes[sh_cid] = LogicalNode(
            id=sh_cid,
            op_type="Constant",
            domain="ai.onnx",
            inputs=[],
            outputs=[sh_cid],
            attributes={"value": builtins.list(arr_shape)},
            shape_metadata=(len(arr_shape),),
        )
        node.op_type = "Reshape"
        node.domain = "ai.onnx"
        node.inputs = [flat_cid, sh_cid]
        node.attributes = {}
    graph.nodes.update(extra_nodes)


def _compile_traced_graph(graph: LogicalGraph) -> ProvenGraph[FullyVerifiedPhase]:
    """Optimize `graph` via `PassManager` and certify `ProvenGraph[FullyVerifiedPhase]`.

    Args:
        graph: Traced `LogicalGraph`.

    Returns:
        ProvenGraph[FullyVerifiedPhase]: Optimized and formally verified IR graph.

    Raises:
        ZeroTensorFlowError: If `prove_fully_verified` rejects the graph.
    """
    _canonicalize_traced_tf_graph(graph)
    pm = PassManager()
    pm.add_pass(constant_folding_pass)
    pm.add_pass(common_subexpression_elimination_pass)
    pm.add_pass(dead_code_elimination_pass)
    opt_graph = pm.run(graph)
    _normalize_folded_constants(opt_graph)
    for node in opt_graph.nodes.values():
        if node.op_type == "Loop" and "body" in node.subgraphs:
            loop_sub_attrs = {
                "body": node.subgraphs["body"],
                **{k: v for k, v in node.subgraphs.items() if k != "body"},
            }
            node.attributes = ensure_attrs(loop_sub_attrs)
    verified = prove_fully_verified(opt_graph)
    if isinstance(verified, Err):
        raise ZeroTensorFlowError(
            ConfigurationFault(
                component="autodiff",
                parameter="tf.function",
                reason=str(verified.error),
            )
        )
    return verified.value


def _evaluate_compiled_graph(
    logical_graph: LogicalGraph,
    proven_graph: ProvenGraph[FullyVerifiedPhase],
    feed_dict: dict[str, OpValue],
) -> dict[str, InterpreterValue]:
    """Evaluate `proven_graph` with `feed_dict`, pre-sampling non-interpreter RNG nodes if present.

    Args:
        logical_graph: Optimized `LogicalGraph` backing `proven_graph`.
        proven_graph: Formally verified `ProvenGraph[FullyVerifiedPhase]`.
        feed_dict: Input buffer feeds keyed by `graph.inputs` node IDs.

    Returns:
        dict[str, InterpreterValue]: Mapping from node ID to evaluated buffer value.
    """
    rng_nodes = [
        n
        for n in logical_graph.nodes.values()
        if n.op_type in ("RandomNormal", "ParameterizedTruncatedNormal")
    ]
    has_loop = any(n.op_type == "Loop" for n in logical_graph.nodes.values())
    if not rng_nodes:
        target_graph: LogicalGraph | ProvenGraph[FullyVerifiedPhase] = (
            logical_graph if has_loop else proven_graph
        )
        return evaluate_graph(target_graph, feed_dict, backend=_TfGraphEvalBackend)

    exec_graph = LogicalGraph(name=logical_graph.name)
    exec_graph.inputs = builtins.list(logical_graph.inputs)
    exec_graph.input_specs = dict(logical_graph.input_specs)
    exec_graph.outputs = builtins.list(logical_graph.outputs)
    exec_graph.initializers = dict(logical_graph.initializers)
    exec_graph.nodes.update(logical_graph.nodes)
    exec_feeds = dict(feed_dict)
    for rng_node in rng_nodes:
        shape_tup = builtins.tuple(
            int(d) if isinstance(d, int) and not isinstance(d, builtins.bool) else 1
            for d in (rng_node.shape_metadata or (1,))
        )
        if rng_node.op_type == "RandomNormal":
            raw_seed = rng_node.attributes.get("seed", 0.0)
            seed_i = int(float(raw_seed)) if isinstance(raw_seed, (int, float)) else 0
            _ops.manual_seed(seed_i)
            sampled = _to_tensor(_wrap_tensor(as_operand(_ops.randn(*shape_tup))))
        else:
            raw_m = rng_node.attributes.get("means", 0.0)
            raw_s = rng_node.attributes.get("stdevs", 1.0)
            m_f = float(raw_m) if isinstance(raw_m, (int, float)) else 0.0
            s_f = float(raw_s) if isinstance(raw_s, (int, float)) else 1.0
            cfg = _random_stateless.RandomGenerationConfig(means=m_f, stddevs=s_f)
            raw_t = _random_stateless.stateless_parameterized_truncated_normal(
                shape_tup,
                _to_tensor([0, 0]),
                cfg,
            )
            sampled = _to_tensor(_wrap_tensor(as_operand(raw_t)))
        in_alias = f"rng_feed_{rng_node.id}"
        exec_graph.inputs.append(in_alias)
        exec_feeds[in_alias] = sampled.data
        exec_graph.nodes[rng_node.id] = LogicalNode(
            id=rng_node.id,
            op_type="Identity",
            domain="ai.onnx",
            inputs=[in_alias],
            outputs=[rng_node.id],
            shape_metadata=shape_tup,
        )
    return evaluate_graph(exec_graph, exec_feeds, backend=_TfGraphEvalBackend)


def _signature_key_for_arg(
    arg: _PyTreeValue,
    reduce_retracing: builtins.bool,
) -> str:
    """Compute a deterministic cache key segment for an argument, `TensorSpec`, or nested PyTree.

    Args:
        arg: Input argument, `TensorSpecProtocol`, or nested container.
        reduce_retracing: Whether to generalize concrete dimension sizes to rank-only.

    Returns:
        str: Cache key segment string.
    """
    if isinstance(arg, Tensor):
        shape_key = (None,) * len(arg.shape) if reduce_retracing else arg.shape
        return f"Tensor({shape_key},{to_dtype(arg.dtype)})"
    if isinstance(arg, TensorSpecProtocol):
        raw_shape = builtins.tuple(arg.shape)
        shape_key_spec = (None,) * len(raw_shape) if reduce_retracing else raw_shape
        return f"Tensor({shape_key_spec},{to_dtype(arg.dtype)})"
    if isinstance(arg, builtins.tuple):
        return (
            "tuple("
            + ",".join(_signature_key_for_arg(item, reduce_retracing) for item in arg)
            + ")"
        )
    if isinstance(arg, builtins.list):
        return (
            "list(" + ",".join(_signature_key_for_arg(item, reduce_retracing) for item in arg) + ")"
        )
    if isinstance(arg, Mapping):
        return (
            "dict("
            + ",".join(
                f"{k}:{_signature_key_for_arg(v, reduce_retracing)}" for k, v in sorted(arg.items())
            )
            + ")"
        )
    return f"{runtime_type_name(arg)}:{arg!r}"


def _build_cache_key(
    args: Sequence[_PyTreeValue],
    kwargs: Mapping[str, _PyTreeValue],
    reduce_retracing: builtins.bool,
) -> str:
    """Build a canonical cache key for concrete function lookup.

    Args:
        args: Positional arguments or `input_signature` specs.
        kwargs: Keyword arguments.
        reduce_retracing: Whether to generalize shapes to rank-only.

    Returns:
        str: Canonical signature key string.
    """
    arg_parts = [_signature_key_for_arg(a, reduce_retracing) for a in args]
    kw_parts = [
        f"{k}={_signature_key_for_arg(v, reduce_retracing)}" for k, v in sorted(kwargs.items())
    ]
    return "(" + ",".join(arg_parts + kw_parts) + ")"


def _eager_zero_tensor(shape: tuple[int, ...], dtype_str: str) -> Tensor:
    """Create a concrete eager zero `Tensor` even while an outer `TracerSession` is active.

    Args:
        shape: Concrete integer shape tuple.
        dtype_str: Canonical dtype string.

    Returns:
        Tensor: Concrete zero `Tensor`.
    """
    prev_tr = _tracer.is_tracing
    _tracer.is_tracing = False
    try:
        with EagerMode():
            return _wrap_tensor(_ops.zeros(shape, dtype=to_dtype(dtype_str).as_compiler_dtype))
    finally:
        _tracer.is_tracing = prev_tr


def _make_symbolic_compiler_tensor(
    graph: LogicalGraph,
    node_id: str,
    shape: tuple[int, ...],
    dtype_str: str,
) -> ml_switcheroo_compiler.Tensor:
    """Register `node_id` in `graph.inputs` + `graph.input_specs` and return a `ProxyTensor` carrier.

    Args:
        graph: Target `LogicalGraph`.
        node_id: Symbolic input identifier.
        shape: Concrete integer shape tuple.
        dtype_str: Canonical dtype string.

    Returns:
        ml_switcheroo_compiler.Tensor: Symbolic `ProxyTensor`-backed compiler tensor.
    """
    graph.inputs.append(node_id)
    ir_dt = _IrDType(dtype_str) if dtype_str in _VALID_IR_DTYPES else _IrDType("float32")
    graph.input_specs[node_id] = _IrTensorSpec(shape=shape, dtype=ir_dt)
    msc_dt = to_dtype(dtype_str).as_compiler_dtype
    return ml_switcheroo_compiler.Tensor(
        data=ProxyTensor(id=node_id, shape=shape, dtype=msc_dt.value),
        config=TensorConfig(shape=shape, dtype=msc_dt, device=_compiler_config.default_device),
    )


def _build_symbolic_example_arg(
    val: _PyTreeValue,
    graph: LogicalGraph,
    arg_input_ids: list[str],
    concrete_inputs: list[Tensor],
    label: str,
) -> _PyTreeValue:
    """Build a symbolic `Tensor` (or nested container of symbolic `Tensor`s) for `get_concrete_function`.

    Args:
        val: Candidate example `Tensor`, `TensorSpecProtocol`, container, or static scalar.
        graph: Target `LogicalGraph`.
        arg_input_ids: Accumulator of symbolic `graph.inputs` node IDs.
        concrete_inputs: Accumulator of representative concrete `Tensor` inputs.
        label: Base name prefix for generated input IDs.

    Returns:
        Tensor | TensorOperand: Symbolic `Tensor` or nested container ready for tracing.
    """
    if isinstance(val, TensorSpecProtocol):
        concrete_shape = builtins.tuple(1 if d is None else int(d) for d in val.shape)
        dt_obj = to_dtype(val.dtype)
        in_id = f"{label}_{len(arg_input_ids)}"
        sym_ct = _make_symbolic_compiler_tensor(graph, in_id, concrete_shape, dt_obj.value)
        arg_input_ids.append(in_id)
        concrete_inputs.append(_eager_zero_tensor(concrete_shape, dt_obj.value))
        sym_tf = _wrap_tensor(sym_ct)
        sym_tf._traced_node_ids[id(graph)] = in_id
        return sym_tf
    if isinstance(val, Tensor):
        in_id = f"{label}_{len(arg_input_ids)}"
        sym_ct = _make_symbolic_compiler_tensor(graph, in_id, val.shape, to_dtype(val.dtype).value)
        arg_input_ids.append(in_id)
        concrete_inputs.append(val)
        sym_tf = _wrap_tensor(sym_ct)
        sym_tf._traced_node_ids[id(graph)] = in_id
        return sym_tf
    if isinstance(val, builtins.tuple):
        return builtins.tuple(
            _build_symbolic_example_arg(item, graph, arg_input_ids, concrete_inputs, label)
            for item in val
        )
    if isinstance(val, builtins.list):
        return [
            _build_symbolic_example_arg(item, graph, arg_input_ids, concrete_inputs, label)
            for item in val
        ]
    if isinstance(val, Mapping):
        return {
            str(k): _build_symbolic_example_arg(
                val[k], graph, arg_input_ids, concrete_inputs, f"{label}_{k}"
            )
            for k in sorted(val.keys())
        }
    return val


def _swap_in_symbolic_tensors(
    val: _PyTreeValue,
    graph: LogicalGraph,
    arg_input_ids: list[str],
    concrete_inputs: list[Tensor],
    saved_slots: list[tuple[Tensor, ml_switcheroo_compiler.Tensor | None, dict[int, str]]],
    label: str,
) -> None:
    """Temporarily bind `ProxyTensor` inputs onto `Tensor` leaves in `val` for in-place tracing.

    Args:
        val: Input argument or nested container passed to `__call__`.
        graph: Target `LogicalGraph`.
        arg_input_ids: Accumulator of symbolic `graph.inputs` node IDs.
        concrete_inputs: Accumulator of concrete `Tensor` snapshots.
        saved_slots: Undo log storing `(tensor_obj, orig_compiler_tensor, orig_traced_ids)`.
        label: Base name prefix for generated input IDs.
    """
    if isinstance(val, Tensor):
        in_id = f"{label}_{len(arg_input_ids)}"
        orig_ct = val._tensor
        saved_slots.append((val, orig_ct, dict(val._traced_node_ids)))
        concrete_inputs.append(_wrap_tensor(orig_ct) if orig_ct is not None else Tensor(0.0))
        sym_ct = _make_symbolic_compiler_tensor(graph, in_id, val.shape, to_dtype(val.dtype).value)
        arg_input_ids.append(in_id)
        val._tensor = sym_ct
        val._traced_node_ids[id(graph)] = in_id
        return
    if isinstance(val, (builtins.tuple, builtins.list)):
        for item in val:
            _swap_in_symbolic_tensors(
                item, graph, arg_input_ids, concrete_inputs, saved_slots, label
            )
        return
    if isinstance(val, Mapping):
        for k in sorted(val.keys()):
            _swap_in_symbolic_tensors(
                val[k], graph, arg_input_ids, concrete_inputs, saved_slots, f"{label}_{k}"
            )


def _collect_output_node_ids(
    val: _PyTreeValue,
    graph: LogicalGraph,
    primary_out_ids: list[str],
    placeholder_outputs: list[Tensor],
) -> None:
    """Register `Tensor` leaves in `val` as `graph` outputs (inserting `Identity` for direct inputs).

    Args:
        val: Traced return value or nested `tuple`/`list`/`dict` PyTree.
        graph: Active `LogicalGraph`.
        primary_out_ids: Accumulator of output node IDs in pre-order traversal.
        placeholder_outputs: Accumulator of placeholder `Tensor` descriptors for `cf.outputs`.
    """
    if isinstance(val, Tensor):
        ct = _to_tensor(val)
        nid = str(ct.data.id) if isinstance(ct.data, ProxyTensor) else ""
        if nid not in graph.nodes:
            id_nid = f"out_identity_{len(primary_out_ids)}_{uuid.uuid4().hex[:6]}"
            graph.nodes[id_nid] = LogicalNode(
                id=id_nid,
                op_type="Identity",
                domain="ai.onnx",
                inputs=[nid] if nid else [],
                outputs=[id_nid],
                shape_metadata=val.shape,
            )
            nid = id_nid
        primary_out_ids.append(nid)
        placeholder_outputs.append(_eager_zero_tensor(val.shape, to_dtype(val.dtype).value))
        return
    if isinstance(val, (builtins.tuple, builtins.list)):
        for item in val:
            _collect_output_node_ids(item, graph, primary_out_ids, placeholder_outputs)
        return
    if isinstance(val, Mapping):
        for k in sorted(val.keys()):
            _collect_output_node_ids(val[k], graph, primary_out_ids, placeholder_outputs)


def _build_structured_outputs(
    val: _PyTreeValue,
) -> TensorSpec | tuple[TensorSpec, ...] | list[TensorSpec] | dict[str, TensorSpec] | None:
    """Construct `structured_outputs` metadata from a traced return value or PyTree.

    Args:
        val: Traced return value.

    Returns:
        TensorSpec | tuple[TensorSpec, ...] | list[TensorSpec] | dict[str, TensorSpec] | None:
            Structured `TensorSpec` descriptor(s), or `None` for non-tensor returns.
    """
    if isinstance(val, Tensor):
        return TensorSpec.from_value(val)
    if isinstance(val, builtins.tuple):
        specs_t: list[TensorSpec] = []
        for item in val:
            if isinstance(item, Tensor):
                specs_t.append(TensorSpec.from_value(item))
        return builtins.tuple(specs_t)
    if isinstance(val, builtins.list):
        specs_l: list[TensorSpec] = []
        for item in val:
            if isinstance(item, Tensor):
                specs_l.append(TensorSpec.from_value(item))
        return specs_l
    if isinstance(val, Mapping):
        specs_d: dict[str, TensorSpec] = {}
        for k, v in val.items():
            if isinstance(v, Tensor):
                specs_d[str(k)] = TensorSpec.from_value(v)
        return specs_d
    return None


def _collect_call_feeds(
    val: _PyTreeValue,
    arg_input_ids: Sequence[str],
    cursor: list[int],
    feed_dict: dict[str, OpValue],
    concrete_inputs: list[Tensor],
) -> None:
    """Populate `feed_dict` from concrete eager call arguments in pre-order traversal.

    Args:
        val: Call argument or nested container.
        arg_input_ids: Ordered symbolic input IDs recorded during tracing.
        cursor: Single-element mutable index `[idx]`.
        feed_dict: Target feed mapping for `evaluate_graph`.
        concrete_inputs: Accumulator of concrete `Tensor` arguments for `cf.inputs`.
    """
    if isinstance(val, Tensor):
        concrete_inputs.append(val)
        idx = cursor[0]
        cursor[0] = idx + 1
        feed_dict[arg_input_ids[idx]] = _to_tensor(val).data
        return
    if isinstance(val, (builtins.tuple, builtins.list)):
        for item in val:
            _collect_call_feeds(item, arg_input_ids, cursor, feed_dict, concrete_inputs)
        return
    if isinstance(val, Mapping):
        for k in sorted(val.keys()):
            _collect_call_feeds(val[k], arg_input_ids, cursor, feed_dict, concrete_inputs)


def _detach_origin_graphs(val: _PyTreeValue) -> None:
    """Clear `_origin_graph` and `_traced_node_ids` on `Tensor` leaves before `copy.deepcopy`.

    Args:
        val: Return value or nested `tuple`/`list`/`dict` PyTree.
    """
    if isinstance(val, Tensor):
        val._origin_graph = None
        val._traced_node_ids.clear()
        return
    if isinstance(val, (builtins.tuple, builtins.list)):
        for item in val:
            _detach_origin_graphs(item)
        return
    if isinstance(val, Mapping):
        for v in val.values():
            _detach_origin_graphs(v)


def _rebind_evaluated_tree(
    val: _PyTreeValue,
    primary_out_ids: Sequence[str],
    cursor: list[int],
    evaluated: Mapping[str, InterpreterValue],
    materialized_outputs: list[Tensor],
) -> None:
    """Rebind `Tensor._tensor` slots inside a deep-copied return PyTree from `evaluated`.

    Args:
        val: Cloned return value or nested `tuple`/`list`/`dict` PyTree.
        primary_out_ids: Ordered output node IDs in `ProvenGraph.outputs`.
        cursor: Single-element mutable index `[idx]`.
        evaluated: Output mapping returned by `evaluate_graph`.
        materialized_outputs: Accumulator of materialized `Tensor` leaves for `cf.outputs`.
    """
    if isinstance(val, Tensor):
        idx = cursor[0]
        cursor[0] = idx + 1
        nid = primary_out_ids[idx]
        raw_val = evaluated.get(nid, 0.0)
        val._tensor = _to_tensor(as_operand(raw_val))
        val._traced_node_ids.clear()
        materialized_outputs.append(val)
        return
    if isinstance(val, (builtins.tuple, builtins.list)):
        for item in val:
            _rebind_evaluated_tree(item, primary_out_ids, cursor, evaluated, materialized_outputs)
        return
    if isinstance(val, Mapping):
        for k in sorted(val.keys()):
            _rebind_evaluated_tree(val[k], primary_out_ids, cursor, evaluated, materialized_outputs)


def _filter_accepted_kwargs(
    func: Callable[_P, _R],
    kwargs: Mapping[str, _PyTreeValue],
) -> dict[str, _PyTreeValue]:
    """Filter `kwargs` to parameters accepted by `func`'s Python signature.

    Args:
        func: Target callable.
        kwargs: Candidate keyword arguments.

    Returns:
        dict[str, Tensor | TensorOperand]: Accepted keyword arguments.
    """
    sig = inspect.signature(func)
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
        return dict(kwargs)
    return {k: v for k, v in kwargs.items() if k in sig.parameters}


class _ConcreteFunction(Generic[_P, _R]):
    """Compiled concrete function carrying a certified `ProvenGraph[FullyVerifiedPhase]`."""

    def __init__(
        self,
        func: Callable[_P, _R],
        signature_key: str,
        graph: LogicalGraph,
        example_args: Sequence[_PyTreeValue] = (),
        example_kwargs: Mapping[str, _PyTreeValue] | None = None,
        trace_immediately: builtins.bool = True,
    ) -> None:
        """Initialize `_ConcreteFunction` and optionally trace `ProvenGraph[FullyVerifiedPhase]`.

        Args:
            func: Underlying Python callable.
            signature_key: Canonical cache key string for this specialization.
            graph: Initial `LogicalGraph` instance.
            example_args: Example positional arguments or `TensorSpec`s.
            example_kwargs: Example keyword arguments or `TensorSpec`s.
            trace_immediately: Whether to trace `func` immediately on `example_args`.
        """
        self._func = func
        self.signature_key = signature_key
        self._logical_graph = graph
        self.graph = Graph()
        self.graph._logical_graph = graph
        self.inputs: list[Tensor] = []
        self.outputs: list[Tensor] = []
        self._arg_input_ids: list[str] = []
        self._primary_output_ids: list[str] = []
        self._captured_vars: list[tuple[str, Variable]] = []
        self._mutated_vars: list[tuple[Variable, str]] = []
        self._return_template: list[_R] = []
        self._compiled: builtins.bool = False

        arg_specs: list[TensorSpec | _PyTreeValue] = []
        for idx, a in enumerate(example_args):
            if isinstance(a, TensorSpecProtocol):
                arg_specs.append(
                    TensorSpec(shape=builtins.tuple(a.shape), dtype=a.dtype, name=f"arg_{idx}")
                )
            elif isinstance(a, Tensor):
                arg_specs.append(TensorSpec.from_value(a))
            else:
                arg_specs.append(a)
        kw_specs: dict[str, TensorSpec | _PyTreeValue] = {
            k: (
                TensorSpec(shape=builtins.tuple(v.shape), dtype=v.dtype, name=k)
                if isinstance(v, TensorSpecProtocol)
                else (TensorSpec.from_value(v) if isinstance(v, Tensor) else v)
            )
            for k, v in (example_kwargs or {}).items()
        }
        self.structured_input_signature: tuple[
            tuple[TensorSpec | _PyTreeValue, ...],
            dict[str, TensorSpec | _PyTreeValue],
        ] = (builtins.tuple(arg_specs), kw_specs)
        self.structured_outputs: (
            TensorSpec | tuple[TensorSpec, ...] | list[TensorSpec] | dict[str, TensorSpec] | None
        ) = None
        self.proven_graph: ProvenGraph[FullyVerifiedPhase] = _compile_traced_graph(
            LogicalGraph(name="tf_function_init")
        )
        if trace_immediately:
            self._trace_from_examples(example_args, example_kwargs or {})

    def _finalize_traced_session(
        self,
        traced_graph: LogicalGraph,
        raw_out: _PyTreeValue,
        arg_ids: list[str],
        concrete_in: list[Tensor],
        captured: list[tuple[str, Variable]],
        mutated: Mapping[int, tuple[Variable, str]],
    ) -> None:
        """Finalize `traced_graph` outputs, optimize via `PassManager`, and certify `proven_graph`.

        Args:
            traced_graph: Populated `LogicalGraph` from `TracerSession`.
            raw_out: Traced return value or PyTree.
            arg_ids: Symbolic argument node IDs in `traced_graph.inputs`.
            concrete_in: Representative concrete `Tensor` inputs.
            captured: Closure `(input_id, Variable)` pairs captured during tracing.
            mutated: Closure `id(var) -> (Variable, final_state_node_id)` mutations.
        """
        primary_ids: list[str] = []
        out_placeholders: list[Tensor] = []
        prev_graph = _tracer.active_graph
        prev_tr = _tracer.is_tracing
        _tracer.active_graph = traced_graph
        _tracer.is_tracing = True
        try:
            _collect_output_node_ids(raw_out, traced_graph, primary_ids, out_placeholders)
        finally:
            _tracer.active_graph = prev_graph
            _tracer.is_tracing = prev_tr

        mut_list = builtins.list(mutated.values())
        state_out_ids = [nid for _, nid in mut_list if nid not in primary_ids]
        traced_graph.outputs = primary_ids + state_out_ids
        proven = _compile_traced_graph(traced_graph)
        compiled_outs = builtins.list(proven.graph.outputs)

        self._logical_graph = traced_graph
        self.graph._logical_graph = traced_graph
        self.proven_graph = proven
        self._arg_input_ids = arg_ids
        self._primary_output_ids = (
            compiled_outs[: len(primary_ids)]
            if len(compiled_outs) >= len(primary_ids)
            else primary_ids
        )
        self._captured_vars = captured
        self._mutated_vars = mut_list
        self.inputs = concrete_in
        self.outputs = out_placeholders
        self.structured_outputs = _build_structured_outputs(raw_out)
        self._compiled = True

    def _trace_from_examples(
        self,
        example_args: Sequence[_PyTreeValue],
        example_kwargs: Mapping[str, _PyTreeValue],
    ) -> None:
        """Trace `self._func` symbolically using `example_args` and `example_kwargs`.

        Args:
            example_args: Example positional `Tensor`s, `TensorSpec`s, or constants.
            example_kwargs: Example keyword `Tensor`s, `TensorSpec`s, or constants.
        """
        arg_ids: list[str] = []
        concrete_in: list[Tensor] = []
        captured: list[tuple[str, Variable]] = []
        mutated: dict[int, tuple[Variable, str]] = {}

        traced_graph = LogicalGraph(name="tf_function")
        prev_eager = _compiler_config.eager_mode
        _ACTIVE_FUNCTION_CAPTURES.append((captured, mutated))
        try:
            with TracerSession() as session:
                _compiler_config.eager_mode = False
                traced_graph = session.graph
                traced_graph.name = "tf_function"
                sym_args = [
                    _build_symbolic_example_arg(a, traced_graph, arg_ids, concrete_in, "arg")
                    for a in example_args
                ]
                raw_sym_kwargs = {
                    str(k): _build_symbolic_example_arg(
                        example_kwargs[k], traced_graph, arg_ids, concrete_in, f"kw_{k}"
                    )
                    for k in sorted(example_kwargs.keys())
                }
                accepted_kw = _filter_accepted_kwargs(self._func, raw_sym_kwargs)
                traced_out: _PyTreeValue = (
                    _to_pytree_value(self._func(*sym_args, **accepted_kw))
                    if isinstance(self._func, CallableOperandProtocol)
                    else None
                )
            self._finalize_traced_session(
                traced_graph,
                traced_out,
                arg_ids,
                concrete_in,
                captured,
                mutated,
            )
        finally:
            _ACTIVE_FUNCTION_CAPTURES.pop()
            _compiler_config.eager_mode = prev_eager
            for _, v_obj in captured:
                v_obj._traced_node_ids.pop(id(traced_graph), None)

    def _trace_from_call(self, *args: _P.args, **kwargs: _P.kwargs) -> None:
        """Trace `self._func(*args, **kwargs)` once to capture typed `_return_template` and `proven_graph`.

        Args:
            *args: Concrete positional call arguments.
            **kwargs: Concrete keyword call arguments.
        """
        arg_ids: list[str] = []
        concrete_in: list[Tensor] = []
        saved_slots: list[tuple[Tensor, ml_switcheroo_compiler.Tensor | None, dict[int, str]]] = []
        captured: list[tuple[str, Variable]] = []
        mutated: dict[int, tuple[Variable, str]] = {}

        traced_graph = LogicalGraph(name="tf_function")
        prev_eager = _compiler_config.eager_mode
        _ACTIVE_FUNCTION_CAPTURES.append((captured, mutated))
        try:
            with TracerSession() as session:
                _compiler_config.eager_mode = False
                traced_graph = session.graph
                traced_graph.name = "tf_function"
                for a in args:
                    _swap_in_symbolic_tensors(
                        _to_pytree_value(a),
                        traced_graph,
                        arg_ids,
                        concrete_in,
                        saved_slots,
                        "arg",
                    )
                for k in sorted(kwargs.keys()):
                    _swap_in_symbolic_tensors(
                        _to_pytree_value(kwargs[k]),
                        traced_graph,
                        arg_ids,
                        concrete_in,
                        saved_slots,
                        f"kw_{k}",
                    )
                traced_ret: _R = self._func(*args, **kwargs)
            pytree_ret = _to_pytree_value(traced_ret)
            self._finalize_traced_session(
                traced_graph, pytree_ret, arg_ids, concrete_in, captured, mutated
            )
        finally:
            _ACTIVE_FUNCTION_CAPTURES.pop()
            for t_obj, orig_ct, orig_map in reversed(saved_slots):
                t_obj._tensor = orig_ct
                t_obj._traced_node_ids = orig_map
            _compiler_config.eager_mode = prev_eager
            for _, v_obj in captured:
                v_obj._traced_node_ids.pop(id(traced_graph), None)

        _detach_origin_graphs(_to_pytree_value(traced_ret))
        template_copy: _R = copy.deepcopy(traced_ret)
        self._return_template = [template_copy]

    def __call__(self, *args: _P.args, **kwargs: _P.kwargs) -> _R:
        """Execute `proven_graph` via `evaluate_graph` (or inline into an active outer `TracerSession`).

        Args:
            *args: Positional arguments.
            **kwargs: Keyword arguments.

        Returns:
            _R: Function output (single `Tensor`, multi-output PyTree, or static value).
        """
        if _tracer.is_tracing and _tracer.active_graph is not None:
            return self._func(*args, **kwargs)

        if not self._return_template:
            self._trace_from_call(*args, **kwargs)

        feed_dict: dict[str, OpValue] = dict(_GRAPH_INPUT_FEEDS.get(id(self._logical_graph), {}))
        cursor = [0]
        call_inputs: list[Tensor] = []
        for a in args:
            _collect_call_feeds(
                _to_pytree_value(a), self._arg_input_ids, cursor, feed_dict, call_inputs
            )
        for k in sorted(kwargs.keys()):
            _collect_call_feeds(
                _to_pytree_value(kwargs[k]),
                self._arg_input_ids,
                cursor,
                feed_dict,
                call_inputs,
            )
        for var_in_id, var_obj in self._captured_vars:
            feed_dict[var_in_id] = _to_tensor(var_obj).data

        self.inputs = call_inputs
        evaluated = _evaluate_compiled_graph(self._logical_graph, self.proven_graph, feed_dict)

        for mut_var, final_nid in self._mutated_vars:
            mut_var._rebind_tensor(
                _to_tensor(as_operand(evaluated[final_nid]), dtype=mut_var.dtype)
            )

        result_clone: _R = copy.deepcopy(self._return_template[0])
        pytree_clone = _to_pytree_value(result_clone)
        out_cursor = [0]
        mat_outputs: list[Tensor] = []
        _rebind_evaluated_tree(
            pytree_clone,
            self._primary_output_ids,
            out_cursor,
            evaluated,
            mat_outputs,
        )
        self.outputs = mat_outputs
        self.structured_outputs = _build_structured_outputs(pytree_clone)
        return result_clone


class _PolymorphicFunction(Generic[_P, _R]):
    """Polymorphic `@tf.function` wrapper caching `_ConcreteFunction` instances by signature."""

    def __init__(
        self,
        func: Callable[_P, _R],
        input_signature: Sequence[TensorSpecProtocol] | None = None,
        autograph: builtins.bool = True,
        jit_compile: builtins.bool | None = None,
        reduce_retracing: builtins.bool = False,
    ) -> None:
        """Initialize `_PolymorphicFunction`.

        Args:
            func: Python function to compile/trace.
            input_signature: Optional sequence of `TensorSpec` objects constraining inputs.
            autograph: Whether AutoGraph is enabled.
            jit_compile: Optional XLA/JIT compilation flag.
            reduce_retracing: Whether to relax concrete shapes when caching traces.
        """
        self._func = func
        self.input_signature = (
            builtins.tuple(input_signature) if input_signature is not None else None
        )
        self.autograph = autograph
        self.jit_compile = jit_compile
        self.reduce_retracing = reduce_retracing
        self._concrete_cache: dict[str, _ConcreteFunction[_P, _R]] = {}
        functools.update_wrapper(self, func)

    def _validate_input_signature(self, args: Sequence[_PyTreeValue]) -> None:
        """Validate positional `args` against `self.input_signature` if configured.

        Args:
            args: Positional call arguments.

        Raises:
            TypeError: If an argument is not compatible with the expected `TensorSpec` dtype.
            ValueError: If argument count or tensor shape does not match `input_signature`.
        """
        if self.input_signature is None:
            return
        if len(args) != len(self.input_signature):
            raise ValueError(
                f"Expected {len(self.input_signature)} arguments for input_signature, "
                f"got {len(args)}."
            )
        for arg, spec in zip(args, self.input_signature, strict=False):
            spec_shape = builtins.tuple(spec.shape)
            spec_dtype = to_dtype(spec.dtype)
            if isinstance(arg, Tensor):
                if len(arg.shape) != len(spec_shape) or any(
                    sd is not None and sd != ad
                    for sd, ad in zip(spec_shape, arg.shape, strict=False)
                ):
                    raise ValueError(
                        f"Incompatible argument shape {arg.shape} for spec shape {spec_shape}."
                    )
                if to_dtype(arg.dtype) != spec_dtype:
                    raise TypeError(
                        f"Incompatible argument dtype {arg.dtype} for spec dtype {spec_dtype}."
                    )

    def get_concrete_function(
        self,
        *args: _PyTreeValue,
        **kwargs: _PyTreeValue,
    ) -> _ConcreteFunction[_P, _R]:
        """Return a cached or newly traced `_ConcreteFunction` carrying `ProvenGraph[FullyVerifiedPhase]`.

        Args:
            *args: Example `Tensor`s, `TensorSpec`s, or PyTree containers.
            **kwargs: Example keyword `Tensor`s, `TensorSpec`s, or PyTree containers.

        Returns:
            _ConcreteFunction[_P, _R]: Cached concrete function specialization.
        """
        eff_args: Sequence[_PyTreeValue] = (
            args if args or self.input_signature is None else self.input_signature
        )
        key = _build_cache_key(eff_args, kwargs, self.reduce_retracing)
        if key not in self._concrete_cache:
            self._concrete_cache[key] = _ConcreteFunction(
                self._func,
                key,
                LogicalGraph(name="tf_function"),
                example_args=eff_args,
                example_kwargs=kwargs,
                trace_immediately=True,
            )
        return self._concrete_cache[key]

    def __call__(self, *args: _P.args, **kwargs: _P.kwargs) -> _R:
        """Validate signature, look up or trace `_ConcreteFunction`, and execute.

        Args:
            *args: Positional arguments forwarded to `self._func`.
            **kwargs: Keyword arguments forwarded to `self._func`.

        Returns:
            _R: Function output.
        """
        if _tracer.is_tracing and _tracer.active_graph is not None:
            typed_args_tr: list[_PyTreeValue] = [_to_pytree_value(a) for a in args]
            self._validate_input_signature(typed_args_tr)
            return self._func(*args, **kwargs)

        typed_args: list[_PyTreeValue] = [_to_pytree_value(a) for a in args]
        self._validate_input_signature(typed_args)
        typed_kwargs: dict[str, _PyTreeValue] = {
            str(k): _to_pytree_value(v) for k, v in kwargs.items()
        }
        eff_args: Sequence[_PyTreeValue] = (
            typed_args if typed_args or self.input_signature is None else self.input_signature
        )
        key = _build_cache_key(eff_args, typed_kwargs, self.reduce_retracing)
        if key not in self._concrete_cache:
            cf = _ConcreteFunction(
                self._func,
                key,
                LogicalGraph(name="tf_function"),
                example_args=eff_args,
                example_kwargs=typed_kwargs,
                trace_immediately=False,
            )
            cf._trace_from_call(*args, **kwargs)
            self._concrete_cache[key] = cf
        return self._concrete_cache[key](*args, **kwargs)


@overload
def function(
    func: Callable[_P, _R],
    input_signature: Sequence[TensorSpecProtocol] | None = None,
    autograph: builtins.bool = True,
    jit_compile: builtins.bool | None = None,
    reduce_retracing: builtins.bool = False,
    experimental_implements: str | None = None,
    experimental_autograph_options: TensorOperand = None,
    experimental_attributes: Mapping[str, TensorOperand] | None = None,
    experimental_relax_shapes: builtins.bool = False,
    experimental_compile: builtins.bool | None = None,
    experimental_follow_type_hints: builtins.bool | None = None,
) -> _PolymorphicFunction[_P, _R]:
    """Overload for direct function compilation.

    Args:
        func: Python callable to compile into a polymorphic graph function.
        input_signature: Optional fixed sequence of `TensorSpec` input signatures.
        autograph: Whether AutoGraph control-flow conversion is enabled.
        jit_compile: Optional XLA JIT compilation flag.
        reduce_retracing: Whether to generalize shapes to reduce retracing.
        experimental_implements: Optional interface identifier implemented by `func`.
        experimental_autograph_options: Optional tuple of AutoGraph `Feature` flags.
        experimental_attributes: Optional mapping of function attributes.
        experimental_relax_shapes: Deprecated shape-relaxation flag.
        experimental_compile: Deprecated alias for `jit_compile`.
        experimental_follow_type_hints: Whether to use Python type hints to optimize tracing.

    Returns:
        _PolymorphicFunction[_P, _R]: Compiled polymorphic function wrapper.
    """


@overload
def function(
    func: None = None,
    input_signature: Sequence[TensorSpecProtocol] | None = None,
    autograph: builtins.bool = True,
    jit_compile: builtins.bool | None = None,
    reduce_retracing: builtins.bool = False,
    experimental_implements: str | None = None,
    experimental_autograph_options: TensorOperand = None,
    experimental_attributes: Mapping[str, TensorOperand] | None = None,
    experimental_relax_shapes: builtins.bool = False,
    experimental_compile: builtins.bool | None = None,
    experimental_follow_type_hints: builtins.bool | None = None,
) -> Callable[[Callable[_P, _R]], _PolymorphicFunction[_P, _R]]:
    """Overload for parameterized decorator compilation.

    Args:
        func: `None` when invoked as a decorator factory `@tf.function(...)`.
        input_signature: Optional fixed sequence of `TensorSpec` input signatures.
        autograph: Whether AutoGraph control-flow conversion is enabled.
        jit_compile: Optional XLA JIT compilation flag.
        reduce_retracing: Whether to generalize shapes to reduce retracing.
        experimental_implements: Optional interface identifier implemented by the target callable.
        experimental_autograph_options: Optional tuple of AutoGraph `Feature` flags.
        experimental_attributes: Optional mapping of function attributes.
        experimental_relax_shapes: Deprecated shape-relaxation flag.
        experimental_compile: Deprecated alias for `jit_compile`.
        experimental_follow_type_hints: Whether to use Python type hints to optimize tracing.

    Returns:
        Callable[[Callable[_P, _R]], _PolymorphicFunction[_P, _R]]: Decorator producing a `_PolymorphicFunction`.
    """


def function(
    func: Callable[_P, _R] | None = None,
    input_signature: Sequence[TensorSpecProtocol] | None = None,
    autograph: builtins.bool = True,
    jit_compile: builtins.bool | None = None,
    reduce_retracing: builtins.bool = False,
    experimental_implements: str | None = None,
    experimental_autograph_options: TensorOperand = None,
    experimental_attributes: Mapping[str, TensorOperand] | None = None,
    experimental_relax_shapes: builtins.bool = False,
    experimental_compile: builtins.bool | None = None,
    experimental_follow_type_hints: builtins.bool | None = None,
) -> _PolymorphicFunction[_P, _R] | Callable[[Callable[_P, _R]], _PolymorphicFunction[_P, _R]]:
    """Compile a Python function into a callable TensorFlow graph.

    Args:
        func: Python function to compile/trace.
        input_signature: Optional sequence of `TensorSpec` instances specifying input types.
        autograph: Whether to enable AutoGraph control-flow conversion.
        jit_compile: Optional boolean enabling JIT compilation.
        reduce_retracing: Whether to trace using generalized shapes to reduce retracing.
        experimental_implements: Optional interface name implemented by this function.
        experimental_autograph_options: Optional tuple of `tf.autograph.experimental.Feature` values.
        experimental_attributes: Optional dictionary of extra function attributes.
        experimental_relax_shapes: Whether to relax argument shapes to avoid retracing.
        experimental_compile: Deprecated alias for `jit_compile`.
        experimental_follow_type_hints: Whether to use type annotations to optimize tracing.

    Returns:
        _PolymorphicFunction[_P, _R]: Polymorphic graph-traced callable (or decorator factory when `func` is `None`).
    """
    del (
        experimental_implements,
        experimental_autograph_options,
        experimental_attributes,
        experimental_relax_shapes,
        experimental_compile,
        experimental_follow_type_hints,
    )
    if func is None:

        def _decorator(fn: Callable[_P, _R]) -> _PolymorphicFunction[_P, _R]:
            """Decorate `fn` into a `_PolymorphicFunction`.

            Args:
                fn: Target Python function.

            Returns:
                _PolymorphicFunction[_P, _R]: Wrapped polymorphic function.
            """
            return _PolymorphicFunction(
                fn,
                input_signature=input_signature,
                autograph=autograph,
                jit_compile=jit_compile,
                reduce_retracing=reduce_retracing,
            )

        return _decorator

    return _PolymorphicFunction(
        func,
        input_signature=input_signature,
        autograph=autograph,
        jit_compile=jit_compile,
        reduce_retracing=reduce_retracing,
    )


def _resolve_node_id(
    tensor: Tensor,
    graph: LogicalGraph,
) -> str | None:
    """Resolve the `LogicalNode` ID corresponding to `tensor` inside `graph`.

    Args:
        tensor: Candidate `Tensor` or `Variable`.
        graph: Target `LogicalGraph`.

    Returns:
        str | None: Node ID in `graph.nodes` if found, else `None`.
    """
    graph_id = id(graph)
    if graph_id in tensor._traced_node_ids:
        return tensor._traced_node_ids[graph_id]
    if tensor._tensor is not None and isinstance(tensor._tensor.data, ProxyTensor):
        return tensor._tensor.data.id
    return None


def _zero_like_source(source: Tensor) -> Tensor:
    """Create a zero `Tensor` matching `source`'s shape and dtype.

    Args:
        source: Reference `Tensor` or `Variable`.

    Returns:
        Tensor: Zero tensor with matching shape and dtype.
    """
    prev_tracing = _tracer.is_tracing
    _tracer.is_tracing = False
    try:
        dt = source.dtype.as_compiler_dtype
        shape = source.shape
        return _wrap_tensor(_ops.zeros(shape, dtype=dt))
    finally:
        _tracer.is_tracing = prev_tracing


def _ones_like_source(source: Tensor) -> Tensor:
    """Create a ones `Tensor` matching `source`'s shape and dtype.

    Args:
        source: Reference `Tensor` or `Variable`.

    Returns:
        Tensor: Ones tensor with matching shape and dtype.
    """
    prev_tracing = _tracer.is_tracing
    _tracer.is_tracing = False
    try:
        dt = source.dtype.as_compiler_dtype
        return _wrap_tensor(_ops.ones(source.shape, dtype=dt))
    finally:
        _tracer.is_tracing = prev_tracing


def _materialize_evaluated_grad(
    val: InterpreterValue | TensorOperand,
    source: Tensor,
) -> Tensor:
    """Convert an evaluated gradient result into a `Tensor` matching `source.dtype`.

    Args:
        val: Raw value produced by `evaluate_graph`.
        source: Source `Tensor` with respect to which the gradient was computed.

    Returns:
        Tensor: Materialized gradient `Tensor`.
    """
    prev_tracing = _tracer.is_tracing
    _tracer.is_tracing = False
    try:
        return _wrap_tensor(_to_tensor(as_operand(val), dtype=source.dtype))
    finally:
        _tracer.is_tracing = prev_tracing


def _add_cotangent_node(
    graph: LogicalGraph,
    cot_tensor: Tensor,
) -> str:
    """Insert a `Constant` cotangent node for `cot_tensor` into `graph`.

    Args:
        graph: Target `LogicalGraph`.
        cot_tensor: Cotangent `Tensor` value.

    Returns:
        str: Inserted `LogicalNode` ID.
    """
    cot_id = f"cotangent_{uuid.uuid4().hex[:6]}"
    raw_data = cot_tensor._tensor.data if cot_tensor._tensor is not None else 1.0
    cot_val = _extract_constant_value(raw_data)
    cot_node = LogicalNode(
        id=cot_id,
        op_type="Constant",
        attributes={"value": cot_val},
        shape_metadata=cot_tensor.shape,
    )
    graph.nodes[cot_id] = cot_node
    return cot_id


def _normalize_unconnected_gradients(unconnected_gradients: str | TensorOperand) -> str:
    """Normalize `unconnected_gradients` string or `UnconnectedGradients` enum to `'none'` or `'zero'`.

    Args:
        unconnected_gradients: String or `UnconnectedGradients` enum value.

    Returns:
        str: Normalized mode (`'none'` or `'zero'`).

    Raises:
        ValueError: If `unconnected_gradients` is not `'none'` or `'zero'`.
    """
    mode = str(unconnected_gradients).lower()
    if mode.endswith(".zero"):
        mode = "zero"
    elif mode.endswith(".none"):
        mode = "none"
    if mode not in ("none", "zero"):
        raise ValueError(
            f"Unknown value for unconnected_gradients: {unconnected_gradients!r}. "
            "Expected 'none' or 'zero'."
        )
    return mode


def _known_shape(graph: LogicalGraph, nid: str) -> tuple[int, ...] | None:
    """Resolve a known integer shape tuple for `nid` in `graph`, or `None` if unknown.

    Args:
        graph: Target `LogicalGraph`.
        nid: Node or input identifier.

    Returns:
        tuple[int, ...] | None: Concrete dimension tuple (including `()` for 0-D), or `None`.
    """
    if nid in graph.nodes and graph.nodes[nid].shape_metadata is not None:
        return builtins.tuple(
            int(d) if isinstance(d, int) and not isinstance(d, builtins.bool) else 1
            for d in (graph.nodes[nid].shape_metadata or ())
        )
    spec = graph.input_specs.get(nid)
    if spec is not None:
        return builtins.tuple(
            int(d) if isinstance(d, int) and not isinstance(d, builtins.bool) else 1
            for d in spec.shape
        )
    return None


def _node_or_input_shape(graph: LogicalGraph, nid: str) -> tuple[int, ...]:
    """Resolve a concrete integer shape tuple for a node or input ID in `graph`.

    Args:
        graph: Target `LogicalGraph`.
        nid: Node or input identifier.

    Returns:
        tuple[int, ...]: Concrete dimension tuple, or `()` when unknown.
    """
    known = _known_shape(graph, nid)
    return known if known is not None else ()


def _ensure_primal_node_ref(
    g: LogicalGraph,
    extra_nodes: dict[str, LogicalNode],
    src_id: str,
    src_shape: tuple[int, ...],
    alias_id: str,
) -> str:
    """Ensure `src_id` refers to a `LogicalNode` carrying `shape_metadata` for VJP shape lookup.

    Args:
        g: Primal `LogicalGraph`.
        extra_nodes: Mutable dictionary of newly emitted helper nodes.
        src_id: Upstream SSA node or input identifier.
        src_shape: Concrete integer shape of `src_id`.
        alias_id: Node identifier used if an `Identity` wrapper must be inserted.

    Returns:
        str: Node identifier present in `g.nodes` or `extra_nodes`.
    """
    if src_id in g.nodes or src_id in extra_nodes:
        return src_id
    extra_nodes[alias_id] = LogicalNode(
        id=alias_id,
        op_type="Identity",
        domain="ai.onnx",
        inputs=[src_id],
        outputs=[alias_id],
        shape_metadata=src_shape,
    )
    return alias_id


def _emit_involution_transpose(
    extra_nodes: dict[str, LogicalNode],
    nid: str,
    inp_id: str,
    perm: Sequence[int],
    in_shape: tuple[int, ...],
) -> tuple[str, tuple[int, ...]]:
    """Insert a self-inverse `Transpose` node into `extra_nodes`.

    Args:
        extra_nodes: Target node mapping.
        nid: New node identifier.
        inp_id: Source input identifier.
        perm: Self-inverse permutation (`perm[perm[i]] == i`).
        in_shape: Source tensor shape `(d0, d1, d2, d3)`.

    Returns:
        tuple[str, tuple[int, ...]]: `(nid, transposed_shape)`.
    """
    out_sh = builtins.tuple(in_shape[p] for p in perm) if len(in_shape) == len(perm) else in_shape
    perm_attr: list[AttributeValue] = [int(p) for p in perm]
    extra_nodes[nid] = LogicalNode(
        id=nid,
        op_type="Transpose",
        domain="ai.onnx",
        inputs=[inp_id],
        outputs=[nid],
        attributes={"perm": perm_attr},
        shape_metadata=out_sh,
    )
    return (nid, out_sh)


def prepare_tf_graph_for_autodiff(src_graph: LogicalGraph) -> LogicalGraph:
    """Create a VJP-normalized clone of `src_graph` compatible with `grad` / `grad_proven`.

    Converts ONNX multi-input shape/slice ops (`Reshape`, `Slice`, `Unsqueeze`, `Squeeze`),
    binary `Max`/`Min`, axis-wise `Mean`/`ReduceMean`/`Sum`/`ReduceSum`, and 2-D
    `ConvGeneralDilated` nodes into exact VJP-compatible forms without mutating `src_graph`.

    Args:
        src_graph: Source `LogicalGraph` (raw traced tape graph or `ProvenGraph.graph`).

    Returns:
        LogicalGraph: VJP-normalized `LogicalGraph` clone.
    """
    g = LogicalGraph(name=src_graph.name)
    g.inputs = builtins.list(src_graph.inputs)
    g.input_specs = dict(src_graph.input_specs)
    g.outputs = builtins.list(src_graph.outputs)
    g.initializers = dict(src_graph.initializers)
    stop_ids: set[str] = set()
    for nid, orig_n in src_graph.nodes.items():
        if orig_n.op_type == "StopGradient":
            stop_ids.add(nid)
        g.nodes[nid] = LogicalNode(
            id=orig_n.id,
            op_type=orig_n.op_type,
            domain=orig_n.domain,
            inputs=builtins.list(orig_n.inputs),
            outputs=builtins.list(orig_n.outputs),
            attributes=dict(orig_n.attributes),
            shape_metadata=orig_n.shape_metadata,
            subgraphs=dict(orig_n.subgraphs),
        )

    _canonicalize_traced_tf_graph(g)
    for sid in stop_ids:
        g.nodes[sid].op_type = "StopGradient"

    extra_nodes: dict[str, LogicalNode] = {}
    for node in builtins.list(g.nodes.values()):
        if node.op_type in ("Max", "Min") and len(node.inputs) >= 2:
            node.op_type = "Maximum" if node.op_type == "Max" else "Minimum"
            continue

        if node.op_type in ("Reshape", "Squeeze", "Unsqueeze", "ExpandDims") and node.inputs:
            in_sh = _node_or_input_shape(g, node.inputs[0])
            out_sh = _node_or_input_shape(g, node.id)
            src_node_id = _ensure_primal_node_ref(
                g, extra_nodes, node.inputs[0], in_sh, f"{node.id}_resh_in"
            )
            node.op_type = "Reshape"
            node.domain = "ai.onnx"
            node.inputs = [src_node_id]
            node.attributes = {}
            node.shape_metadata = out_sh
            continue

        if node.op_type == "Slice" and len(node.inputs) == 1:
            sl_in_sh = _node_or_input_shape(g, node.inputs[0])
            raw_st = node.attributes.get("starts")
            raw_en = node.attributes.get("ends")
            raw_ax_s = node.attributes.get("axes")
            raw_sp = node.attributes.get("steps")
            if (
                len(sl_in_sh) >= 1
                and isinstance(raw_st, (builtins.list, builtins.tuple))
                and isinstance(raw_en, (builtins.list, builtins.tuple))
                and isinstance(raw_ax_s, (builtins.list, builtins.tuple))
                and isinstance(raw_sp, (builtins.list, builtins.tuple))
                and len(raw_st) == len(raw_en) == len(raw_ax_s) == len(raw_sp) == 1
                and isinstance(raw_sp[0], int)
                and raw_sp[0] != 1
            ):
                rank_s = len(sl_in_sh)
                ax_raw = int(raw_ax_s[0]) if isinstance(raw_ax_s[0], int) else 0
                st_raw = int(raw_st[0]) if isinstance(raw_st[0], int) else 0
                en_raw = int(raw_en[0]) if isinstance(raw_en[0], int) else 0
                sp_raw = int(raw_sp[0])
                norm_sax = ax_raw + rank_s if ax_raw < 0 else ax_raw
                d_src = sl_in_sh[norm_sax]
                picked = builtins.list(
                    builtins.range(*builtins.slice(st_raw, en_raw, sp_raw).indices(d_src))
                )
                k_sel = len(picked)
                need_sl_swap = norm_sax != rank_s - 1
                sl_perm = builtins.list(builtins.range(rank_s))
                if need_sl_swap:
                    sl_perm[norm_sax], sl_perm[rank_s - 1] = sl_perm[rank_s - 1], sl_perm[norm_sax]
                    sl_src_id, sl_work_sh = _emit_involution_transpose(
                        extra_nodes, f"{node.id}_sl_intr", node.inputs[0], sl_perm, sl_in_sh
                    )
                else:
                    sl_src_id = _ensure_primal_node_ref(
                        g, extra_nodes, node.inputs[0], sl_in_sh, f"{node.id}_sl_in"
                    )
                    sl_work_sh = sl_in_sh
                sl_rows = max(1, int(math.prod(sl_work_sh[:-1])))
                sl_2d_id = f"{node.id}_sl_2d"
                extra_nodes[sl_2d_id] = LogicalNode(
                    id=sl_2d_id,
                    op_type="Reshape",
                    domain="ai.onnx",
                    inputs=[sl_src_id],
                    outputs=[sl_2d_id],
                    attributes={},
                    shape_metadata=(sl_rows, d_src),
                )
                sel_mat: list[AttributeValue] = [
                    [1.0 if picked[c_i] == r_i else 0.0 for c_i in builtins.range(k_sel)]
                    for r_i in builtins.range(d_src)
                ]
                sel_cid = f"{node.id}_sl_eye"
                extra_nodes[sel_cid] = LogicalNode(
                    id=sel_cid,
                    op_type="Constant",
                    domain="ai.onnx",
                    inputs=[],
                    outputs=[sel_cid],
                    attributes={"value": sel_mat},
                    shape_metadata=(d_src, k_sel),
                )
                sl_mm_id = f"{node.id}_sl_mm"
                extra_nodes[sl_mm_id] = LogicalNode(
                    id=sl_mm_id,
                    op_type="MatMul",
                    domain="ai.onnx",
                    inputs=[sl_2d_id, sel_cid],
                    outputs=[sl_mm_id],
                    shape_metadata=(sl_rows, k_sel),
                )
                sl_unflat_sh = (*sl_work_sh[:-1], k_sel)
                if need_sl_swap:
                    sl_uf_id = f"{node.id}_sl_uf"
                    extra_nodes[sl_uf_id] = LogicalNode(
                        id=sl_uf_id,
                        op_type="Reshape",
                        domain="ai.onnx",
                        inputs=[sl_mm_id],
                        outputs=[sl_uf_id],
                        attributes={},
                        shape_metadata=sl_unflat_sh,
                    )
                    node.op_type = "Transpose"
                    node.domain = "ai.onnx"
                    node.inputs = [sl_uf_id]
                    node.attributes = {"perm": [int(p) for p in sl_perm]}
                else:
                    node.op_type = "Reshape"
                    node.domain = "ai.onnx"
                    node.inputs = [sl_mm_id]
                    node.attributes = {}
                    node.shape_metadata = sl_unflat_sh
                continue

        if node.op_type in ("ReduceMean", "ReduceSum") and node.inputs:
            in_sh = _node_or_input_shape(g, node.inputs[0])
            out_sh = _node_or_input_shape(g, node.id)
            if not in_sh:
                continue
            rank = len(in_sh)
            raw_ax = node.attributes.get("axes", node.attributes.get("axis"))
            if isinstance(raw_ax, int) and not isinstance(raw_ax, builtins.bool):
                red_axes = [raw_ax + rank if raw_ax < 0 else raw_ax]
            elif isinstance(raw_ax, (builtins.list, builtins.tuple)):
                red_axes = [
                    (int(a) + rank if int(a) < 0 else int(a)) if isinstance(a, int) else 0
                    for a in raw_ax
                ]
            else:
                red_axes = builtins.list(builtins.range(rank))
            keep_sh = builtins.tuple(1 if i in red_axes else in_sh[i] for i in builtins.range(rank))
            is_mean = node.op_type == "ReduceMean"
            need_reshape = out_sh != keep_sh
            red_attrs: dict[str, AttributeValue] = {
                "axes": [int(a) for a in red_axes],
                "keepdims": 1,
            }
            if not is_mean and not need_reshape:
                node.attributes = red_attrs
                continue

            sum_nid = f"{node.id}_ad_sumkeep"
            extra_nodes[sum_nid] = LogicalNode(
                id=sum_nid,
                op_type="ReduceSum",
                domain="ai.onnx",
                inputs=[node.inputs[0]],
                outputs=[sum_nid],
                attributes=red_attrs,
                shape_metadata=keep_sh,
            )
            cur_id = sum_nid
            if is_mean:
                denom = float(math.prod(in_sh[a] for a in red_axes)) if red_axes else 1.0
                scale_cid = f"{node.id}_ad_inv_count"
                extra_nodes[scale_cid] = LogicalNode(
                    id=scale_cid,
                    op_type="Constant",
                    domain="ai.onnx",
                    inputs=[],
                    outputs=[scale_cid],
                    attributes={"value": 1.0 / max(1.0, denom)},
                    shape_metadata=(),
                )
                if not need_reshape:
                    node.op_type = "Mul"
                    node.domain = "ai.onnx"
                    node.inputs = [sum_nid, scale_cid]
                    node.attributes = {}
                    continue
                scaled_nid = f"{node.id}_ad_scaled"
                extra_nodes[scaled_nid] = LogicalNode(
                    id=scaled_nid,
                    op_type="Mul",
                    domain="ai.onnx",
                    inputs=[sum_nid, scale_cid],
                    outputs=[scaled_nid],
                    attributes={},
                    shape_metadata=keep_sh,
                )
                cur_id = scaled_nid

            node.op_type = "Reshape"
            node.domain = "ai.onnx"
            node.inputs = [cur_id]
            node.attributes = {}
            node.shape_metadata = out_sh
            continue

        if node.op_type == "Concat" and len(node.inputs) >= 1:
            cat_out_sh = _node_or_input_shape(g, node.id)
            part_shapes = [_node_or_input_shape(g, p_in) for p_in in node.inputs]
            if len(cat_out_sh) >= 1 and all(len(psh) == len(cat_out_sh) for psh in part_shapes):
                rank_c = len(cat_out_sh)
                raw_cax = node.attributes.get("axis", 0)
                cax = (
                    int(raw_cax)
                    if isinstance(raw_cax, int) and not isinstance(raw_cax, builtins.bool)
                    else 0
                )
                norm_cax = cax + rank_c if cax < 0 else cax
                need_swap = norm_cax != rank_c - 1
                swap_perm = builtins.list(builtins.range(rank_c))
                if need_swap:
                    swap_perm[norm_cax], swap_perm[rank_c - 1] = (
                        swap_perm[rank_c - 1],
                        swap_perm[norm_cax],
                    )
                swapped_out = (
                    builtins.tuple(cat_out_sh[p] for p in swap_perm) if need_swap else cat_out_sh
                )
                total_d = swapped_out[-1]
                m_rows = max(1, int(math.prod(swapped_out[:-1])))
                col_offset = 0
                acc_2d_id: str | None = None
                for p_idx, (p_in, p_sh) in enumerate(zip(node.inputs, part_shapes, strict=False)):
                    d_i = p_sh[norm_cax]
                    if need_swap:
                        src_pid, _ = _emit_involution_transpose(
                            extra_nodes, f"{node.id}_cat_intr_{p_idx}", p_in, swap_perm, p_sh
                        )
                    else:
                        src_pid = _ensure_primal_node_ref(
                            g, extra_nodes, p_in, p_sh, f"{node.id}_cat_in_{p_idx}"
                        )
                    p2d_id = f"{node.id}_cat_p2d_{p_idx}"
                    extra_nodes[p2d_id] = LogicalNode(
                        id=p2d_id,
                        op_type="Reshape",
                        domain="ai.onnx",
                        inputs=[src_pid],
                        outputs=[p2d_id],
                        attributes={},
                        shape_metadata=(m_rows, d_i),
                    )
                    proj_mat: list[AttributeValue] = [
                        [1.0 if col == col_offset + row else 0.0 for col in builtins.range(total_d)]
                        for row in builtins.range(d_i)
                    ]
                    col_offset += d_i
                    e_cid = f"{node.id}_cat_eye_{p_idx}"
                    extra_nodes[e_cid] = LogicalNode(
                        id=e_cid,
                        op_type="Constant",
                        domain="ai.onnx",
                        inputs=[],
                        outputs=[e_cid],
                        attributes={"value": proj_mat},
                        shape_metadata=(d_i, total_d),
                    )
                    proj_nid = f"{node.id}_cat_proj_{p_idx}"
                    extra_nodes[proj_nid] = LogicalNode(
                        id=proj_nid,
                        op_type="MatMul",
                        domain="ai.onnx",
                        inputs=[p2d_id, e_cid],
                        outputs=[proj_nid],
                        shape_metadata=(m_rows, total_d),
                    )
                    if acc_2d_id is None:
                        acc_2d_id = proj_nid
                    else:
                        sum_cid = f"{node.id}_cat_add_{p_idx}"
                        extra_nodes[sum_cid] = LogicalNode(
                            id=sum_cid,
                            op_type="Add",
                            domain="ai.onnx",
                            inputs=[acc_2d_id, proj_nid],
                            outputs=[sum_cid],
                            shape_metadata=(m_rows, total_d),
                        )
                        acc_2d_id = sum_cid

                final_2d = acc_2d_id if acc_2d_id is not None else node.inputs[0]
                if need_swap:
                    unflat_id = f"{node.id}_cat_unflat"
                    extra_nodes[unflat_id] = LogicalNode(
                        id=unflat_id,
                        op_type="Reshape",
                        domain="ai.onnx",
                        inputs=[final_2d],
                        outputs=[unflat_id],
                        attributes={},
                        shape_metadata=swapped_out,
                    )
                    node.op_type = "Transpose"
                    node.domain = "ai.onnx"
                    node.inputs = [unflat_id]
                    node.attributes = {"perm": [int(p) for p in swap_perm]}
                else:
                    node.op_type = "Reshape"
                    node.domain = "ai.onnx"
                    node.inputs = [final_2d]
                    node.attributes = {}
                    node.shape_metadata = cat_out_sh
                continue

        if node.op_type in ("Add", "Sub", "Mul", "Div") and len(node.inputs) == 2:
            out_bsh = _known_shape(g, node.id)
            if out_bsh is not None and len(out_bsh) > 0:
                updated_inps = builtins.list(node.inputs)
                for slot_i in (0, 1):
                    src_in = updated_inps[slot_i]
                    in_bsh = _known_shape(g, src_in)
                    if in_bsh is not None and in_bsh != out_bsh:
                        base_src = _ensure_primal_node_ref(
                            g, extra_nodes, src_in, in_bsh, f"{node.id}_bcast_in_{slot_i}"
                        )
                        bc_nid = f"{node.id}_bcast_{slot_i}"
                        extra_nodes[bc_nid] = LogicalNode(
                            id=bc_nid,
                            op_type="BroadcastTo",
                            domain="ai.custom",
                            inputs=[base_src],
                            outputs=[bc_nid],
                            attributes={"shape": builtins.list(out_bsh)},
                            shape_metadata=out_bsh,
                        )
                        updated_inps[slot_i] = bc_nid
                node.inputs = updated_inps
            continue

        if node.op_type == "MatMul" and len(node.inputs) == 2:
            a_sh = _known_shape(g, node.inputs[0])
            b_sh = _known_shape(g, node.inputs[1])
            mm_out_sh = _known_shape(g, node.id)
            if (
                a_sh is not None
                and b_sh is not None
                and mm_out_sh is not None
                and len(a_sh) >= 3
                and len(b_sh) == 2
            ):
                m_flat = int(math.prod(a_sh[:-1]))
                k_dim = a_sh[-1]
                n_dim = b_sh[1]
                a_src = _ensure_primal_node_ref(
                    g, extra_nodes, node.inputs[0], a_sh, f"{node.id}_mm_ain"
                )
                a2d_nid = f"{node.id}_mm_a2d"
                mm2d_nid = f"{node.id}_mm_2d"
                extra_nodes[a2d_nid] = LogicalNode(
                    id=a2d_nid,
                    op_type="Reshape",
                    domain="ai.onnx",
                    inputs=[a_src],
                    outputs=[a2d_nid],
                    attributes={},
                    shape_metadata=(m_flat, k_dim),
                )
                extra_nodes[mm2d_nid] = LogicalNode(
                    id=mm2d_nid,
                    op_type="MatMul",
                    domain="ai.onnx",
                    inputs=[a2d_nid, node.inputs[1]],
                    outputs=[mm2d_nid],
                    shape_metadata=(m_flat, n_dim),
                )
                node.op_type = "Reshape"
                node.domain = "ai.onnx"
                node.inputs = [mm2d_nid]
                node.attributes = {}
                node.shape_metadata = mm_out_sh
                continue
            if (
                a_sh is not None
                and b_sh is not None
                and mm_out_sh is not None
                and len(a_sh) >= 3
                and len(b_sh) >= 3
                and a_sh[:-2] == b_sh[:-2]
            ):
                batch_sh = a_sh[:-2]
                m_dim = a_sh[-2]
                k_dim = a_sh[-1]
                n_dim = b_sh[-1]
                a_exp_sh = (*batch_sh, m_dim, k_dim, 1)
                b_exp_sh = (*batch_sh, 1, k_dim, n_dim)
                prod_sh = (*batch_sh, m_dim, k_dim, n_dim)
                sum_keep_sh = (*batch_sh, m_dim, 1, n_dim)
                a_src_b = _ensure_primal_node_ref(
                    g, extra_nodes, node.inputs[0], a_sh, f"{node.id}_bmm_ain"
                )
                b_src_b = _ensure_primal_node_ref(
                    g, extra_nodes, node.inputs[1], b_sh, f"{node.id}_bmm_bin"
                )
                a_exp_id = f"{node.id}_bmm_aexp"
                b_exp_id = f"{node.id}_bmm_bexp"
                a_bc_id = f"{node.id}_bmm_abc"
                b_bc_id = f"{node.id}_bmm_bbc"
                prod_id = f"{node.id}_bmm_prod"
                sum_id = f"{node.id}_bmm_sum"
                extra_nodes[a_exp_id] = LogicalNode(
                    id=a_exp_id,
                    op_type="Reshape",
                    domain="ai.onnx",
                    inputs=[a_src_b],
                    outputs=[a_exp_id],
                    attributes={},
                    shape_metadata=a_exp_sh,
                )
                extra_nodes[b_exp_id] = LogicalNode(
                    id=b_exp_id,
                    op_type="Reshape",
                    domain="ai.onnx",
                    inputs=[b_src_b],
                    outputs=[b_exp_id],
                    attributes={},
                    shape_metadata=b_exp_sh,
                )
                extra_nodes[a_bc_id] = LogicalNode(
                    id=a_bc_id,
                    op_type="BroadcastTo",
                    domain="ai.custom",
                    inputs=[a_exp_id],
                    outputs=[a_bc_id],
                    attributes={"shape": builtins.list(prod_sh)},
                    shape_metadata=prod_sh,
                )
                extra_nodes[b_bc_id] = LogicalNode(
                    id=b_bc_id,
                    op_type="BroadcastTo",
                    domain="ai.custom",
                    inputs=[b_exp_id],
                    outputs=[b_bc_id],
                    attributes={"shape": builtins.list(prod_sh)},
                    shape_metadata=prod_sh,
                )
                extra_nodes[prod_id] = LogicalNode(
                    id=prod_id,
                    op_type="Mul",
                    domain="ai.onnx",
                    inputs=[a_bc_id, b_bc_id],
                    outputs=[prod_id],
                    shape_metadata=prod_sh,
                )
                extra_nodes[sum_id] = LogicalNode(
                    id=sum_id,
                    op_type="ReduceSum",
                    domain="ai.onnx",
                    inputs=[prod_id],
                    outputs=[sum_id],
                    attributes={"axes": [len(batch_sh) + 1], "keepdims": 1},
                    shape_metadata=sum_keep_sh,
                )
                node.op_type = "Reshape"
                node.domain = "ai.onnx"
                node.inputs = [sum_id]
                node.attributes = {}
                node.shape_metadata = mm_out_sh
                continue

        if node.op_type == "ConvGeneralDilated" and len(node.inputs) >= 2:
            raw_cfg = node.attributes.get("config")
            in_sh = _node_or_input_shape(g, node.inputs[0])
            w_sh = _node_or_input_shape(g, node.inputs[1])
            out_sh = _node_or_input_shape(g, node.id)
            if isinstance(raw_cfg, ConvConfig) and len(in_sh) == 4 and len(w_sh) == 4:
                dnums_seq = (
                    raw_cfg.dimension_numbers
                    if isinstance(raw_cfg.dimension_numbers, (builtins.tuple, builtins.list))
                    and len(raw_cfg.dimension_numbers) >= 3
                    else ((0, 3, 1, 2), (3, 2, 0, 1), (0, 3, 1, 2))
                )
                lhs_nhwc = (
                    dnums_seq[0] == "NHWC"
                    or dnums_seq[0] == (0, 3, 1, 2)
                    or dnums_seq[0] == [0, 3, 1, 2]
                )
                rhs_hwio = (
                    dnums_seq[1] == "HWIO"
                    or dnums_seq[1] == (3, 2, 0, 1)
                    or dnums_seq[1] == [3, 2, 0, 1]
                )
                out_nhwc = (
                    dnums_seq[2] == "NHWC"
                    or dnums_seq[2] == (0, 3, 1, 2)
                    or dnums_seq[2] == [0, 3, 1, 2]
                )

                if lhs_nhwc:
                    x_t1, sh_t1 = _emit_involution_transpose(
                        extra_nodes, f"{node.id}_x_inv1", node.inputs[0], (0, 3, 2, 1), in_sh
                    )
                    x_nchw, _ = _emit_involution_transpose(
                        extra_nodes, f"{node.id}_x_inv2", x_t1, (0, 1, 3, 2), sh_t1
                    )
                else:
                    x_nchw = f"{node.id}_x_id"
                    extra_nodes[x_nchw] = LogicalNode(
                        id=x_nchw,
                        op_type="Identity",
                        domain="ai.onnx",
                        inputs=[node.inputs[0]],
                        outputs=[x_nchw],
                        shape_metadata=in_sh,
                    )

                if rhs_hwio:
                    w_t1, w_sh1 = _emit_involution_transpose(
                        extra_nodes, f"{node.id}_w_inv1", node.inputs[1], (3, 2, 1, 0), w_sh
                    )
                    w_oihw, _ = _emit_involution_transpose(
                        extra_nodes, f"{node.id}_w_inv2", w_t1, (0, 1, 3, 2), w_sh1
                    )
                else:
                    w_oihw = f"{node.id}_w_id"
                    extra_nodes[w_oihw] = LogicalNode(
                        id=w_oihw,
                        op_type="Identity",
                        domain="ai.onnx",
                        inputs=[node.inputs[1]],
                        outputs=[w_oihw],
                        shape_metadata=w_sh,
                    )

                s_list: list[AttributeValue] = [int(s) for s in (raw_cfg.window_strides or (1, 1))]
                d_list: list[AttributeValue] = [int(d) for d in (raw_cfg.rhs_dilation or (1, 1))]
                pad_attr: AttributeValue = (
                    raw_cfg.padding if isinstance(raw_cfg.padding, str) else "VALID"
                )
                grp_int = int(raw_cfg.feature_group_count)
                nchw_out_sh = (
                    (out_sh[0], out_sh[3], out_sh[1], out_sh[2])
                    if out_nhwc and len(out_sh) == 4
                    else out_sh
                )
                conv_attrs: dict[str, AttributeValue] = {
                    "strides": s_list,
                    "padding": pad_attr,
                    "dilations": d_list,
                    "groups": grp_int,
                }
                if not out_nhwc:
                    node.op_type = "Conv2D"
                    node.domain = "ai.custom"
                    node.inputs = [x_nchw, w_oihw]
                    node.attributes = conv_attrs
                    continue

                conv_nid = f"{node.id}_conv2d_nchw"
                extra_nodes[conv_nid] = LogicalNode(
                    id=conv_nid,
                    op_type="Conv2D",
                    domain="ai.custom",
                    inputs=[x_nchw, w_oihw],
                    outputs=[conv_nid],
                    attributes=conv_attrs,
                    shape_metadata=nchw_out_sh,
                )
                y_t1, y_sh1 = _emit_involution_transpose(
                    extra_nodes, f"{node.id}_y_inv1", conv_nid, (0, 1, 3, 2), nchw_out_sh
                )
                node.op_type = "Transpose"
                node.domain = "ai.onnx"
                node.inputs = [y_t1]
                node.attributes = {"perm": [0, 3, 2, 1]}
                node.shape_metadata = (y_sh1[0], y_sh1[3], y_sh1[2], y_sh1[1])

    g.nodes.update(extra_nodes)
    return g


def _compute_raw_symbolic_grad(
    graph: LogicalGraph,
    target_id: str,
    wrt_id: str,
    source: Tensor,
    cotangent_id: str | None = None,
    unconnected_gradients: str | TensorOperand = "none",
) -> tuple[Tensor | None, LogicalGraph, str | None]:
    """Differentiate `target_id` wrt `wrt_id` on `graph` using symbolic VJP rules.

    Args:
        graph: Traced forward `LogicalGraph`.
        target_id: Output node ID to differentiate.
        wrt_id: Source node ID with respect to which differentiation is performed.
        source: Source `Tensor` or `Variable` instance.
        cotangent_id: Optional cotangent node ID for `target_id`.
        unconnected_gradients: `'none'` or `'zero'` behavior for disconnected nodes.

    Returns:
        tuple[Tensor | None, LogicalGraph, str | None]: `(grad_tensor, grad_graph, grad_out_id)`.
    """
    mode = _normalize_unconnected_gradients(unconnected_gradients)
    ad_graph = prepare_tf_graph_for_autodiff(graph)
    eff_target_id = target_id
    if eff_target_id not in ad_graph.nodes and eff_target_id in ad_graph.inputs:
        alias_id = f"target_identity_{uuid.uuid4().hex[:6]}"
        spec_obj = ad_graph.input_specs.get(eff_target_id)
        alias_shape = (
            builtins.tuple(int(d) if isinstance(d, int) else 0 for d in spec_obj.shape)
            if spec_obj is not None
            else ()
        )
        ad_graph.nodes[alias_id] = LogicalNode(
            id=alias_id,
            op_type="Identity",
            domain="ai.onnx",
            inputs=[eff_target_id],
            outputs=[alias_id],
            shape_metadata=alias_shape,
        )
        eff_target_id = alias_id

    cot_map: dict[str, str] | None = (
        {eff_target_id: cotangent_id} if cotangent_id is not None else None
    )
    grad_graph = _symbolic_grad(ad_graph, [wrt_id], eff_target_id, cotangent_id=cot_map)
    _CUSTOM_GRAD_RECORDS.pop(id(grad_graph), None)
    feeds = dict(_GRAPH_INPUT_FEEDS.get(id(graph), {}))
    _GRAPH_INPUT_FEEDS[id(grad_graph)] = dict(feeds)
    grad_out_id = grad_graph.outputs[0] if grad_graph.outputs else None

    if grad_out_id is None or grad_out_id.startswith("grad_zero"):
        if mode == "zero":
            return (_zero_like_source(source), grad_graph, grad_out_id)
        return (None, grad_graph, grad_out_id)

    prev_tracing = _tracer.is_tracing
    _tracer.is_tracing = False
    try:
        evaluated = evaluate_graph(grad_graph, feeds, backend=_TfGraphEvalBackend)
    finally:
        _tracer.is_tracing = prev_tracing

    raw_val = evaluated.get(grad_out_id, 0.0)
    return (_materialize_evaluated_grad(raw_val, source), grad_graph, grad_out_id)


def _invoke_custom_grad_fn(
    grad_fn: GradFnProtocol,
    upstream_dy: Tensor,
    variables: list[Variable],
) -> tuple[list[TensorOperand], list[TensorOperand]]:
    """Invoke `grad_fn(upstream_dy)` or `grad_fn(upstream_dy, variables=...)` based on signature.

    Args:
        grad_fn: Custom gradient callback.
        upstream_dy: Upstream cotangent tensor.
        variables: Watched `Variable`s associated with the forward call.

    Returns:
        tuple[list[TensorOperand], list[TensorOperand]]: `(input_grads, variable_grads)`.
    """
    sig = inspect.signature(grad_fn)
    has_vars_param = "variables" in sig.parameters or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    )
    if has_vars_param and variables:
        raw_cg = grad_fn(upstream_dy, variables=variables)
        in_part, var_part = (
            (raw_cg[0], raw_cg[1])
            if isinstance(raw_cg, builtins.tuple) and len(raw_cg) == 2
            else (raw_cg, [])
        )
        in_list = (
            builtins.list(in_part)
            if isinstance(in_part, (builtins.list, builtins.tuple))
            else [in_part]
        )
        var_list = (
            builtins.list(var_part)
            if isinstance(var_part, (builtins.list, builtins.tuple))
            else [var_part]
        )
        return (in_list, var_list)

    raw_cg = grad_fn(upstream_dy)
    cg_items: list[TensorOperand] = (
        builtins.list(raw_cg) if isinstance(raw_cg, (builtins.list, builtins.tuple)) else [raw_cg]
    )
    return (cg_items, [])


def _compute_single_grad(
    graph: LogicalGraph,
    target_id: str,
    wrt_id: str,
    source: Tensor,
    cotangent_id: str | None = None,
    unconnected_gradients: str | TensorOperand = "none",
) -> tuple[Tensor | None, LogicalGraph, str | None]:
    """Differentiate `target_id` with respect to `wrt_id` on `graph` including `@custom_gradient`s.

    Args:
        graph: Traced forward `LogicalGraph`.
        target_id: Output node ID to differentiate.
        wrt_id: Source node ID with respect to which differentiation is performed.
        source: Source `Tensor` or `Variable` instance.
        cotangent_id: Optional cotangent node ID for `target_id`.
        unconnected_gradients: `'none'` or `'zero'` behavior for disconnected nodes.

    Returns:
        tuple[Tensor | None, LogicalGraph, str | None]: `(grad_tensor, grad_graph, grad_out_id)`.

    Raises:
        ValueError: If `unconnected_gradients` is not `'none'` or `'zero'`.
    """
    mode = _normalize_unconnected_gradients(unconnected_gradients)

    records = _CUSTOM_GRAD_RECORDS.get(id(graph), [])
    custom_parts: list[Tensor] = []
    for rec in records:
        if target_id == rec.out_node_id:
            if cotangent_id is not None and cotangent_id in graph.nodes:
                cot_attr = graph.nodes[cotangent_id].attributes.get("value", 1.0)
                upstream_dy = _materialize_evaluated_grad(
                    as_operand(cot_attr),
                    rec.out_tensor,
                )
            else:
                upstream_dy = _ones_like_source(rec.out_tensor)
        else:
            dy_opt, _, _ = _compute_raw_symbolic_grad(
                graph,
                target_id,
                rec.out_node_id,
                rec.out_tensor,
                cotangent_id=cotangent_id,
                unconnected_gradients="zero",
            )
            upstream_dy = dy_opt or _zero_like_source(rec.out_tensor)

        prev_tracing = _tracer.is_tracing
        _tracer.is_tracing = False
        try:
            cg_items, var_items = _invoke_custom_grad_fn(
                rec.grad_fn,
                upstream_dy,
                rec.variables,
            )
            for inp_t, inp_nid, cg_val in zip(
                rec.in_tensors,
                rec.in_node_ids,
                cg_items,
                strict=False,
            ):
                cg_tensor = _materialize_evaluated_grad(as_operand(cg_val), inp_t)
                if inp_nid == wrt_id:
                    custom_parts.append(cg_tensor)
                else:
                    sub_cot_id = _add_cotangent_node(graph, cg_tensor)
                    contrib, _, _ = _compute_raw_symbolic_grad(
                        graph,
                        inp_nid,
                        wrt_id,
                        source,
                        cotangent_id=sub_cot_id,
                        unconnected_gradients="zero",
                    )
                    custom_parts.append(contrib or _zero_like_source(source))
            for var_obj, var_grad_val in zip(rec.variables, var_items, strict=False):
                if var_obj is source:
                    custom_parts.append(
                        _materialize_evaluated_grad(as_operand(var_grad_val), var_obj)
                    )
        finally:
            _tracer.is_tracing = prev_tracing

    prev_tracing = _tracer.is_tracing
    _tracer.is_tracing = False
    saved_ops: list[tuple[LogicalNode, str]] = []
    for rec in records:
        node_obj = graph.nodes[rec.out_node_id]
        saved_ops.append((node_obj, node_obj.op_type))
        node_obj.op_type = "StopGradient"
    try:
        base_grad, grad_graph, grad_out_id = _compute_raw_symbolic_grad(
            graph,
            target_id,
            wrt_id,
            source,
            cotangent_id=cotangent_id,
            unconnected_gradients="none" if custom_parts else mode,
        )
    finally:
        for node_obj, orig_op in saved_ops:
            node_obj.op_type = orig_op
        _tracer.is_tracing = prev_tracing

    if custom_parts:
        prev_tracing = _tracer.is_tracing
        _tracer.is_tracing = False
        try:
            custom_total: Tensor = functools.reduce(operator.add, custom_parts)
            combined = custom_total if base_grad is None else (base_grad + custom_total)
        finally:
            _tracer.is_tracing = prev_tracing
        return (combined, grad_graph, grad_out_id)
    return (base_grad, grad_graph, grad_out_id)


def _iter_shape_indices(shape: tuple[int, ...]) -> list[tuple[int, ...]]:
    """Return all multi-indices for a tensor shape.

    Args:
        shape: Tuple of non-negative dimension sizes.

    Returns:
        list[tuple[int, ...]]: Cartesian product of dimension indices.
    """
    return list(itertools.product(*(range(d) for d in shape)))


def _unit_basis_tensor(
    shape: tuple[int, ...],
    index: tuple[int, ...],
    dtype: TensorOperand,
) -> Tensor:
    """Create a tensor of `shape` with `1.0` at `index` and `0.0` elsewhere.

    Args:
        shape: Target tensor shape.
        index: Multi-index at which to place `1.0`.
        dtype: Target tensor `DType`.

    Returns:
        Tensor: Unit basis tensor.
    """
    prev_tracing = _tracer.is_tracing
    _tracer.is_tracing = False
    try:
        flat_vals = [1.0 if idx == index else 0.0 for idx in _iter_shape_indices(shape)]
        reshaped = _k_ops.reshape(_to_tensor(flat_vals, dtype=dtype), shape)
        return _wrap_tensor(reshaped)
    finally:
        _tracer.is_tracing = prev_tracing


def _batched_unit_basis_tensor(
    shape: tuple[int, ...],
    inner_index: tuple[int, ...],
    dtype: TensorOperand,
) -> Tensor:
    """Create a batched tensor of `shape` with `1.0` at `[b, *inner_index]` for all `b`.

    Args:
        shape: Full target tensor shape `(batch_size, *inner_shape)`.
        inner_index: Multi-index within `inner_shape`.
        dtype: Target tensor `DType`.

    Returns:
        Tensor: Batched unit basis tensor.
    """
    prev_tracing = _tracer.is_tracing
    _tracer.is_tracing = False
    try:
        batch_size = shape[0]
        inner_vals = [1.0 if idx == inner_index else 0.0 for idx in _iter_shape_indices(shape[1:])]
        flat_vals = inner_vals * batch_size
        reshaped = _k_ops.reshape(_to_tensor(flat_vals, dtype=dtype), shape)
        return _wrap_tensor(reshaped)
    finally:
        _tracer.is_tracing = prev_tracing


class GradientTape:
    """Record operations for automatic differentiation."""

    def __init__(
        self,
        persistent: builtins.bool = False,
        watch_accessed_variables: builtins.bool = True,
    ) -> None:
        """Initialize a `GradientTape`.

        Args:
            persistent: Whether the tape can be used to compute multiple gradients.
            watch_accessed_variables: Whether to automatically watch accessed variables.
        """
        self.persistent = persistent
        self._watch_accessed_variables = watch_accessed_variables
        self.watched: list[Tensor | TensorOperand] = []
        self._tape: TracerTape = TracerTape()
        self._graph: LogicalGraph = LogicalGraph(name="GradientTape")
        self._constant_cache: dict[int, str] = {}
        self._prev_tracer_graph: LogicalGraph | None = None
        self._prev_is_tracing: builtins.bool = False
        self._used: builtins.bool = False

    def __enter__(self) -> GradientTape:
        """Enter the `GradientTape` recording context and push a local `LogicalGraph` frame.

        Returns:
            GradientTape: Active tape instance (`self`).
        """
        self._prev_tracer_graph = _tracer.active_graph
        self._prev_is_tracing = _tracer.is_tracing

        self._tape = TracerTape()
        self._graph = self._tape.start_tracing("GradientTape")
        _CUSTOM_GRAD_RECORDS.pop(id(self._graph), None)
        _GRAPH_INPUT_FEEDS.pop(id(self._graph), None)
        self._constant_cache = _tracer.constant_cache

        parent_graph = _TAPE_STACK[-1]._graph if _TAPE_STACK else self._prev_tracer_graph
        if parent_graph is not None:
            self._graph.nodes.update(parent_graph.nodes)
            self._graph.inputs = builtins.list(parent_graph.inputs)
            self._graph.input_specs.update(parent_graph.input_specs)
            _GRAPH_INPUT_FEEDS.setdefault(id(self._graph), {}).update(
                _GRAPH_INPUT_FEEDS.get(id(parent_graph), {})
            )
        for parent_tape in _TAPE_STACK:
            self_gid = id(self._graph)
            watched_tensors = [w for w in parent_tape.watched if isinstance(w, Tensor)]
            for w in watched_tensors:
                w._traced_node_ids[self_gid] = str(_resolve_node_id(w, parent_tape._graph))

        _TAPE_STACK.append(self)
        _tracer.active_graph = self._graph
        _tracer.is_tracing = True
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        """Exit the `GradientTape` recording context and pop the tape frame.

        Args:
            exc_type: Exception type if raised, else None.
            exc_val: Exception value if raised, else None.
            exc_tb: Traceback if raised, else None.
        """
        del exc_type, exc_val, exc_tb
        _TAPE_STACK.pop()
        self._constant_cache = dict(_tracer.constant_cache)
        self._tape.stop_tracing()
        if _TAPE_STACK:
            parent_tape = _TAPE_STACK[-1]
            parent_tape._graph.nodes.update(self._graph.nodes)
            for s_in in self._graph.inputs:
                if s_in not in parent_tape._graph.inputs:
                    parent_tape._graph.inputs.append(s_in)
            parent_tape._graph.input_specs.update(self._graph.input_specs)
            _GRAPH_INPUT_FEEDS.setdefault(id(parent_tape._graph), {}).update(
                _GRAPH_INPUT_FEEDS.get(id(self._graph), {})
            )
            _CUSTOM_GRAD_RECORDS.setdefault(id(parent_tape._graph), []).extend(
                _CUSTOM_GRAD_RECORDS.get(id(self._graph), [])
            )
            _tracer.active_graph = parent_tape._graph
            _tracer.is_tracing = True
        else:
            _tracer.active_graph = self._prev_tracer_graph
            _tracer.is_tracing = self._prev_is_tracing

    def watch(self, tensor: Tensor | TensorOperand) -> None:
        """Ensure that `tensor` is being traced by this tape.

        Args:
            tensor: A `Tensor` or `Variable` to watch.
        """
        if all(w is not tensor for w in self.watched):
            self.watched.append(tensor)
        if isinstance(tensor, Tensor):
            prev_graph = _tracer.active_graph
            prev_tracing = _tracer.is_tracing
            _tracer.active_graph = self._graph
            _tracer.is_tracing = True
            try:
                _to_tensor(tensor)
            finally:
                _tracer.active_graph = prev_graph
                _tracer.is_tracing = prev_tracing
            self_gid = id(self._graph)
            if self_gid in tensor._traced_node_ids:
                nid = tensor._traced_node_ids[self_gid]
                if nid in self._graph.nodes:
                    node = self._graph.nodes[nid]
                    for active_tape in _TAPE_STACK:
                        active_gid = id(active_tape._graph)
                        tensor._traced_node_ids.setdefault(active_gid, nid)
                        active_tape._graph.nodes.setdefault(nid, node)
                else:
                    feed_map = _GRAPH_INPUT_FEEDS.get(self_gid, {})
                    for active_tape in _TAPE_STACK:
                        active_gid = id(active_tape._graph)
                        tensor._traced_node_ids.setdefault(active_gid, nid)
                        if nid not in active_tape._graph.inputs:
                            active_tape._graph.inputs.append(nid)
                        active_tape._graph.input_specs.update(self._graph.input_specs)
                        _GRAPH_INPUT_FEEDS.setdefault(active_gid, {}).update(feed_map)

    def watched_variables(self) -> builtins.tuple[Variable, ...]:
        """Return variables watched by this tape in order of construction/watching.

        Returns:
            tuple[Variable, ...]: Tuple of watched `Variable` instances.
        """
        return builtins.tuple(v for v in self.watched if isinstance(v, Variable))

    def reset(self) -> None:
        """Clear all state and operations recorded in this `GradientTape`."""
        self.watched.clear()
        self._constant_cache = {}
        _CUSTOM_GRAD_RECORDS.pop(id(self._graph), None)
        _GRAPH_INPUT_FEEDS.pop(id(self._graph), None)
        self._graph = LogicalGraph(name="GradientTape")
        self._used = False
        if _TAPE_STACK and _TAPE_STACK[-1] is self:
            _tracer.active_graph = self._graph

    def _compute_grad_for_leaf(
        self,
        target_id: str,
        s: Tensor | TensorOperand,
        cotangent_id: str | None,
        mode: str,
    ) -> Tensor | None:
        """Compute the gradient of `target_id` with respect to a single leaf source `s`.

        Args:
            target_id: Target node ID in `self._graph`.
            s: Leaf source `Tensor` or `Variable`.
            cotangent_id: Optional cotangent node ID.
            mode: Normalized unconnected gradient mode (`'none'` or `'zero'`).

        Returns:
            Tensor | None: Gradient tensor for `s`, or `None`.
        """
        if not isinstance(s, Tensor):
            return None
        wrt_id = _resolve_node_id(s, self._graph)
        if wrt_id is None and s._tensor is not None:
            wrt_id = self._constant_cache.get(id(s._tensor.data))
        if wrt_id is None or (wrt_id not in self._graph.nodes and wrt_id not in self._graph.inputs):
            return _zero_like_source(s) if mode == "zero" else None
        g_tensor, grad_graph, grad_out_id = _compute_single_grad(
            self._graph,
            target_id,
            wrt_id,
            s,
            cotangent_id=cotangent_id,
            unconnected_gradients=mode,
        )
        if g_tensor is not None and grad_out_id is not None and _TAPE_STACK:
            self_feeds = _GRAPH_INPUT_FEEDS.get(id(self._graph), {})
            for active_tape in _TAPE_STACK:
                active_tape._graph.nodes.update(grad_graph.nodes)
                active_tape._graph.inputs = builtins.list(
                    dict.fromkeys([*active_tape._graph.inputs, *grad_graph.inputs])
                )
                active_tape._graph.input_specs.update(grad_graph.input_specs)
                _GRAPH_INPUT_FEEDS.setdefault(id(active_tape._graph), {}).update(self_feeds)
                g_tensor._traced_node_ids[id(active_tape._graph)] = grad_out_id
        return g_tensor

    def gradient(
        self,
        target: Tensor | None,
        sources: Tensor
        | Sequence[Tensor | TensorOperand]
        | Mapping[str, Tensor | TensorOperand]
        | TensorOperand,
        output_gradients: Tensor | Sequence[Tensor] | None = None,
        unconnected_gradients: str | TensorOperand = "none",
    ) -> Tensor | list[Tensor | None] | tuple[Tensor | None, ...] | dict[str, Tensor | None] | None:
        """Compute the gradient using operations recorded in context of this tape.

        Args:
            target: Target `Tensor` to differentiate.
            sources: Single `Tensor`/`Variable`, sequence, or mapping of `Tensor`s/`Variable`s.
            output_gradients: Optional initial cotangent `Tensor` for `target`.
            unconnected_gradients: How to handle unconnected gradients (`'none'` or `'zero'`).

        Returns:
            Tensor | list[Tensor | None] | tuple[Tensor | None, ...] | dict[str, Tensor | None] | None:
                Computed gradient(s) matching the structure of `sources`.

        Raises:
            RuntimeError: If called more than once on a non-persistent tape.
            ValueError: If `target` was not created during the tape's recording or
                `unconnected_gradients` is invalid.
        """
        if self._used and not self.persistent:
            raise RuntimeError(
                "A non-persistent GradientTape can only be used to compute one set of gradients "
                "(or jacobians)"
            )
        if not self.persistent:
            self._used = True

        mode = _normalize_unconnected_gradients(unconnected_gradients)

        if target is None:
            return None

        target_id = _resolve_node_id(target, self._graph)
        if target_id is None or (
            target_id not in self._graph.nodes and target_id not in self._graph.inputs
        ):
            raise ValueError("Target was not created during the tape's recording.")

        cotangent_id: str | None = None
        if output_gradients is not None:
            og_tensor = (
                output_gradients[0]
                if isinstance(output_gradients, Sequence) and output_gradients
                else output_gradients
            )
            if isinstance(og_tensor, Tensor) and og_tensor._tensor is not None:
                cotangent_id = _add_cotangent_node(self._graph, og_tensor)

        if isinstance(sources, Mapping):
            return {
                str(k): self._compute_grad_for_leaf(target_id, v, cotangent_id, mode)
                for k, v in sources.items()
            }
        if isinstance(sources, builtins.tuple):
            return builtins.tuple(
                self._compute_grad_for_leaf(target_id, s, cotangent_id, mode) for s in sources
            )
        if isinstance(sources, builtins.list):
            return [self._compute_grad_for_leaf(target_id, s, cotangent_id, mode) for s in sources]
        return self._compute_grad_for_leaf(target_id, sources, cotangent_id, mode)

    def jacobian(
        self,
        target: Tensor | TensorOperand,
        sources: Tensor | Sequence[Tensor | TensorOperand] | TensorOperand,
        experimental_use_pfor: builtins.bool = True,
        unconnected_gradients: str = "none",
    ) -> Tensor | list[Tensor | None] | None:
        """Compute the Jacobian of `target` with respect to `sources` (shape `target.shape + source.shape`).

        Args:
            target: Tensor to be differentiated.
            sources: A Tensor or sequence of Tensors or Variables.
            experimental_use_pfor: Whether to use vectorized pfor evaluation.
            unconnected_gradients: How to handle unconnected gradients (`'none'` or `'zero'`).

        Returns:
            Tensor | list[Tensor | None] | None: Jacobian tensor(s) of shape `target.shape + source.shape`.
        """
        if not isinstance(target, Tensor):
            return None
        if not target.shape:
            grad_res = self.gradient(
                target,
                sources,
                unconnected_gradients=unconnected_gradients,
            )
            if isinstance(grad_res, builtins.tuple):
                return list(grad_res)
            if isinstance(grad_res, Mapping):
                return list(grad_res.values())
            return grad_res

        was_persistent = self.persistent
        self.persistent = True
        try:
            is_single = not isinstance(sources, (builtins.list, builtins.tuple))
            sources_list: list[Tensor | TensorOperand] = (
                builtins.list(sources)
                if isinstance(sources, (builtins.list, builtins.tuple))
                else [sources]
            )
            target_indices = _iter_shape_indices(target.shape)
            basis_tensors = [
                _unit_basis_tensor(target.shape, idx, target.dtype) for idx in target_indices
            ]
            if not experimental_use_pfor:
                basis_tensors = list(basis_tensors)

            jac_out: list[Tensor | None] = []
            for s in sources_list:
                if not isinstance(s, Tensor):
                    jac_out.append(None)
                    continue
                slice_grads: list[Tensor | None] = []
                for basis in basis_tensors:
                    g_slice = self.gradient(
                        target,
                        s,
                        output_gradients=basis,
                        unconnected_gradients=unconnected_gradients,
                    )
                    slice_grads.append(g_slice if isinstance(g_slice, Tensor) else None)

                if all(g is None for g in slice_grads):
                    jac_out.append(None)
                else:
                    prev_tracing = _tracer.is_tracing
                    _tracer.is_tracing = False
                    try:
                        filled = [
                            _to_tensor(g if g is not None else _zero_like_source(s))
                            for g in slice_grads
                        ]
                        stacked = _k_ops.stack(filled, axis=0)
                        reshaped = _k_ops.reshape(stacked, target.shape + s.shape)
                        jac_out.append(_wrap_tensor(reshaped))
                    finally:
                        _tracer.is_tracing = prev_tracing
        finally:
            self.persistent = was_persistent
            if not was_persistent:
                self._used = True

        return jac_out[0] if is_single else jac_out

    def batch_jacobian(
        self,
        target: Tensor | TensorOperand,
        sources: Tensor | Sequence[Tensor | TensorOperand] | TensorOperand,
        unconnected_gradients: str = "none",
        experimental_use_pfor: builtins.bool = True,
    ) -> Tensor | list[Tensor | None] | None:
        """Compute and assemble the batch Jacobian of `target` with respect to `sources`.

        Args:
            target: A tensor with shape `[b, y1, ..., y_n]`.
            sources: A tensor or sequence of tensors with shape `[b, x1, ..., x_m]`.
            unconnected_gradients: How to handle unconnected gradients (`'none'` or `'zero'`).
            experimental_use_pfor: Whether to use pfor for computing the Jacobian.

        Returns:
            Tensor | list[Tensor | None] | None: Batch Jacobian tensor(s) of shape `[b, y1, ..., y_n, x1, ..., x_m]`.
        """
        if not isinstance(target, Tensor):
            return None
        is_single = not isinstance(sources, (builtins.list, builtins.tuple))
        sources_list: list[Tensor | TensorOperand] = (
            builtins.list(sources)
            if isinstance(sources, (builtins.list, builtins.tuple))
            else [sources]
        )

        was_persistent = self.persistent
        self.persistent = True
        try:
            batch_out: list[Tensor | None] = []
            for s_val in sources_list:
                if not isinstance(s_val, Tensor):
                    batch_out.append(None)
                    continue
                if len(target.shape) < 2 or len(s_val.shape) < 2:
                    g_scalar = self.gradient(
                        target,
                        s_val,
                        unconnected_gradients=unconnected_gradients,
                    )
                    batch_out.append(g_scalar if isinstance(g_scalar, Tensor) else None)
                    continue

                batch_size = target.shape[0]
                target_inner = target.shape[1:]
                source_inner = s_val.shape[1:]
                inner_indices = _iter_shape_indices(target_inner)
                basis_list = [
                    _batched_unit_basis_tensor(target.shape, idx, target.dtype)
                    for idx in inner_indices
                ]
                if not experimental_use_pfor:
                    basis_list = list(basis_list)

                slice_grads: list[Tensor | None] = []
                for basis in basis_list:
                    g_slice = self.gradient(
                        target,
                        s_val,
                        output_gradients=basis,
                        unconnected_gradients=unconnected_gradients,
                    )
                    slice_grads.append(g_slice if isinstance(g_slice, Tensor) else None)

                if all(g is None for g in slice_grads):
                    batch_out.append(None)
                else:
                    prev_tracing = _tracer.is_tracing
                    _tracer.is_tracing = False
                    try:
                        filled = [
                            _to_tensor(g if g is not None else _zero_like_source(s_val))
                            for g in slice_grads
                        ]
                        stacked = _k_ops.stack(filled, axis=1)
                        out_shape = (batch_size, *target_inner, *source_inner)
                        reshaped = _k_ops.reshape(stacked, out_shape)
                        batch_out.append(_wrap_tensor(reshaped))
                    finally:
                        _tracer.is_tracing = prev_tracing
        finally:
            self.persistent = was_persistent
            if not was_persistent:
                self._used = True

        return batch_out[0] if is_single else batch_out


def stop_gradient(
    input: Tensor | TensorOperand,
    name: str | None = None,
) -> Tensor:
    """Stop gradient computation through `input`.

    Args:
        input: Tensor to detach from gradient recording.
        name: Optional operation name.

    Returns:
        Tensor: Detached `Tensor` with identical value.
    """
    del name
    prev_tracing = _tracer.is_tracing
    _tracer.is_tracing = False
    try:
        return _wrap_tensor(_ops.stop_gradient(_to_tensor(input)))
    finally:
        _tracer.is_tracing = prev_tracing


def custom_gradient(
    f: Callable[_P, _CustomGradOut] | None = None,
) -> Callable[_P, Tensor]:
    """Decorator to define a function with a custom gradient.

    Args:
        f: Function `f(*args)` returning either `(y, grad_fn)` or `y`.

    Returns:
        Callable[_P, Tensor]: Wrapped primal function (or decorator factory when `f` is `None`).
    """

    def _decorate(fn: Callable[_P, _CustomGradOut]) -> Callable[_P, Tensor]:
        """Wrap `fn` so calling it returns the primal output `Tensor` and registers `grad_fn`.

        Args:
            fn: Target custom-gradient function.

        Returns:
            Callable[_P, Tensor]: Wrapped primal function.
        """

        @functools.wraps(fn)
        def _wrapped(*args: _P.args, **kwargs: _P.kwargs) -> Tensor:
            """Invoke `fn`, extract the forward output tensor, and record `grad_fn` on active tapes.

            Args:
                *args: Positional arguments.
                **kwargs: Keyword arguments.

            Returns:
                Tensor: Primal forward output tensor.
            """
            was_tracing = _tracer.is_tracing
            active_graph = _tracer.active_graph
            in_tensors: list[Tensor] = []
            in_node_ids: list[str] = []

            if was_tracing and active_graph is not None:
                tensor_args = [a for a in args if isinstance(a, Tensor)]
                for a in tensor_args:
                    _to_tensor(a)
                    in_tensors.append(a)
                    in_node_ids.append(str(_resolve_node_id(a, active_graph)))

            out = fn(*args, **kwargs)
            if isinstance(out, builtins.tuple):
                y_tensor = _wrap_tensor(out[0])
                grad_fn = out[1]
            else:
                y_tensor = _wrap_tensor(out)
                grad_fn = None

            if was_tracing and active_graph is not None and grad_fn is not None and in_tensors:
                _to_tensor(y_tensor)
                out_nid = str(_resolve_node_id(y_tensor, active_graph))
                watched_vars: list[Variable] = []
                for tape_obj in _TAPE_STACK:
                    for w_var in tape_obj.watched_variables():
                        if all(w_var is not existing for existing in watched_vars) and all(
                            w_var is not inp_arg for inp_arg in in_tensors
                        ):
                            watched_vars.append(w_var)
                record = _CustomGradRecord(
                    out_node_id=out_nid,
                    out_tensor=y_tensor,
                    in_tensors=in_tensors,
                    in_node_ids=in_node_ids,
                    grad_fn=grad_fn,
                    variables=watched_vars,
                )
                _CUSTOM_GRAD_RECORDS.setdefault(id(active_graph), []).append(record)
            return y_tensor

        return _wrapped

    if f is not None:
        return _decorate(f)

    def _factory(*args: _P.args, **kwargs: _P.kwargs) -> Tensor:
        """Return a zero `Tensor` when `@custom_gradient()` is called with `None`.

        Args:
            *args: Positional arguments.
            **kwargs: Unused keyword arguments.

        Returns:
            Tensor: Wrapped zero tensor.
        """
        del args, kwargs
        return _wrap_tensor(0.0)

    return _factory


def _zero_hessian_for_source(source: Tensor) -> Tensor:
    """Create a zero Hessian `Tensor` of shape `source.shape + source.shape`.

    Args:
        source: Differentiation source `Tensor`.

    Returns:
        Tensor: Zero tensor with shape `source.shape + source.shape`.
    """
    prev_tracing = _tracer.is_tracing
    _tracer.is_tracing = False
    try:
        dt = source.dtype.as_compiler_dtype
        return _wrap_tensor(_ops.zeros(source.shape + source.shape, dtype=dt))
    finally:
        _tracer.is_tracing = prev_tracing


def hessians(
    ys: Tensor | Sequence[Tensor] | TensorOperand,
    xs: Tensor | Sequence[Tensor] | TensorOperand,
    gate_gradients: builtins.bool = False,
    aggregation_method: int | None = None,
    name: str = "hessians",
) -> list[Tensor]:
    """Construct the Hessian of sum of `ys` with respect to `xs` (shape `x.shape + x.shape`).

    Args:
        ys: A `Tensor` or list of `Tensor`s to be differentiated.
        xs: A `Tensor` or list of `Tensor`s to be used for differentiation.
        gate_gradients: Whether to add a tuple around the gradients returned for an op.
        aggregation_method: Optional aggregation method.
        name: Optional name prefix for the returned tensors.

    Returns:
        list[Tensor]: List of Hessian `Tensor`s of shape `x.shape + x.shape` for each `x` in `xs`.
    """
    del gate_gradients, aggregation_method, name
    ys_list: list[Tensor] = (
        [y for y in ys if isinstance(y, Tensor)]
        if isinstance(ys, (builtins.list, builtins.tuple))
        else ([ys] if isinstance(ys, Tensor) else [_wrap_tensor(ys)])
    )
    xs_list: list[Tensor] = (
        [x for x in xs if isinstance(x, Tensor)]
        if isinstance(xs, (builtins.list, builtins.tuple))
        else ([xs] if isinstance(xs, Tensor) else [_wrap_tensor(xs)])
    )

    active_graph = _tracer.active_graph
    results: list[Tensor] = []

    for x in xs_list:
        computed: Tensor | None = None
        if active_graph is not None and ys_list:
            y0 = ys_list[0]
            y_id = _resolve_node_id(y0, active_graph)
            x_id = _resolve_node_id(x, active_graph)
            if (
                y_id is not None
                and x_id is not None
                and (y_id in active_graph.nodes or y_id in active_graph.inputs)
                and (x_id in active_graph.nodes or x_id in active_graph.inputs)
            ):
                _, g1_graph, g1_out = _compute_single_grad(
                    active_graph,
                    y_id,
                    x_id,
                    x,
                    unconnected_gradients="zero",
                )
                if not x.shape:
                    h_tensor, _, _ = _compute_single_grad(
                        g1_graph,
                        str(g1_out),
                        x_id,
                        x,
                        unconnected_gradients="zero",
                    )
                    computed = h_tensor
                else:
                    row_slices: list[Tensor] = []
                    for idx in _iter_shape_indices(x.shape):
                        basis = _unit_basis_tensor(x.shape, idx, x.dtype)
                        cot_id = _add_cotangent_node(g1_graph, basis)
                        h_row, _, _ = _compute_single_grad(
                            g1_graph,
                            str(g1_out),
                            x_id,
                            x,
                            cotangent_id=cot_id,
                            unconnected_gradients="zero",
                        )
                        row_slices.append(h_row if h_row is not None else _zero_like_source(x))
                    prev_tracing = _tracer.is_tracing
                    _tracer.is_tracing = False
                    try:
                        stacked = _k_ops.stack([_to_tensor(r) for r in row_slices], axis=0)
                        reshaped = _k_ops.reshape(stacked, x.shape + x.shape)
                        computed = _wrap_tensor(reshaped)
                    finally:
                        _tracer.is_tracing = prev_tracing

        results.append(computed if computed is not None else _zero_hessian_for_source(x))

    return results


__all__ = [
    "GradientTape",
    "custom_gradient",
    "function",
    "hessians",
    "stop_gradient",
]
