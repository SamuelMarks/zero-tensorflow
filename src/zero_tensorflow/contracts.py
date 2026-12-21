"""Parametric `FrontendDialectContract` witness and law-verification suite for `zero_tensorflow`.

Implements `TENSORFLOW_FRONTEND_CONTRACT` connecting `zero_tensorflow` tensors, `DType`s,
`DeviceSpec`s, stateful OOP `tf.Module` containers, and `tf.random.Generator` PRNG state
to `ml_switcheroo_compiler`'s algebraic dialect conversion and state-lifting pipeline,
as well as `TF_KERAS_TENSOR_ISO` composing directly with `zero_keras.contracts.KERAS_TENSOR_ISO`.
"""

from __future__ import annotations

import copy
import math
import uuid
from collections.abc import Callable, Mapping, Sequence
from typing import Protocol, TypeAlias, TypeVar, runtime_checkable

from zero_tensorflow._typing import TensorOperand, as_operand
from zero_tensorflow.autodiff import _canonicalize_traced_tf_graph
from zero_tensorflow.core_tensor import (
    Tensor,
    Variable,
    _to_tensor,
    _wrap_tensor,
    enter_pure_functional_trace,
    exit_pure_functional_trace,
)
from zero_tensorflow.dtypes import DType
from zero_tensorflow.random import Generator
from zero_tensorflow.spec_types import DeviceSpec, Module
from zero_tensorflow.typeclasses import (
    COMPILER_TENSOR_EQ,
    DEVICE_SPEC_EQ,
    DTYPE_EQ,
    TF_DEVICE_CODEC,
    TF_DTYPE_CODEC,
    TF_TENSOR_EQ,
)

from ml_switcheroo_compiler import FrozenTensorArchive
from ml_switcheroo_compiler.contracts import (
    CheckedIso,
    ConvKernelLayout,
    DialectEqualityWitnesses,
    DialectLawSamples,
    FrontendDialectContract,
    FunctionalizedModule,
    RNGDisciplineWitness,
    SpatialLayout,
    StateParadigm,
    TensorTree,
    permute_4d_conv_kernel,
    verify_checked_iso_laws,
    verify_frontend_dialect_laws,
)
from ml_switcheroo_compiler.contracts.verification import materialize_archive_tensors
from ml_switcheroo_compiler.core.config import EagerMode
from ml_switcheroo_compiler.core.device import Device, DeviceType
from ml_switcheroo_compiler.core.dtype import DType as MscDType
from ml_switcheroo_compiler.core.errors import (
    CompilerDomainError,
    FrontendLiftFault,
    InvariantViolationFault,
)
from ml_switcheroo_compiler.core.tensor import Tensor as CompilerTensor
from ml_switcheroo_compiler.core.tensor import TensorConfig
from ml_switcheroo_compiler.tracing import ProxyTensor
from ml_switcheroo_compiler.tracing.state import global_tracing_state as _tracer
from ml_switcheroo_ir import LogicalGraph, LogicalNode
from ml_switcheroo_ir.typeclasses import (
    Eq,
    Err,
    NonEmpty,
    Ok,
    Result,
    Validation,
)
from zero_keras import ops as _zk_ops
from zero_keras.contracts import (
    KERAS_TENSOR_ISO,
    _collect_layer_hierarchy,
    _extract_var_tensor,
    _invoke_isolated_layer,
    _rebind_layer_weight_slots,
    _rebind_tracked_container,
)
from zero_keras.core_layers import _TrackedEntry as _KerasTrackedEntry
from zero_keras.layers import Layer as KerasLayer
from zero_keras.ops.core import as_eager_tensor
from zero_keras.tensors import KerasTensor
from zero_keras.tensors import Variable as KerasVariable
from zero_keras.types import ConfigValue as _ZkConfigValue
from zero_keras.types import TensorLike as _ZkTensorLike

FrontendModule: TypeAlias = "Module | KerasLayer"
_ModT = TypeVar("_ModT", bound=Module)
_OutModT = TypeVar("_OutModT")


@runtime_checkable
class CallableModuleProtocol(Protocol):
    """Structural protocol for `tf.Module` subclasses implementing a forward `__call__`."""

    def __call__(self, *inputs: Tensor) -> Tensor | Sequence[Tensor] | Mapping[str, Tensor]:
        """Execute the module forward computation on `inputs`.

        Args:
            *inputs: Positional input `Tensor` arguments.

        Returns:
            Tensor | Sequence[Tensor] | Mapping[str, Tensor]: Forward pass output tensor(s).
        """


def _tf_tensor_to_compiler(tensor: Tensor) -> Result[CompilerDomainError, CompilerTensor]:
    """Lift a concrete `zero_tensorflow.Tensor` into a canonical compiler `Tensor`.

    Args:
        tensor: Input `zero_tensorflow.Tensor`.

    Returns:
        Result[CompilerDomainError, CompilerTensor]: `Ok(CompilerTensor)` when initialized,
            or `Err(FrontendLiftFault)` when `tensor` is uninitialized (`_tensor is None`).
    """
    if tensor._tensor is None:
        return Err(
            FrontendLiftFault(
                source_span=None,
                node_type="zero_tensorflow.Tensor",
                reason="Cannot lift uninitialized Tensor(None) with no backing compiler payload.",
            )
        )
    return Ok(tensor._tensor)


def _compiler_tensor_to_tf(tensor: CompilerTensor) -> Result[CompilerDomainError, Tensor]:
    """Wrap a canonical compiler `Tensor` into a `zero_tensorflow.Tensor`.

    Args:
        tensor: Compiler `Tensor` instance.

    Returns:
        Result[CompilerDomainError, Tensor]: `Ok(Tensor)` preserving shape, dtype, and payload.
    """
    return Ok(_wrap_tensor(tensor))


TF_TENSOR_ISO: CheckedIso[Tensor, CompilerTensor] = CheckedIso(
    to_target=_tf_tensor_to_compiler,
    from_target=_compiler_tensor_to_tf,
)


def _tf_to_keras_iso_forward(tensor: Tensor) -> Result[CompilerDomainError, KerasTensor]:
    """Convert `zero_tensorflow.Tensor` -> `CompilerTensor` -> `zero_keras.KerasTensor`.

    Args:
        tensor: Input `zero_tensorflow.Tensor`.

    Returns:
        Result[CompilerDomainError, KerasTensor]: `Ok(KerasTensor)` or `Err(CompilerDomainError)`.
    """
    msc_res = TF_TENSOR_ISO.to_target(tensor)
    if isinstance(msc_res, Err):
        return msc_res
    return KERAS_TENSOR_ISO.from_target(msc_res.value)


def _keras_to_tf_iso_backward(kt: KerasTensor) -> Result[CompilerDomainError, Tensor]:
    """Convert `zero_keras.KerasTensor` -> `CompilerTensor` -> `zero_tensorflow.Tensor`.

    Args:
        kt: Input `zero_keras.KerasTensor`.

    Returns:
        Result[CompilerDomainError, Tensor]: `Ok(Tensor)` or `Err(CompilerDomainError)`.
    """
    msc_res = KERAS_TENSOR_ISO.to_target(kt)
    if isinstance(msc_res, Err):
        return msc_res
    return TF_TENSOR_ISO.from_target(msc_res.value)


TF_KERAS_TENSOR_ISO: CheckedIso[Tensor, KerasTensor] = CheckedIso(
    to_target=_tf_to_keras_iso_forward,
    from_target=_keras_to_tf_iso_backward,
)


def _extract_generator_pair(gen: Generator) -> tuple[int, int]:
    """Purely extract `(seed, counter)` integer state from a `tf.random.Generator` without `.tolist()`.

    Args:
        gen: Source `Generator` instance (never mutated).

    Returns:
        tuple[int, int]: Normalized `(seed, counter)` state tuple.
    """
    flat = as_eager_tensor(_zk_ops.ravel(_to_tensor(gen.state)))
    dim0 = flat.shape[0] if len(flat.shape) > 0 else 0
    count = int(dim0) if isinstance(dim0, int) else 0
    if count >= 2:
        s0 = int(float(_zk_ops.get_item(flat, 0).item()))
        s1 = int(float(_zk_ops.get_item(flat, 1).item()))
        return (s0, s1)
    if count == 1:
        s0_only = int(float(_zk_ops.get_item(flat, 0).item()))
        return (s0_only, 0)
    seed_fallback = int(gen._seed) if isinstance(gen._seed, int) else 0
    return (seed_fallback, 0)


def _generators_equal(lhs: Generator, rhs: Generator) -> bool:
    """Compare two `tf.random.Generator` instances by their `(seed, counter)` state vector.

    Args:
        lhs: Left `Generator`.
        rhs: Right `Generator`.

    Returns:
        bool: `True` when both generators hold identical state coordinates.
    """
    return _extract_generator_pair(lhs) == _extract_generator_pair(rhs)


GENERATOR_EQ: Eq[Generator] = Eq(eq=_generators_equal)


def _split_tf_generator(
    gen: Generator,
    num: int,
) -> Result[CompilerDomainError, tuple[Generator, ...]]:
    """Purely split `gen` into `num` deterministic child `Generator`s without mutating `gen`.

    Args:
        gen: Source `Generator` (never mutated).
        num: Number of child generators to derive (must be `>= 1`).

    Returns:
        Result[CompilerDomainError, tuple[Generator, ...]]: `Ok` tuple of `num` generators,
            or `Err(InvariantViolationFault)` when `num <= 0`.
    """
    if num <= 0:
        return Err(
            InvariantViolationFault(
                subsystem="tensorflow.rng",
                invariant="split_count_positive",
                context=f"Requested split count {num} <= 0",
            )
        )
    seed_val, counter_val = _extract_generator_pair(gen)
    base = (seed_val ^ (counter_val * 2654435761)) & 0x7FFFFFFF
    children: list[Generator] = []
    for idx in range(num):
        child_seed = ((base + idx + 1) * 1103515245 + 12345) & 0x7FFFFFFF
        child = Generator(seed=child_seed)
        child.state.assign([child_seed, counter_val])
        children.append(child)
    return Ok(tuple(children))


def _tf_generator_to_canonical(gen: Generator) -> Result[CompilerDomainError, CompilerTensor]:
    """Purely encode `gen` into a 2-element `int32` canonical seed `CompilerTensor`.

    Args:
        gen: Source `Generator` (never mutated).

    Returns:
        Result[CompilerDomainError, CompilerTensor]: `Ok(CompilerTensor)` of shape `(2,)` and dtype `int32`.
    """
    seed_val, counter_val = _extract_generator_pair(gen)
    return Ok(as_eager_tensor([seed_val, counter_val], dtype="int32"))


def _tf_generator_from_canonical(
    seed_tensor: CompilerTensor,
) -> Result[CompilerDomainError, Generator]:
    """Decode a canonical seed `CompilerTensor` back into a `tf.random.Generator`.

    Args:
        seed_tensor: Canonical seed `CompilerTensor` (non-empty integer tensor).

    Returns:
        Result[CompilerDomainError, Generator]: `Ok(Generator)` or `Err(InvariantViolationFault)`.
    """
    flat = as_eager_tensor(_zk_ops.ravel(seed_tensor))
    dim0 = flat.shape[0] if len(flat.shape) > 0 else 0
    count = int(dim0) if isinstance(dim0, int) else 0
    if count == 0:
        return Err(
            InvariantViolationFault(
                subsystem="tensorflow.rng",
                invariant="non_empty_canonical_seed",
                context=f"Empty seed tensor with shape {seed_tensor.shape!r}",
            )
        )
    s0 = int(float(_zk_ops.get_item(flat, 0).item()))
    s1 = int(float(_zk_ops.get_item(flat, 1).item())) if count >= 2 else 0
    gen = Generator(seed=s0)
    gen.state.assign([s0, s1])
    return Ok(gen)


TF_RNG_DISCIPLINE: RNGDisciplineWitness[Generator] = RNGDisciplineWitness(
    split_key=_split_tf_generator,
    to_canonical_seed=_tf_generator_to_canonical,
    from_canonical_seed=_tf_generator_from_canonical,
)


def _output_to_tensor_tree(
    raw: Tensor | KerasTensor | Sequence[Tensor] | Mapping[str, Tensor] | TensorOperand,
) -> Result[CompilerDomainError, TensorTree]:
    """Convert a `tf.Module` or `tf.keras.Model` forward output into a validated `TensorTree`.

    Args:
        raw: Module forward output (`Tensor`, `KerasTensor`, `CompilerTensor`, sequence, or mapping).

    Returns:
        Result[CompilerDomainError, TensorTree]: `Ok(TensorTree)` or `Err(FrontendLiftFault)`.
    """
    if isinstance(raw, Tensor):
        return _tf_tensor_to_compiler(raw)
    if isinstance(raw, KerasTensor):
        return KERAS_TENSOR_ISO.to_target(raw)
    if isinstance(raw, CompilerTensor):
        return Ok(raw)
    if isinstance(raw, Mapping):
        out_map: dict[str, TensorTree] = {}
        for k, v in raw.items():
            sub = _output_to_tensor_tree(v)
            if isinstance(sub, Err):
                return sub
            out_map[str(k)] = sub.value
        return Ok(out_map)
    if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
        out_seq: list[TensorTree] = []
        for item in raw:
            sub = _output_to_tensor_tree(item)
            if isinstance(sub, Err):
                return sub
            out_seq.append(sub.value)
        return Ok(tuple(out_seq))
    if raw is None:
        return Err(
            FrontendLiftFault(
                source_span=None,
                node_type="NoneType",
                reason="Module forward pass returned None instead of a TensorTree.",
            )
        )
    return Ok(_to_tensor(raw))


_ONNX_ELEM_CODES: Mapping[str, int] = {
    "float32": 1,
    "uint8": 2,
    "int8": 3,
    "uint16": 4,
    "int16": 5,
    "int32": 6,
    "int64": 7,
    "bool": 9,
    "float16": 10,
    "float64": 11,
    "uint32": 12,
    "uint64": 13,
    "bfloat16": 16,
}

_DTYPE_PRESERVING_OPS: frozenset[str] = frozenset(
    {
        "Abs",
        "Add",
        "AveragePool",
        "BatchNormalization",
        "BroadcastTo",
        "Concat",
        "Conv",
        "Cos",
        "Div",
        "Exp",
        "ExpandDims",
        "Gather",
        "Gelu",
        "Identity",
        "LayerNormalization",
        "Log",
        "MatMul",
        "Max",
        "MaxPool",
        "Min",
        "Mul",
        "Neg",
        "Pow",
        "ReduceMax",
        "ReduceMean",
        "ReduceMin",
        "ReduceSum",
        "Relu",
        "Reshape",
        "Sigmoid",
        "Silu",
        "Sin",
        "Slice",
        "Softmax",
        "Sqrt",
        "Squeeze",
        "Sub",
        "Tanh",
        "Transpose",
        "Unsqueeze",
    }
)


def _backing_compiler_tensor(t: Tensor) -> CompilerTensor:
    """Return `t._tensor` directly without emitting traced IR nodes.

    Args:
        t: Initialized `Tensor` or `Variable`.

    Returns:
        CompilerTensor: Backing compiler `Tensor`.
    """
    return t._tensor if t._tensor is not None else as_eager_tensor(0.0, dtype="float32")


def _infer_tf_graph_elem_code(
    val_id: str,
    graph: LogicalGraph,
    remap: Mapping[str, str],
    memo: dict[str, int | None],
) -> int | None:
    """Infer the ONNX element-type integer code for SSA value `val_id` in `graph`.

    Args:
        val_id: SSA value or node identifier.
        graph: Enclosing `LogicalGraph`.
        remap: Active mapping from already-elided `Cast` IDs to upstream source IDs.
        memo: Memoization table mapping SSA IDs to inferred element codes.

    Returns:
        int | None: ONNX element-type code (`1` for `float32`, etc.), or `None` when unknown.
    """
    resolved_id = remap.get(val_id, val_id)
    if resolved_id in memo:
        return memo[resolved_id]
    memo[resolved_id] = None
    if resolved_id in graph.input_specs:
        code = _ONNX_ELEM_CODES.get(graph.input_specs[resolved_id].dtype.value.lower())
        memo[resolved_id] = code
        return code
    prod = graph.nodes.get(resolved_id)
    if prod is None:
        return None
    if prod.op_type == "Cast":
        raw_to = prod.attributes.get("to")
        code = int(raw_to) if isinstance(raw_to, int) and not isinstance(raw_to, bool) else None
        memo[resolved_id] = code
        return code
    if prod.op_type == "Constant":
        raw_val = prod.attributes.get("value")
        sample = raw_val[0] if isinstance(raw_val, (list, tuple)) and len(raw_val) > 0 else raw_val
        code = (
            9
            if isinstance(sample, bool)
            else (6 if isinstance(sample, int) else (1 if isinstance(sample, float) else None))
        )
        memo[resolved_id] = code
        return code
    if prod.op_type in _DTYPE_PRESERVING_OPS and len(prod.inputs) >= 1:
        code = _infer_tf_graph_elem_code(prod.inputs[0], graph, remap, memo)
        memo[resolved_id] = code
        return code
    return None


def _canonicalize_traced_graph(graph: LogicalGraph) -> dict[str, str]:
    """Canonicalize `Square -> Mul`, `ExpandDims -> Reshape`, TF/Keras ops, and elide identity `Cast`s.

    Args:
        graph: Active `LogicalGraph` populated during AoT `TracerSession` execution.

    Returns:
        dict[str, str]: Mapping from elided identity `Cast` node IDs to their upstream source SSA IDs.
    """
    for node in list(graph.nodes.values()):
        if node.op_type == "Square" and len(node.inputs) >= 1:
            x_in = node.inputs[0]
            node.domain = "ai.onnx"
            node.op_type = "Mul"
            node.inputs = [x_in, x_in]
            node.attributes = {}
        elif (
            node.op_type == "ExpandDims"
            and len(node.inputs) >= 1
            and node.shape_metadata is not None
        ):
            node.domain = "ai.onnx"
            node.op_type = "Reshape"
            node.inputs = [node.inputs[0]]
            node.attributes = {
                "shape": [int(d) if isinstance(d, int) else 1 for d in node.shape_metadata]
            }
    combined_remap = dict(_canonicalize_traced_tf_graph(graph))

    elem_memo: dict[str, int | None] = {}
    local_remap: dict[str, str] = {}
    for nid, c_node in list(graph.nodes.items()):
        if c_node.op_type == "Cast" and len(c_node.inputs) == 1:
            src_id = local_remap.get(c_node.inputs[0], c_node.inputs[0])
            raw_to = c_node.attributes.get("to")
            target_code = (
                int(raw_to) if isinstance(raw_to, int) and not isinstance(raw_to, bool) else None
            )
            src_code = _infer_tf_graph_elem_code(src_id, graph, local_remap, elem_memo)
            if target_code is not None and src_code == target_code:
                local_remap[nid] = src_id
                for out_name in c_node.outputs:
                    local_remap[out_name] = src_id
                del graph.nodes[nid]

    if local_remap:
        for rem_node in graph.nodes.values():
            rem_node.inputs = [local_remap.get(inp, inp) for inp in rem_node.inputs]
        graph.outputs = [local_remap.get(out_id, out_id) for out_id in graph.outputs]
        for prev_k, prev_v in list(combined_remap.items()):
            combined_remap[prev_k] = local_remap.get(prev_v, prev_v)
        combined_remap.update(local_remap)
    return combined_remap


def _remap_traced_tree_proxies(tree: TensorTree, remap: Mapping[str, str]) -> TensorTree:
    """Rewrite `ProxyTensor` SSA node IDs in `tree` when trailing identity `Cast` nodes were elided.

    Args:
        tree: Output `TensorTree` produced during AoT `TracerSession` execution.
        remap: Mapping from elided `Cast` node IDs to their upstream source SSA IDs.

    Returns:
        TensorTree: Updated `TensorTree` referencing live SSA IDs.
    """
    if isinstance(tree, CompilerTensor):
        if isinstance(tree.data, ProxyTensor) and str(tree.data.id) in remap:
            new_id = remap[str(tree.data.id)]
            return CompilerTensor(
                data=ProxyTensor(
                    id=new_id,
                    shape=tree.data.shape,
                    dtype=tree.data.dtype,
                    sparsity=tree.data.sparsity,
                ),
                config=TensorConfig(shape=tree.shape, dtype=tree.dtype, device=tree.device),
            )
        return tree
    if isinstance(tree, Mapping):
        return {k: _remap_traced_tree_proxies(v, remap) for k, v in tree.items()}
    return tuple(_remap_traced_tree_proxies(item, remap) for item in tree)


def _ensure_traced_tree_nodes(tree: TensorTree, graph: LogicalGraph) -> TensorTree:
    """Ensure every traced `ProxyTensor` output leaf in `tree` corresponds to a node in `graph.nodes`.

    Args:
        tree: Output `TensorTree` produced during AoT `TracerSession` execution.
        graph: Active `LogicalGraph`.

    Returns:
        TensorTree: `TensorTree` whose leaves all reference nodes in `graph.nodes`.
    """
    if isinstance(tree, CompilerTensor):
        if isinstance(tree.data, ProxyTensor) and str(tree.data.id) not in graph.nodes:
            src_id = str(tree.data.id)
            id_nid = f"out_identity_{uuid.uuid4().hex[:8]}"
            shape_tup = tuple(int(d) if isinstance(d, int) else 1 for d in tree.shape)
            graph.nodes[id_nid] = LogicalNode(
                id=id_nid,
                op_type="Identity",
                domain="ai.onnx",
                inputs=[src_id],
                outputs=[id_nid],
                shape_metadata=shape_tup,
            )
            return CompilerTensor(
                data=ProxyTensor(id=id_nid, shape=shape_tup, dtype=tree.dtype.value),
                config=TensorConfig(shape=tree.shape, dtype=tree.dtype, device=tree.device),
            )
        return tree
    if isinstance(tree, Mapping):
        return {k: _ensure_traced_tree_nodes(v, graph) for k, v in tree.items()}
    return tuple(_ensure_traced_tree_nodes(item, graph) for item in tree)


def _collect_nested_tf_leaves(
    node: TensorTree,
    path: str,
    acc: list[CompilerTensor],
) -> Result[CompilerDomainError, None]:
    """Collect `CompilerTensor` leaves recursively from a nested `TensorTree`.

    Args:
        node: Current `TensorTree` node.
        path: Diagnostic path string for error reporting.
        acc: Mutable accumulator of `CompilerTensor` leaves.

    Returns:
        Result[CompilerDomainError, None]: `Ok(None)` when all leaves are `CompilerTensor`, else `Err`.
    """
    if isinstance(node, CompilerTensor):
        acc.append(node)
        return Ok(None)
    if isinstance(node, Mapping):
        if len(node) == 0:
            return Err(
                InvariantViolationFault(
                    subsystem="tensorflow.functionalize",
                    invariant="leaf_is_tensor",
                    context=f"Empty mapping instead of CompilerTensor leaf at {path}.",
                )
            )
        for k in sorted(node.keys()):
            sub_res = _collect_nested_tf_leaves(node[k], f"{path}[{k!r}]", acc)
            if isinstance(sub_res, Err):
                return sub_res
        return Ok(None)
    if len(node) == 0:
        return Err(
            InvariantViolationFault(
                subsystem="tensorflow.functionalize",
                invariant="leaf_is_tensor",
                context=f"Empty sequence instead of CompilerTensor leaf at {path}.",
            )
        )
    for idx, item in enumerate(node):
        sub_res = _collect_nested_tf_leaves(item, f"{path}[{idx}]", acc)
        if isinstance(sub_res, Err):
            return sub_res
    return Ok(None)


def _extract_tf_state_leaves(
    tree: TensorTree,
    prefix: str,
    expected_count: int,
    arity_invariant: str,
    tree_label: str,
) -> Result[CompilerDomainError, tuple[CompilerTensor, ...]]:
    """Extract ordered `CompilerTensor` leaves from canonical flat or arbitrary nested `Mapping` trees.

    Args:
        tree: Candidate parameter or buffer `TensorTree`.
        prefix: Canonical flat key prefix (`"param"` or `"buffer"`).
        expected_count: Expected number of leaf tensors.
        arity_invariant: Invariant identifier on arity mismatch.
        tree_label: Diagnostic label (`"params"` or `"buffers"`).

    Returns:
        Result[CompilerDomainError, tuple[CompilerTensor, ...]]: Ordered leaf tuple or `Err`.
    """
    if not isinstance(tree, Mapping):
        return Err(
            InvariantViolationFault(
                subsystem="tensorflow.functionalize",
                invariant="mapping_state_trees",
                context="Expected Mapping TensorTrees for trainable_params and non_trainable_buffers.",
            )
        )
    if expected_count == 0 and len(tree) == 0:
        return Ok(())

    has_nested = any(
        isinstance(v, Mapping) or (isinstance(v, Sequence) and not isinstance(v, (str, bytes)))
        for v in tree.values()
    )
    if not has_nested:
        if len(tree) != expected_count:
            return Err(
                InvariantViolationFault(
                    subsystem="tensorflow.functionalize",
                    invariant=arity_invariant,
                    context=f"Expected {expected_count} {tree_label}, got {len(tree)}.",
                )
            )
        flat_leaves: list[CompilerTensor] = []
        for idx in range(expected_count):
            key = f"{prefix}_{idx:04d}"
            val = tree.get(key, tree.get(f"{prefix}_{idx}"))
            if not isinstance(val, CompilerTensor):
                return Err(
                    InvariantViolationFault(
                        subsystem="tensorflow.functionalize",
                        invariant="leaf_is_tensor",
                        context=f"Missing CompilerTensor at {tree_label}[{key!r}].",
                    )
                )
            flat_leaves.append(val)
        return Ok(tuple(flat_leaves))

    nested_leaves: list[CompilerTensor] = []
    for k in sorted(tree.keys()):
        sub_res = _collect_nested_tf_leaves(tree[k], f"{tree_label}[{k!r}]", nested_leaves)
        if isinstance(sub_res, Err):
            return sub_res
    if len(nested_leaves) != expected_count:
        return Err(
            InvariantViolationFault(
                subsystem="tensorflow.functionalize",
                invariant=arity_invariant,
                context=f"Expected {expected_count} {tree_label}, got {len(nested_leaves)}.",
            )
        )
    return Ok(tuple(nested_leaves))


def _rebind_keras_weight_entry(
    w_entry: CompilerTensor | KerasTensor | KerasVariable,
    replacements: Mapping[int, CompilerTensor],
) -> CompilerTensor | KerasTensor | KerasVariable:
    """Rebind a single `zero_keras` weight entry (`CompilerTensor`, `KerasVariable`, or `KerasTensor`).

    Args:
        w_entry: Existing weight entry on a hybrid `KerasLayer`.
        replacements: Mapping from `id(old_compiler_tensor)` to replacement `CompilerTensor`.

    Returns:
        CompilerTensor | KerasTensor | KerasVariable: Updated weight entry.
    """
    if id(w_entry) in replacements:
        return replacements[id(w_entry)]
    if isinstance(w_entry, KerasVariable) and id(w_entry._value) in replacements:
        w_entry._value = replacements[id(w_entry._value)]
        return w_entry
    if isinstance(w_entry, KerasTensor) and id(w_entry.data) in replacements:
        w_entry.data = replacements[id(w_entry.data)]
        return w_entry
    return w_entry


def _rebind_hybrid_keras_sublayers(
    root_mod: Module,
    replacements: Mapping[int, CompilerTensor],
) -> None:
    """Rebind hybrid `zero_keras.layers.Layer` weight slots inside `root_mod` by tensor identity.

    Args:
        root_mod: Reconstructed `Module` clone.
        replacements: Mapping from `id(old_compiler_tensor)` to replacement `CompilerTensor`.
    """
    if not replacements:
        return
    for k_layer in root_mod._iter_all_keras_layers():
        for sub in _collect_layer_hierarchy(k_layer):
            sub._weights = [_rebind_keras_weight_entry(w, replacements) for w in sub._weights]
            sub._trainable_weights = [
                _rebind_keras_weight_entry(w, replacements) for w in sub._trainable_weights
            ]
            sub._non_trainable_weights = [
                _rebind_keras_weight_entry(w, replacements) for w in sub._non_trainable_weights
            ]
            for attr_name, attr_val in list(sub._tracked_attrs.items()):
                changed, new_val = _rebind_tracked_container(attr_val, replacements)
                if changed:
                    sub._rebind_tracked_attr(attr_name, new_val)


def _functionalize_keras_model_for_tf(
    layer: KerasLayer,
) -> Result[CompilerDomainError, FunctionalizedModule[FrontendModule]]:
    """Functionalize a `tf.keras.Model` or `zero_keras.layers.Layer` under `TENSORFLOW_FRONTEND_CONTRACT`.

    Args:
        layer: Built `zero_keras.layers.Layer` or `tf.keras.Model` instance.

    Returns:
        Result[CompilerDomainError, FunctionalizedModule[FrontendModule]]: Pure functionalized bundle or `Err`.
    """
    if not layer.built:
        return Err(
            InvariantViolationFault(
                subsystem="tensorflow.functionalize",
                invariant="layer_must_be_built",
                context=f"Keras Layer/Model '{layer.name}' must be built before functionalization.",
            )
        )
    with EagerMode():
        layer._materialize_symbolic_weights()
        trainable_tree: dict[str, TensorTree] = {
            f"param_{idx:04d}": _extract_var_tensor(v)
            for idx, v in enumerate(layer.trainable_variables)
        }
        buffer_tree: dict[str, TensorTree] = {
            f"buffer_{idx:04d}": _extract_var_tensor(v)
            for idx, v in enumerate(layer.non_trainable_weights)
        }

    def _reconstruct_keras(
        params: TensorTree,
        buffers: TensorTree,
    ) -> Result[CompilerDomainError, FrontendModule]:
        """Reconstruct a parameterized `KerasLayer` clone without invoking `assign` or `__setitem__`.

        Args:
            params: Trainable parameter `TensorTree`.
            buffers: Non-trainable buffer `TensorTree`.

        Returns:
            Result[CompilerDomainError, FrontendModule]: Reconstructed `KerasLayer` clone or `Err`.
        """
        cloned = copy.deepcopy(layer)
        p_res = _extract_tf_state_leaves(
            params,
            prefix="param",
            expected_count=len(cloned.trainable_variables),
            arity_invariant="trainable_param_arity",
            tree_label="params",
        )
        if isinstance(p_res, Err):
            return p_res
        b_res = _extract_tf_state_leaves(
            buffers,
            prefix="buffer",
            expected_count=len(cloned.non_trainable_weights),
            arity_invariant="non_trainable_buffer_arity",
            tree_label="buffers",
        )
        if isinstance(b_res, Err):
            return b_res
        _rebind_layer_weight_slots(cloned, p_res.value, b_res.value)
        return Ok(cloned)

    def _pure_forward_keras(
        params: TensorTree,
        buffers: TensorTree,
        inputs: tuple[CompilerTensor, ...],
    ) -> Result[CompilerDomainError, tuple[TensorTree, TensorTree]]:
        """Execute a pure forward pass on a reconstructed `KerasLayer` / `Model` clone.

        Args:
            params: Trainable parameter `TensorTree`.
            buffers: Non-trainable buffer `TensorTree`.
            inputs: Positional `CompilerTensor` input tuple.

        Returns:
            Result[CompilerDomainError, tuple[TensorTree, TensorTree]]:
                `Ok((outputs_tree, updated_buffers_tree))` or `Err`.
        """
        rebuilt_res = _reconstruct_keras(params, buffers)
        if isinstance(rebuilt_res, Err):
            return rebuilt_res
        isolated_mod = rebuilt_res.value
        isolated_layer = isolated_mod if isinstance(isolated_mod, KerasLayer) else layer
        enter_pure_functional_trace()
        try:
            raw_out = _invoke_isolated_layer(isolated_layer, inputs)
            out_tree_res = _output_to_tensor_tree(as_operand(raw_out))
            if isinstance(out_tree_res, Err):
                return out_tree_res
            out_val = out_tree_res.value
            if _tracer.is_tracing and _tracer.active_graph is not None:
                cast_remap = _canonicalize_traced_graph(_tracer.active_graph)
                out_val = _remap_traced_tree_proxies(out_val, cast_remap)
                out_val = _ensure_traced_tree_nodes(out_val, _tracer.active_graph)
            updated_buffers: dict[str, TensorTree] = {
                f"buffer_{idx:04d}": _extract_var_tensor(v)
                for idx, v in enumerate(isolated_layer.non_trainable_weights)
            }
            return Ok((out_val, updated_buffers))
        finally:
            exit_pure_functional_trace()

    return Ok(
        FunctionalizedModule(
            trainable_params=trainable_tree,
            non_trainable_buffers=buffer_tree,
            pure_forward=_pure_forward_keras,
            reconstruct=_reconstruct_keras,
        )
    )


def _identity_frontend_module(mod: Module) -> FrontendModule:
    """Widen `mod` to `FrontendModule` without runtime casting.

    Args:
        mod: Concrete `Module` instance.

    Returns:
        FrontendModule: `mod` typed as `FrontendModule`.
    """
    return mod


def _identity_typed_module(mod: _ModT) -> _ModT:
    """Return `mod` preserving its exact `Module` subclass type parameter `_ModT`.

    Args:
        mod: Concrete `Module` subclass instance.

    Returns:
        _ModT: Unmodified `mod`.
    """
    return mod


def _functionalize_oop_tf_module(
    module: _ModT,
    wrap_mod: Callable[[_ModT], _OutModT],
) -> Result[CompilerDomainError, FunctionalizedModule[_OutModT]]:
    """Decompose a stateful OOP `tf.Module` (including bare `tf.Module()`) into a `FunctionalizedModule`.

    Args:
        module: Concrete `zero_tensorflow.Module` instance.
        wrap_mod: Pure witness projecting `_ModT` into the desired output module type `_OutModT`.

    Returns:
        Result[CompilerDomainError, FunctionalizedModule[_OutModT]]: Pure functionalized module bundle,
            or `Err(InvariantViolationFault)` if a user `Module` subclass omits `__call__`.
    """
    is_bare_base_module = type(module) is Module
    if not is_bare_base_module and not isinstance(module, CallableModuleProtocol):
        return Err(
            InvariantViolationFault(
                subsystem="tensorflow.functionalize",
                invariant="module_must_be_callable",
                context=f"Module '{module.name}' must implement __call__ for functionalization.",
            )
        )

    with EagerMode():
        for k_sub in module._iter_all_keras_layers():
            if k_sub.built:
                k_sub._materialize_symbolic_weights()
        trainable_tree: dict[str, TensorTree] = {
            f"param_{idx:04d}": _backing_compiler_tensor(v)
            for idx, v in enumerate(module.trainable_variables)
        }
        all_buffers: list[Variable | Tensor] = [
            *module.non_trainable_variables,
            *module._tensor_buffers,
        ]
        buffer_tree: dict[str, TensorTree] = {
            f"buffer_{idx:04d}": _backing_compiler_tensor(b) for idx, b in enumerate(all_buffers)
        }

    def _reconstruct_typed(
        params: TensorTree,
        buffers: TensorTree,
    ) -> Result[CompilerDomainError, _ModT]:
        """Reconstruct an isolated `_ModT` clone rebinding `Variable` and `Tensor` buffer slots directly.

        Args:
            params: Trainable parameter `TensorTree` mapping (flat or nested).
            buffers: Non-trainable buffer `TensorTree` mapping (flat or nested).

        Returns:
            Result[CompilerDomainError, _ModT]: Fresh `_ModT` clone or `Err`.
        """
        cloned: _ModT = copy.deepcopy(module)
        t_vars = cloned.trainable_variables
        nt_vars = cloned.non_trainable_variables
        t_bufs = cloned._tensor_buffers

        p_res = _extract_tf_state_leaves(
            params,
            prefix="param",
            expected_count=len(t_vars),
            arity_invariant="trainable_param_arity",
            tree_label="params",
        )
        if isinstance(p_res, Err):
            return p_res
        b_res = _extract_tf_state_leaves(
            buffers,
            prefix="buffer",
            expected_count=len(nt_vars) + len(t_bufs),
            arity_invariant="non_trainable_buffer_arity",
            tree_label="buffers",
        )
        if isinstance(b_res, Err):
            return b_res

        replacements: dict[int, CompilerTensor] = {}
        for var, new_ct in zip(t_vars, p_res.value, strict=False):
            old_ct = _backing_compiler_tensor(var)
            replacements[id(old_ct)] = new_ct
            var._rebind_tensor(new_ct)

        for var, new_ct in zip(nt_vars, b_res.value[: len(nt_vars)], strict=False):
            old_ct = _backing_compiler_tensor(var)
            replacements[id(old_ct)] = new_ct
            var._rebind_tensor(new_ct)

        for t_buf, new_ct in zip(t_bufs, b_res.value[len(nt_vars) :], strict=False):
            old_ct = _backing_compiler_tensor(t_buf)
            replacements[id(old_ct)] = new_ct
            t_buf._rebind_tensor(new_ct)

        all_mods: list[Module] = [cloned, *cloned.submodules]
        for mod_node in all_mods:
            for tb_alias in mod_node._direct_tensor_buffers:
                alias_ct = _backing_compiler_tensor(tb_alias)
                if id(alias_ct) in replacements:
                    tb_alias._rebind_tensor(replacements[id(alias_ct)])

        _rebind_hybrid_keras_sublayers(cloned, replacements)
        return Ok(cloned)

    def _reconstruct(
        params: TensorTree,
        buffers: TensorTree,
    ) -> Result[CompilerDomainError, _OutModT]:
        """Project `_reconstruct_typed` into `Result[CompilerDomainError, _OutModT]`.

        Args:
            params: Trainable parameter `TensorTree` mapping (flat or nested).
            buffers: Non-trainable buffer `TensorTree` mapping (flat or nested).

        Returns:
            Result[CompilerDomainError, _OutModT]: Reconstructed module projected via `wrap_mod`, or `Err`.
        """
        rec_res = _reconstruct_typed(params, buffers)
        if isinstance(rec_res, Err):
            return rec_res
        return Ok(wrap_mod(rec_res.value))

    def _pure_forward(
        params: TensorTree,
        buffers: TensorTree,
        inputs: tuple[CompilerTensor, ...],
    ) -> Result[CompilerDomainError, tuple[TensorTree, TensorTree]]:
        """Execute a side-effect-free forward pass on a freshly reconstructed `Module` clone.

        Args:
            params: Trainable parameter `TensorTree`.
            buffers: Non-trainable buffer `TensorTree`.
            inputs: Tuple of positional compiler `Tensor` arguments.

        Returns:
            Result[CompilerDomainError, tuple[TensorTree, TensorTree]]:
                `Ok((outputs_tree, updated_buffers_tree))` or `Err`.
        """
        rebuilt_res = _reconstruct_typed(params, buffers)
        if isinstance(rebuilt_res, Err):
            return rebuilt_res
        isolated_mod = rebuilt_res.value
        isolated_cand: FrontendModule = isolated_mod
        tf_inputs = tuple(_wrap_tensor(inp) for inp in inputs)
        enter_pure_functional_trace()
        try:
            raw_out: Tensor | Sequence[Tensor] | Mapping[str, Tensor]
            if isinstance(isolated_cand, CallableModuleProtocol):
                raw_out = isolated_cand(*tf_inputs)
            elif len(tf_inputs) == 1:
                raw_out = tf_inputs[0]
            elif len(tf_inputs) > 1:
                raw_out = tf_inputs
            else:
                raw_out = _wrap_tensor(as_eager_tensor(0.0, dtype="float32"))
            out_tree_res = _output_to_tensor_tree(raw_out)
            if isinstance(out_tree_res, Err):
                return out_tree_res
            out_val = out_tree_res.value
            if _tracer.is_tracing and _tracer.active_graph is not None:
                cast_remap = _canonicalize_traced_graph(_tracer.active_graph)
                out_val = _remap_traced_tree_proxies(out_val, cast_remap)
                out_val = _ensure_traced_tree_nodes(out_val, _tracer.active_graph)
            post_buffers: list[Variable | Tensor] = [
                *isolated_mod.non_trainable_variables,
                *isolated_mod._tensor_buffers,
            ]
            updated_buffers: dict[str, TensorTree] = {
                f"buffer_{idx:04d}": _backing_compiler_tensor(b)
                for idx, b in enumerate(post_buffers)
            }
            return Ok((out_val, updated_buffers))
        finally:
            exit_pure_functional_trace()

    return Ok(
        FunctionalizedModule(
            trainable_params=trainable_tree,
            non_trainable_buffers=buffer_tree,
            pure_forward=_pure_forward,
            reconstruct=_reconstruct,
        )
    )


def functionalize_tf_module(
    module: FrontendModule,
) -> Result[CompilerDomainError, FunctionalizedModule[FrontendModule]]:
    """Decompose a stateful OOP `tf.Module` or `tf.keras.Model` into a pure `FunctionalizedModule`.

    Args:
        module: Callable `zero_tensorflow.Module`, bare `tf.Module()`, or built `tf.keras.Model` / `Layer`.

    Returns:
        Result[CompilerDomainError, FunctionalizedModule[FrontendModule]]: Pure functionalized module bundle,
            or `Err(InvariantViolationFault)` if `module` is an uncallable subclass or unbuilt layer.
    """
    if isinstance(module, KerasLayer):
        return _functionalize_keras_model_for_tf(module)
    return _functionalize_oop_tf_module(module, _identity_frontend_module)


def _index_tf_module_weight_paths(
    root: Module,
) -> dict[str, tuple[bool, str, CompilerTensor]]:
    """Index trainable parameter and non-trainable buffer slots on `root` by flat and dotted paths.

    Args:
        root: `Module` hierarchy (including child `Module`s, `Tensor` buffers, and hybrid `KerasLayer`s).

    Returns:
        dict[str, tuple[bool, str, CompilerTensor]]: Mapping from slot identifier (`param_0000`, `param_0`,
            `buffer_0000`, `buffer_0`, or dotted attribute path such as `fc1.kernel`) to
            `(is_trainable, canonical_flat_key, current_compiler_tensor)`.
    """
    id_to_slot: dict[int, tuple[bool, str, CompilerTensor]] = {}
    path_to_slot: dict[str, tuple[bool, str, CompilerTensor]] = {}

    for idx, var in enumerate(root.trainable_variables):
        flat_k = f"param_{idx:04d}"
        ct = _backing_compiler_tensor(var)
        entry = (True, flat_k, ct)
        id_to_slot[id(var)] = entry
        id_to_slot[id(ct)] = entry
        path_to_slot[flat_k] = entry
        path_to_slot[f"param_{idx}"] = entry

    all_buffers: list[Variable | Tensor] = [
        *root.non_trainable_variables,
        *root._tensor_buffers,
    ]
    for idx, buf in enumerate(all_buffers):
        flat_k = f"buffer_{idx:04d}"
        ct = _backing_compiler_tensor(buf)
        entry = (False, flat_k, ct)
        id_to_slot[id(buf)] = entry
        id_to_slot[id(ct)] = entry
        path_to_slot[flat_k] = entry
        path_to_slot[f"buffer_{idx}"] = entry

    active_mods: set[int] = set()
    visited_keras: set[tuple[int, str]] = set()

    def _walk_entry(
        item: (
            TensorOperand
            | Module
            | KerasLayer
            | _KerasTrackedEntry
            | _ZkTensorLike
            | _ZkConfigValue
        ),
        cur_path: str,
    ) -> None:
        """Register weight/buffer leaves or recurse into child modules, Keras layers, and containers.

        Args:
            item: Tracked attribute value, submodule, hybrid Keras layer, or container element.
            cur_path: Dotted hierarchical path leading to `item`.
        """
        if id(item) in id_to_slot:
            path_to_slot[cur_path] = id_to_slot[id(item)]
            return
        if isinstance(item, (KerasVariable, KerasTensor)):
            sub_obj = item._value if isinstance(item, KerasVariable) else item.data
            if id(sub_obj) in id_to_slot:
                path_to_slot[cur_path] = id_to_slot[id(sub_obj)]
            return
        if isinstance(item, Module):
            _walk_module(item, cur_path)
            return
        if isinstance(item, KerasLayer):
            _walk_keras_layer(item, cur_path)
            return
        if isinstance(item, Mapping):
            for mk, mv in item.items():
                _walk_entry(mv, f"{cur_path}.{mk}")
            return
        if isinstance(item, (list, tuple)):
            for mi, mv in enumerate(item):
                _walk_entry(mv, f"{cur_path}.{mi}")

    def _walk_keras_layer(cur_layer: KerasLayer, prefix: str) -> None:
        """Traverse `cur_layer._tracked_attrs` and `cur_layer._extra_sublayers()` without reflection.

        Args:
            cur_layer: Hybrid `zero_keras.layers.Layer` node.
            prefix: Dotted path prefix leading to `cur_layer`.
        """
        visit_key = (id(cur_layer), prefix)
        if visit_key in visited_keras:
            return
        visited_keras.add(visit_key)
        for attr_name, attr_val in cur_layer._tracked_attrs.items():
            child_path = f"{prefix}.{attr_name}"
            _walk_entry(attr_val, child_path)
        for extra_idx, extra_sub in enumerate(cur_layer._extra_sublayers()):
            _walk_keras_layer(extra_sub, f"{prefix}.{extra_idx}")
            _walk_keras_layer(extra_sub, f"{prefix}.layers.{extra_idx}")
            _walk_keras_layer(extra_sub, f"{prefix}.{extra_sub.name}")

    def _walk_module(cur_mod: Module, prefix: str) -> None:
        """Traverse `cur_mod._tracked_attrs` without `getattr` or `__dict__` reflection.

        Args:
            cur_mod: Current `Module` node.
            prefix: Dotted path prefix for `cur_mod` (empty string at `root`).
        """
        mod_id = id(cur_mod)
        if mod_id in active_mods:
            return
        active_mods.add(mod_id)
        try:
            cur_mod._sync_state()
            for attr_name, attr_val in cur_mod._tracked_attrs.items():
                child_path = f"{prefix}.{attr_name}" if prefix else attr_name
                _walk_entry(attr_val, child_path)
        finally:
            active_mods.remove(mod_id)

    _walk_module(root, "")
    return path_to_slot


def hydrate_tf_module_from_archive(
    module: _ModT,
    archive: FrozenTensorArchive,
    mapping: Mapping[str, str],
    *,
    transpose_linear: Sequence[str] = (),
    permute_conv_oihw_to_hwio: Sequence[str] = (),
) -> Result[CompilerDomainError, _ModT]:
    """Hydrate a `zero_tensorflow.Module` from a canonical `FrozenTensorArchive`.

    Resolves functionalized keys (`param_0000`, `param_0`, `buffer_0000`, `buffer_0`) and dotted
    attribute paths across `Module`s, containers, non-`Variable` `Tensor` buffers, and hybrid
    `ztf.keras.layers` sublayers (`fc1.kernel`, `bn.moving_mean`, `rope.0`), applies optional 2-D
    linear `(1, 0)` transpose or `OIHW -> HWIO` 4-D convolution kernel permutation, and returns a
    pure reconstructed `_ModT` clone.

    Args:
        module: Template `zero_tensorflow.Module` subclass instance.
        archive: Immutable `FrozenTensorArchive` containing flat numeric payloads.
        mapping: Mapping from target module parameter/buffer slot path to archive entry key.
        transpose_linear: Optional slot paths or archive keys whose 2-D matrices require `(1, 0)` transpose.
        permute_conv_oihw_to_hwio: Optional slot paths or archive keys whose 4-D conv kernels are stored in `OIHW`.

    Returns:
        Result[CompilerDomainError, _ModT]: `Ok(hydrated_module)` or `Err(CompilerDomainError)`.
    """
    fn_res = _functionalize_oop_tf_module(module, _identity_typed_module)
    if isinstance(fn_res, Err):
        return fn_res
    fm = fn_res.value

    with EagerMode():
        slot_index = _index_tf_module_weight_paths(module)
        raw_archive = archive.to_dict()
        transpose_set = set(transpose_linear)
        permute_conv_set = set(permute_conv_oihw_to_hwio)

        new_params: dict[str, TensorTree] = (
            dict(fm.trainable_params) if isinstance(fm.trainable_params, Mapping) else {}
        )
        new_buffers: dict[str, TensorTree] = (
            dict(fm.non_trainable_buffers) if isinstance(fm.non_trainable_buffers, Mapping) else {}
        )

        for slot_path, archive_key in mapping.items():
            if slot_path not in slot_index:
                return Err(
                    InvariantViolationFault(
                        subsystem="tensorflow.hydrate",
                        invariant="known_weight_slot",
                        context=f"Unknown weight or buffer slot {slot_path!r} on module {module.name!r}.",
                    )
                )
            if archive_key not in raw_archive:
                return Err(
                    InvariantViolationFault(
                        subsystem="tensorflow.hydrate",
                        invariant="archive_key_present",
                        context=(
                            f"Archive key {archive_key!r} for slot {slot_path!r} "
                            "not found in FrozenTensorArchive."
                        ),
                    )
                )
            is_trainable, flat_key, cur_tensor = slot_index[slot_path]
            slot_shape = tuple(
                int(d) for d in cur_tensor.shape if isinstance(d, int) and not isinstance(d, bool)
            )
            expected_numel = math.prod(slot_shape) if slot_shape else 1
            flat_vals = raw_archive[archive_key]
            if len(flat_vals) != expected_numel:
                return Err(
                    InvariantViolationFault(
                        subsystem="tensorflow.hydrate",
                        invariant="archive_shape_numel_match",
                        context=(
                            f"Archive key {archive_key!r} has {len(flat_vals)} elements, "
                            f"expected {expected_numel} for slot {slot_path!r} of shape {slot_shape!r}."
                        ),
                    )
                )
            dt_str = cur_tensor.dtype.value
            if (slot_path in transpose_set or archive_key in transpose_set) and len(
                slot_shape
            ) == 2:
                src_2d = (slot_shape[1], slot_shape[0])
                mat_2d = materialize_archive_tensors(archive, {archive_key: src_2d}, dtype=dt_str)[
                    archive_key
                ]
                hydrated_t = as_eager_tensor(_zk_ops.transpose(mat_2d, (1, 0)))
            elif (slot_path in permute_conv_set or archive_key in permute_conv_set) and len(
                slot_shape
            ) == 4:
                src_oihw = (slot_shape[3], slot_shape[2], slot_shape[0], slot_shape[1])
                mat_4d = materialize_archive_tensors(
                    archive, {archive_key: src_oihw}, dtype=dt_str
                )[archive_key]
                hydrated_t = permute_4d_conv_kernel(
                    mat_4d, ConvKernelLayout.OIHW, ConvKernelLayout.HWIO
                )
            else:
                hydrated_t = materialize_archive_tensors(
                    archive, {archive_key: slot_shape}, dtype=dt_str
                )[archive_key]

            if is_trainable:
                new_params[flat_key] = hydrated_t
            else:
                new_buffers[flat_key] = hydrated_t

        return fm.reconstruct(new_params, new_buffers)


TENSORFLOW_FRONTEND_CONTRACT: FrontendDialectContract[
    Tensor,
    DType,
    DeviceSpec,
    FrontendModule,
    Generator,
] = FrontendDialectContract(
    dialect_name="tensorflow",
    spatial_layout=SpatialLayout.NHWC,
    state_paradigm=StateParadigm.STATEFUL_OOP,
    tensor_iso=TF_TENSOR_ISO,
    dtype_codec=TF_DTYPE_CODEC,
    device_codec=TF_DEVICE_CODEC,
    functionalize_module=functionalize_tf_module,
    rng_discipline=TF_RNG_DISCIPLINE,
)

TENSORFLOW_EQUALITY_WITNESSES: DialectEqualityWitnesses[
    Tensor,
    DType,
    DeviceSpec,
    Generator,
] = DialectEqualityWitnesses(
    frontend_tensor_eq=TF_TENSOR_EQ,
    compiler_tensor_eq=COMPILER_TENSOR_EQ,
    dtype_eq=DTYPE_EQ,
    device_eq=DEVICE_SPEC_EQ,
    rng_eq=GENERATOR_EQ,
)


class _SampleAffineModule(Module):
    """Canonical stateful OOP `tf.Module` sample with trainable weights and non-trainable step buffer."""

    def __init__(self) -> None:
        """Initialize `_SampleAffineModule` with a trainable weight matrix and non-trainable bias buffer."""
        super().__init__(name="law_affine")
        from zero_tensorflow.core_tensor import Variable

        self.weight = Variable([[1.0, -1.0], [0.5, 2.0], [-0.5, 1.5]], dtype=DType.Float32)
        self.offset = Variable([0.25, -0.25], dtype=DType.Float32, trainable=False)

    def __call__(self, *inputs: Tensor) -> Tensor:
        """Compute `inputs[0] @ weight + offset`.

        Args:
            *inputs: Input tensors where `inputs[0]` has shape `(batch, 3)`.

        Returns:
            Tensor: Affine transformed tensor of shape `(batch, 2)`.
        """
        x = inputs[0]
        return (x @ self.weight) + self.offset


def build_tensorflow_dialect_law_samples() -> DialectLawSamples[
    Tensor,
    DType,
    DeviceSpec,
    FrontendModule,
    Generator,
]:
    """Construct canonical sample values across all 5 axes of `TENSORFLOW_FRONTEND_CONTRACT`.

    Returns:
        DialectLawSamples[Tensor, DType, DeviceSpec, FrontendModule, Generator]: Sample bundle for law checks.
    """
    c_t1 = as_eager_tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype="float32")
    c_t2 = as_eager_tensor([10, 20], dtype="int32")
    tf_t1 = _wrap_tensor(c_t1)
    tf_t2 = _wrap_tensor(c_t2)

    sample_mod = _SampleAffineModule()

    return DialectLawSamples(
        frontend_tensors=(tf_t1, tf_t2),
        compiler_tensors=(c_t1, c_t2),
        frontend_dtypes=(DType.Float32, DType.Float64, DType.Int32, DType.Bool),
        compiler_dtypes=(MscDType.float32, MscDType.float64, MscDType.int32, MscDType.bool),
        frontend_devices=(
            DeviceSpec(device_type="CPU", device_index=0),
            DeviceSpec(device_type="GPU", device_index=0),
            DeviceSpec(device_type="WEBGPU", device_index=0),
        ),
        compiler_devices=(
            Device(DeviceType.CPU, 0),
            Device(DeviceType.GPU, 0),
            Device(DeviceType.WEBGPU, 0),
        ),
        sample_modules=(sample_mod,),
        sample_inputs=(c_t1,),
        sample_rngs=(Generator(seed=0), Generator(seed=42)),
    )


def verify_tensorflow_frontend_contract() -> Validation[NonEmpty[CompilerDomainError], None]:
    """Verify all 5 algebraic laws of `TENSORFLOW_FRONTEND_CONTRACT` on canonical samples.

    Returns:
        Validation[NonEmpty[CompilerDomainError], None]: `Valid(None)` when all laws hold.
    """
    return verify_frontend_dialect_laws(
        TENSORFLOW_FRONTEND_CONTRACT,
        TENSORFLOW_EQUALITY_WITNESSES,
        build_tensorflow_dialect_law_samples(),
    )


def verify_tf_keras_tensor_iso() -> Validation[NonEmpty[CompilerDomainError], None]:
    """Verify round-trip isomorphism laws of `TF_KERAS_TENSOR_ISO` between `Tensor` and `KerasTensor`.

    Returns:
        Validation[NonEmpty[CompilerDomainError], None]: `Valid(None)` when round-trip laws hold.
    """
    from zero_keras.typeclasses import KERAS_TENSOR_EQ

    c_t1 = as_eager_tensor([[1.0, 2.0], [3.0, 4.0]], dtype="float32")
    c_t2 = as_eager_tensor([5, 6, 7], dtype="int32")
    tf_samples = (_wrap_tensor(c_t1), _wrap_tensor(c_t2))
    kt_samples = (
        KerasTensor(shape=(2, 2), dtype="float32", data=c_t1),
        KerasTensor(shape=(3,), dtype="int32", data=c_t2),
    )
    return verify_checked_iso_laws(
        TF_KERAS_TENSOR_ISO,
        TF_TENSOR_EQ,
        KERAS_TENSOR_EQ,
        tf_samples,
        kt_samples,
        label="TF_KERAS_TENSOR_ISO",
    )


__all__ = [
    "CallableModuleProtocol",
    "FrontendModule",
    "GENERATOR_EQ",
    "TENSORFLOW_EQUALITY_WITNESSES",
    "TENSORFLOW_FRONTEND_CONTRACT",
    "TF_KERAS_TENSOR_ISO",
    "TF_RNG_DISCIPLINE",
    "TF_TENSOR_ISO",
    "build_tensorflow_dialect_law_samples",
    "functionalize_tf_module",
    "hydrate_tf_module_from_archive",
    "verify_tensorflow_frontend_contract",
    "verify_tf_keras_tensor_iso",
]
