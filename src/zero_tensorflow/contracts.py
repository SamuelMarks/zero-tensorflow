"""Parametric `FrontendDialectContract` witness and law-verification suite for `zero_tensorflow`.

Implements `TENSORFLOW_FRONTEND_CONTRACT` connecting `zero_tensorflow` tensors, `DType`s,
`DeviceSpec`s, stateful OOP `tf.Module` containers, and `tf.random.Generator` PRNG state
to `ml_switcheroo_compiler`'s algebraic dialect conversion and state-lifting pipeline,
as well as `TF_KERAS_TENSOR_ISO` composing directly with `zero_keras.contracts.KERAS_TENSOR_ISO`.
"""

from __future__ import annotations

import copy
import uuid
from collections.abc import Mapping, Sequence
from typing import Protocol, TypeAlias, runtime_checkable

from zero_tensorflow._typing import TensorOperand, as_operand
from zero_tensorflow.autodiff import _canonicalize_traced_tf_graph
from zero_tensorflow.core_tensor import (
    Tensor,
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

from ml_switcheroo_compiler.contracts import (
    CheckedIso,
    DialectEqualityWitnesses,
    DialectLawSamples,
    FrontendDialectContract,
    FunctionalizedModule,
    RNGDisciplineWitness,
    SpatialLayout,
    StateParadigm,
    TensorTree,
    verify_checked_iso_laws,
    verify_frontend_dialect_laws,
)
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
from zero_keras.layers import Layer as KerasLayer
from zero_keras.ops.core import as_eager_tensor
from zero_keras.tensors import KerasTensor

FrontendModule: TypeAlias = "Module | KerasLayer"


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
            sub._weights = [replacements.get(id(w), w) for w in sub._weights]
            sub._trainable_weights = [replacements.get(id(w), w) for w in sub._trainable_weights]
            sub._non_trainable_weights = [
                replacements.get(id(w), w) for w in sub._non_trainable_weights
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
                _canonicalize_traced_tf_graph(_tracer.active_graph)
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


def functionalize_tf_module(
    module: FrontendModule,
) -> Result[CompilerDomainError, FunctionalizedModule[FrontendModule]]:
    """Decompose a stateful OOP `tf.Module` or `tf.keras.Model` into a pure `FunctionalizedModule`.

    Args:
        module: Callable `zero_tensorflow.Module` or built `tf.keras.Model` / `Layer` instance.

    Returns:
        Result[CompilerDomainError, FunctionalizedModule[FrontendModule]]: Pure functionalized module bundle,
            or `Err(InvariantViolationFault)` if `module` is not callable or unbuilt.
    """
    if isinstance(module, KerasLayer):
        return _functionalize_keras_model_for_tf(module)

    if not isinstance(module, CallableModuleProtocol):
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
            f"param_{idx:04d}": _to_tensor(v) for idx, v in enumerate(module.trainable_variables)
        }
        buffer_tree: dict[str, TensorTree] = {
            f"buffer_{idx:04d}": _to_tensor(v)
            for idx, v in enumerate(module.non_trainable_variables)
        }

    def _reconstruct(
        params: TensorTree,
        buffers: TensorTree,
    ) -> Result[CompilerDomainError, FrontendModule]:
        """Reconstruct an isolated `Module` clone rebinding `Variable._tensor` slots directly without `assign`.

        Args:
            params: Trainable parameter `TensorTree` mapping (flat or nested).
            buffers: Non-trainable buffer `TensorTree` mapping (flat or nested).

        Returns:
            Result[CompilerDomainError, FrontendModule]: Fresh `Module` clone or `Err`.
        """
        cloned = copy.deepcopy(module)
        t_vars = cloned.trainable_variables
        nt_vars = cloned.non_trainable_variables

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
            expected_count=len(nt_vars),
            arity_invariant="non_trainable_buffer_arity",
            tree_label="buffers",
        )
        if isinstance(b_res, Err):
            return b_res

        replacements: dict[int, CompilerTensor] = {}
        for var, new_ct in zip(t_vars, p_res.value, strict=False):
            if var._tensor is not None:
                replacements[id(var._tensor)] = new_ct
            var._rebind_tensor(new_ct)

        for var, new_ct in zip(nt_vars, b_res.value, strict=False):
            if var._tensor is not None:
                replacements[id(var._tensor)] = new_ct
            var._rebind_tensor(new_ct)

        _rebind_hybrid_keras_sublayers(cloned, replacements)
        return Ok(cloned)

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
        rebuilt_res = _reconstruct(params, buffers)
        if isinstance(rebuilt_res, Err):
            return rebuilt_res
        isolated_raw = rebuilt_res.value
        isolated_mod = isolated_raw if isinstance(isolated_raw, Module) else module
        callable_iso = isolated_raw if isinstance(isolated_raw, CallableModuleProtocol) else module
        tf_inputs = tuple(_wrap_tensor(inp) for inp in inputs)
        enter_pure_functional_trace()
        try:
            raw_out = callable_iso(*tf_inputs)
            out_tree_res = _output_to_tensor_tree(raw_out)
            if isinstance(out_tree_res, Err):
                return out_tree_res
            out_val = out_tree_res.value
            if _tracer.is_tracing and _tracer.active_graph is not None:
                _canonicalize_traced_tf_graph(_tracer.active_graph)
                out_val = _ensure_traced_tree_nodes(out_val, _tracer.active_graph)
            updated_buffers: dict[str, TensorTree] = {
                f"buffer_{idx:04d}": _to_tensor(v)
                for idx, v in enumerate(isolated_mod.non_trainable_variables)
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
    "verify_tensorflow_frontend_contract",
    "verify_tf_keras_tensor_iso",
]
