"""Wave 4C verification suite for `TfTensor`-preserving `ztf.keras.layers`, buffer lifting, and 23-backend AoT lowering.

Verifies:
1. All 14 wrapped `ztf.keras.layers` (`Dense`, `Conv2D`, `Embedding`, `BatchNormalization`,
   `LayerNormalization`, `RMSNormalization`, `MultiHeadAttention`, `GroupQueryAttention`,
   `GroupedQueryAttention`, `RotaryEmbedding`, `Flatten`, `ReLU`, `GELU`, `Activation`) accept
   `ztf.Tensor` inputs and return exact `ztf.Tensor` outputs under `mypy --strict`, with full
   bidirectional weight synchronization on `ztf.Module`.
2. Non-optional `ztf.constant(...) -> ztf.Tensor` typing and 3-D x 2-D / 4-D batched `ztf.matmul`
   and `ztf.linalg.matmul` in Eager, `@ztf.function`, and `TENSORFLOW_FRONTEND_CONTRACT` AoT modes.
3. Non-`Variable` `ztf.Tensor` buffer capture on `ztf.Module` (direct, tuple, list, dict, child
   `Module`, and deduplicated aliases) lifting into `FunctionalizedModule.non_trainable_buffers`
   with zero multi-element Python-list `Constant` nodes.
4. Bare parameterless `ztf.Module()` functionalization, `Square(x) -> Mul(x, x)` and identity
   `Cast` elision in `_canonicalize_traced_graph`, `hydrate_tf_module_from_archive`, and lowering
   across all 23 `BackendRegistry` compiler targets (including `webgpu` and `edge_webgl`).
"""

from __future__ import annotations

import importlib.util
import math
import sys
from collections.abc import Mapping, Sequence

import zero_tensorflow as ztf
from zero_tensorflow._keras_layers import (
    _unwrap_kw_for_keras,
    _unwrap_nested_for_keras,
    _unwrap_pos_for_keras,
    _wrap_keras_tensor_output,
)
from zero_tensorflow._typing import TensorOperand
from zero_tensorflow.contracts import (
    TENSORFLOW_FRONTEND_CONTRACT,
    _canonicalize_traced_graph,
    _remap_traced_tree_proxies,
    functionalize_tf_module,
    hydrate_tf_module_from_archive,
)
from zero_tensorflow.core_tensor import _to_tensor
from zero_tensorflow.errors_adt import ZeroTensorFlowError

import pytest
from ml_switcheroo_compiler import FrozenTensorArchive
from ml_switcheroo_compiler.backends.common.domain_eager_helpers import (
    lower_graph_for_backend,
    normalize_graph_input_nodes,
    sanitize_graph_node_identifiers,
)
from ml_switcheroo_compiler.backends.edge.onnx import ONNXCodeGenerator
from ml_switcheroo_compiler.backends.registry import BackendRegistry
from ml_switcheroo_compiler.contracts import (
    TensorTree,
    trace_functionalized_module_to_proven_graph,
)
from ml_switcheroo_compiler.contracts.verification import (
    trace_and_verify_module,
    validate_edge_artifact,
)
from ml_switcheroo_compiler.core.dtype import DType as CompilerDType
from ml_switcheroo_compiler.core.tensor import Tensor as CompilerTensor
from ml_switcheroo_compiler.core.tensor import TensorConfig
from ml_switcheroo_compiler.tracing import ProxyTensor, TracerSession
from ml_switcheroo_ir import DType as IrDType
from ml_switcheroo_ir import LogicalGraph, LogicalNode
from ml_switcheroo_ir import TensorSpec as IrTensorSpec
from ml_switcheroo_ir.typeclasses import Err, Ok
from ml_switcheroo_ir.validation import audit_graph_grounding
from zero_keras.core_layers import NestedTensorLike as _ZkNestedTensorLike
from zero_keras.ops.core import as_eager_tensor
from zero_keras.tensors import KerasTensor
from zero_keras.tensors import Variable as KerasVariable
from zero_keras.types import ConfigValue as _ZkConfigValue
from zero_keras.types import TensorLike as _ZkTensorLike

ALL_23_COMPILER_BACKENDS: tuple[str, ...] = (
    "pure_python",
    "numpy",
    "jax",
    "pytorch",
    "tensorflow",
    "keras",
    "mlx",
    "dask",
    "numba",
    "cupy",
    "sparse",
    "awkward",
    "dpnp",
    "pyarrow_compute",
    "llvm_cpp",
    "cuda",
    "rocm",
    "metal",
    "webgpu",
    "edge_wasm_simd",
    "edge_webgl",
    "edge_onnx",
    "edge_stablehlo",
)

EDGE_VALIDATED_BACKENDS: frozenset[str] = frozenset(
    {
        "edge_onnx",
        "edge_stablehlo",
        "edge_wasm_simd",
        "webgpu",
        "edge_webgl",
    }
)


def _scalar_float(t: ztf.Tensor) -> float:
    """Extract a Python `float` from a scalar or non-empty `ztf.Tensor`.

    Args:
        t: Source `ztf.Tensor`.

    Returns:
        float: First scalar float value.
    """
    vals = ztf.debugging._flatten_floats(t)
    return float(vals[0]) if vals else 0.0


class _CustomNumpyOperand:
    """Pure-Python `NumpyConvertibleProtocol` test double covering fallback unwrapping branches."""

    def numpy(self) -> list[float]:
        """Return a 1-D list payload convertible via `_to_tensor`.

        Returns:
            list[float]: Two-element float list `[1.0, 2.0]`.
        """
        return [1.0, 2.0]


class _UncallableWave4CSubModule(ztf.Module):
    """User `ztf.Module` subclass omitting `__call__` to verify `Err` on functionalization/hydration."""


class _ChildBufferModule(ztf.Module):
    """Child `ztf.Module` owning a non-`Variable` `ztf.Tensor` buffer attribute."""

    def __init__(self, shared_buf: ztf.Tensor) -> None:
        """Initialize `_ChildBufferModule` with an owned buffer and an aliased shared buffer.

        Args:
            shared_buf: Shared `ztf.Tensor` buffer also referenced on the parent `Module`.
        """
        super().__init__(name="child_buf_mod")
        self.child_scale: ztf.Tensor = ztf.constant([0.5, 1.5, 2.0, 0.25], dtype=ztf.float32)
        self.shared_alias: ztf.Tensor = shared_buf


class _NestedBuffersModule(ztf.Module):
    """`ztf.Module` exercising direct, tuple, list, dict, child, uninitialized, and Variable-aliased buffers."""

    def __init__(self) -> None:
        """Initialize `_NestedBuffersModule` with trainable `Variable` and nested `ztf.Tensor` buffers."""
        super().__init__(name="nested_buffers_mod")
        self.weight: ztf.Variable = ztf.Variable(
            [[1.0, 0.0, 0.5, -0.5], [0.0, 1.0, -0.5, 0.5]],
            dtype=ztf.float32,
        )
        self.bn_mean: ztf.Tensor = ztf.constant([0.1, -0.1, 0.2, -0.2], dtype=ztf.float32)
        cos_buf: ztf.Tensor = ztf.constant([1.0, 0.5, 0.5, 1.0], dtype=ztf.float32)
        sin_buf: ztf.Tensor = ztf.constant([0.0, 0.25, -0.25, 0.0], dtype=ztf.float32)
        self.rope: tuple[ztf.Tensor, ztf.Tensor] = (cos_buf, sin_buf)
        self.masks: list[ztf.Tensor] = [ztf.constant([1.0, 1.0, 1.0, 1.0], dtype=ztf.float32)]
        self.cache: dict[str, ztf.Tensor] = {
            "offset": ztf.constant([0.05, 0.05, 0.05, 0.05], dtype=ztf.float32)
        }
        self.uninit_placeholder: ztf.Tensor = ztf.Tensor()
        # Tensor sharing the exact backing CompilerTensor of `self.weight` must NOT duplicate as a buffer
        self.var_shadow: ztf.Tensor = ztf.Tensor(_to_tensor(self.weight))
        self.child: _ChildBufferModule = _ChildBufferModule(cos_buf)
        self.child_dup: _ChildBufferModule = self.child

    def __call__(self, *inputs: ztf.Tensor) -> ztf.Tensor:
        """Compute affine projection modulated by all lifted `ztf.Tensor` buffer attributes.

        Args:
            *inputs: Input tensor tuple where `inputs[0]` has shape `(B, 2)`.

        Returns:
            ztf.Tensor: Modulated output tensor of shape `(B, 4)`.
        """
        h: ztf.Tensor = ztf.matmul(inputs[0], self.weight) - self.bn_mean
        h = h * self.rope[0] + self.rope[1]
        h = h * self.masks[0] + self.cache["offset"]
        return h * self.child.child_scale


class _TrailingCastAndSquareModule(ztf.Module):
    """`ztf.Module` testing `Square(x) -> Mul(x, x)` and interior/trailing identity `Cast` elision."""

    def __init__(self, mode: str) -> None:
        """Initialize `_TrailingCastAndSquareModule`.

        Args:
            mode: Output structure mode (`'single'`, `'tuple'`, `'dict'`, or `'passthrough'`).
        """
        super().__init__(name=f"cast_sq_{mode}")
        self.mode: str = mode
        self.scale: ztf.Variable = ztf.Variable([1.5, 0.5], dtype=ztf.float32)

    def __call__(
        self,
        *inputs: ztf.Tensor,
    ) -> ztf.Tensor | Sequence[ztf.Tensor] | Mapping[str, ztf.Tensor]:
        """Apply redundant float32 casts and `ztf.math.square` before returning structured output.

        Args:
            *inputs: Input `float32` tensor `(B, 2)`.

        Returns:
            ztf.Tensor | Sequence[ztf.Tensor] | Mapping[str, ztf.Tensor]: Canonicalizable output.
        """
        x = inputs[0]
        if self.mode == "passthrough":
            return ztf.cast(x, ztf.float32)
        x_cast = ztf.cast(x, ztf.float32)
        sq = ztf.math.square(x_cast) * self.scale
        tail = ztf.cast(sq, ztf.float32)
        if self.mode == "tuple":
            return (tail, ztf.cast(x_cast + self.scale, ztf.float32))
        if self.mode == "dict":
            return {"out": tail}
        return tail


class _KerasVariableCarrierLayer(ztf.keras.layers.Layer):
    """Custom `zero_keras` layer storing both a `KerasVariable` weight and a `KerasTensor` buffer."""

    def __init__(self) -> None:
        """Initialize `_KerasVariableCarrierLayer` with a `KerasVariable` and `KerasTensor` buffer."""
        super().__init__(name="kv_carrier")
        self.kv_scale: KerasVariable = self.add_variable(
            shape=(2,),
            initializer="ones",
            dtype="float32",
            trainable=True,
            name="kv_scale",
        )
        self._weights.append(self.kv_scale)
        self._trainable_weights.append(self.kv_scale)
        kt_buf = KerasTensor(
            shape=(2,),
            dtype="float32",
            data=[0.25, -0.25],
        )
        self.kt_shift: KerasTensor = kt_buf
        self._weights.append(kt_buf)
        self._non_trainable_weights.append(kt_buf)
        self.unregistered_kt: KerasTensor = KerasTensor(
            shape=(1,),
            dtype="float32",
            data=as_eager_tensor([9.0], dtype="float32"),
        )
        self.unregistered_kv: KerasVariable = self.add_variable(
            shape=(1,),
            initializer="zeros",
            dtype="float32",
            trainable=False,
            name="unregistered_kv",
        )
        self.built = True

    def call(
        self,
        inputs: _ZkNestedTensorLike,
        *args: _ZkTensorLike,
        **kwargs: _ZkConfigValue | _ZkTensorLike,
    ) -> _ZkTensorLike:
        """Compute `inputs * kv_scale + kt_shift`.

        Args:
            inputs: Input tensor `(B, 2)`.
            *args: Unused positional arguments.
            **kwargs: Unused keyword arguments.

        Returns:
            _ZkTensorLike: Scaled and shifted tensor `(B, 2)`.
        """
        del args, kwargs
        narrowed: _ZkTensorLike = 0.0 if isinstance(inputs, Mapping) or inputs is None else inputs
        scaled = ztf.keras.ops.multiply(narrowed, self.kv_scale)
        return ztf.keras.ops.add(scaled, self.kt_shift)


class _HydratableCompositeModule(ztf.Module):
    """Composite `ztf.Module` combining `Variable`, scalar weight, buffers, `Sequential`, `Conv2D`, `Dense`, and `BN`."""

    def __init__(self) -> None:
        """Initialize and eagerly build all hybrid sublayers on sample inputs."""
        super().__init__(name="hydratable_composite")
        self.scalar_gain: ztf.Variable = ztf.Variable(1.0, dtype=ztf.float32)
        self.conv: ztf.keras.layers.Conv2D = ztf.keras.layers.Conv2D(
            2,
            kernel_size=2,
            use_bias=False,
            name="conv",
        )
        self.bn: ztf.keras.layers.BatchNormalization = ztf.keras.layers.BatchNormalization(
            name="bn"
        )
        self.flat: ztf.keras.layers.Flatten = ztf.keras.layers.Flatten(name="flat")
        self.dense: ztf.keras.layers.Dense = ztf.keras.layers.Dense(2, name="dense")
        seq_fc = ztf.keras.layers.Dense(2, use_bias=False, name="seq_fc")
        self.seq: ztf.keras.Sequential = ztf.keras.Sequential([seq_fc], name="seq")
        self.seq_alias: ztf.keras.Sequential = self.seq
        self.kv_layer: _KerasVariableCarrierLayer = _KerasVariableCarrierLayer()
        self.shift_buf: ztf.Tensor = ztf.constant([0.0, 0.0], dtype=ztf.float32)
        self.sub_holder: _ChildBufferModule = _ChildBufferModule(self.shift_buf)
        self.buf_dict: dict[str, ztf.Tensor] = {"aux": ztf.constant([0.0, 0.0], dtype=ztf.float32)}
        self.self_ref: _HydratableCompositeModule = self

        # Build all hybrid Keras layers with a single representative NHWC input `(1, 3, 3, 1)`.
        sample_img: ztf.Tensor = ztf.ones((1, 3, 3, 1), dtype=ztf.float32)
        _ = self(sample_img)

    def __call__(self, *inputs: ztf.Tensor) -> ztf.Tensor:
        """Execute `Conv2D -> BatchNormalization -> Flatten -> Dense -> Sequential -> kv_layer`.

        Args:
            *inputs: NHWC image tensor `inputs[0]` of shape `(B, 3, 3, 1)`.

        Returns:
            ztf.Tensor: Output logits of shape `(B, 2)`.
        """
        h: ztf.Tensor = self.conv(inputs[0])
        h = self.bn(h, training=False)
        h = self.flat(h)
        h = self.dense(h)
        h_seq = _wrap_keras_tensor_output(self.seq(_to_tensor(h)))
        h_kv = _wrap_keras_tensor_output(self.kv_layer(_to_tensor(h_seq)))
        return h_kv * self.scalar_gain + self.shift_buf


class _Wave4CDecoderBlockModule(ztf.Module):
    """Modern LLM decoder `ztf.Module` built entirely from `ztf.keras.layers` + a `ztf.Tensor` buffer."""

    def __init__(self) -> None:
        """Initialize `Embedding`, `RMSNormalization`, `RotaryEmbedding`, `GroupedQueryAttention`, `Dense`, `GELU`."""
        super().__init__(name="wave4c_decoder_block")
        self.embed: ztf.keras.layers.Embedding = ztf.keras.layers.Embedding(
            input_dim=8,
            output_dim=4,
            name="tok_embed",
        )
        self.attn_norm: ztf.keras.layers.RMSNormalization = ztf.keras.layers.RMSNormalization(
            epsilon=1e-5,
            zero_centered=True,
            name="attn_rmsnorm",
        )
        self.in_rope: ztf.keras.layers.RotaryEmbedding = ztf.keras.layers.RotaryEmbedding(
            max_wavelength=10000.0,
            max_seq_len=8,
            name="in_rope",
        )
        self.gqa: ztf.keras.layers.GroupedQueryAttention = ztf.keras.layers.GroupedQueryAttention(
            head_dim=2,
            num_query_heads=2,
            num_key_value_heads=1,
            use_bias=False,
            use_qk_norm=True,
            qk_zero_centered_rmsnorm=True,
            rope_theta=10000.0,
            max_seq_len=8,
            use_causal_mask=True,
            name="gqa",
        )
        self.ffn_norm: ztf.keras.layers.RMSNormalization = ztf.keras.layers.RMSNormalization(
            epsilon=1e-5,
            name="ffn_rmsnorm",
        )
        self.ffn_up: ztf.keras.layers.Dense = ztf.keras.layers.Dense(6, name="ffn_up")
        self.gelu: ztf.keras.layers.GELU = ztf.keras.layers.GELU(approximate=True, name="gelu")
        self.ffn_down: ztf.keras.layers.Dense = ztf.keras.layers.Dense(4, name="ffn_down")
        self.logit_scale_buf: ztf.Tensor = ztf.constant([1.0, 0.75, 1.25, 0.5], dtype=ztf.float32)

        sample_ids: ztf.Tensor = ztf.constant([[1, 2, 3]], dtype=ztf.int32)
        _ = self(sample_ids)

    def __call__(self, *inputs: ztf.Tensor) -> ztf.Tensor:
        """Run pre-norm GQA + SwiGLU/GELU FFN forward pass with strict `ztf.Tensor` typing.

        Args:
            *inputs: Token ID tensor `inputs[0]` of shape `(B, T)` and dtype `int32`.

        Returns:
            ztf.Tensor: Contextual representation tensor of shape `(B, T, 4)`.
        """
        x: ztf.Tensor = self.embed(inputs[0])
        normed_x: ztf.Tensor = self.attn_norm(x)
        rot_x: ztf.Tensor = self.in_rope(normed_x)
        attn_out: ztf.Tensor = self.gqa(rot_x)
        h: ztf.Tensor = x + attn_out
        ffn_in: ztf.Tensor = self.ffn_norm(h)
        ffn_h: ztf.Tensor = self.gelu(self.ffn_up(ffn_in))
        out: ztf.Tensor = h + self.ffn_down(ffn_h)
        return out * self.logit_scale_buf


class _Wave4CVisionBlockModule(ztf.Module):
    """Vision CNN `ztf.Module` built entirely from `ztf.keras.layers.{Conv2D, BatchNormalization, ReLU, Flatten, LayerNormalization, Activation, Dense}`."""

    def __init__(self) -> None:
        """Initialize vision block layers and build on a `(1, 4, 4, 2)` NHWC sample."""
        super().__init__(name="wave4c_vision_block")
        self.conv: ztf.keras.layers.Conv2D = ztf.keras.layers.Convolution2D(
            3,
            kernel_size=2,
            padding="valid",
            name="conv2d",
        )
        self.bn: ztf.keras.layers.BatchNormalization = ztf.keras.layers.BatchNormalization(
            name="bn"
        )
        self.relu: ztf.keras.layers.ReLU = ztf.keras.layers.ReLU(name="relu")
        self.flat: ztf.keras.layers.Flatten = ztf.keras.layers.Flatten(name="flatten")
        self.ln: ztf.keras.layers.LayerNormalization = ztf.keras.layers.LayerNormalization(
            name="ln"
        )
        self.proj: ztf.keras.layers.Dense = ztf.keras.layers.Dense(4, name="proj")
        self.act: ztf.keras.layers.Activation = ztf.keras.layers.Activation("tanh", name="tanh_act")
        self.bias_buf: ztf.Tensor = ztf.constant([0.1, -0.1, 0.2, -0.2], dtype=ztf.float32)

        sample_x: ztf.Tensor = ztf.ones((1, 4, 4, 2), dtype=ztf.float32)
        _ = self(sample_x)

    def __call__(self, *inputs: ztf.Tensor) -> ztf.Tensor:
        """Run `Conv2D -> BatchNormalization -> ReLU -> Flatten -> LayerNormalization -> Dense -> Activation`.

        Args:
            *inputs: NHWC float32 image tensor `inputs[0]` of shape `(B, 4, 4, 2)`.

        Returns:
            ztf.Tensor: Feature vector tensor of shape `(B, 4)`.
        """
        h: ztf.Tensor = self.conv(inputs[0])
        h = self.bn(h, training=False)
        h = self.relu(h)
        h = self.flat(h)
        h = self.ln(h)
        h = self.act(self.proj(h))
        return h + self.bias_buf


class _UnifiedAll6KerasLayersModule(ztf.Module):
    """Single `ztf.Module` composed of `{Embedding, RMSNormalization, GroupedQueryAttention, Dense, BatchNormalization, Conv2D}` + buffer."""

    def __init__(self) -> None:
        """Initialize all 6 core Wave 4C `ztf.keras.layers` inside a single `ztf.Module`."""
        super().__init__(name="wave4c_unified_all6")
        self.embed: ztf.keras.layers.Embedding = ztf.keras.layers.Embedding(8, 4, name="u_emb")
        self.rms: ztf.keras.layers.RMSNormalization = ztf.keras.layers.RMSNormalization(
            zero_centered=True,
            name="u_rms",
        )
        self.gqa: ztf.keras.layers.GroupedQueryAttention = ztf.keras.layers.GroupedQueryAttention(
            head_dim=2,
            num_query_heads=2,
            num_key_value_heads=1,
            use_qk_norm=True,
            rope_theta=10000.0,
            max_seq_len=8,
            use_causal_mask=True,
            name="u_gqa",
        )
        self.conv: ztf.keras.layers.Conv2D = ztf.keras.layers.Conv2D(
            4,
            kernel_size=(1, 2),
            padding="valid",
            name="u_conv",
        )
        self.bn: ztf.keras.layers.BatchNormalization = ztf.keras.layers.BatchNormalization(
            name="u_bn"
        )
        self.head: ztf.keras.layers.Dense = ztf.keras.layers.Dense(3, name="u_head")
        self.scale_buf: ztf.Tensor = ztf.constant([1.0, 0.5, 1.5], dtype=ztf.float32)

        _ = self(ztf.constant([[1, 2, 3, 4]], dtype=ztf.int32))

    def __call__(self, *inputs: ztf.Tensor) -> ztf.Tensor:
        """Run `Embedding -> RMSNorm -> GQA -> reshape NHWC -> Conv2D -> BatchNorm -> Dense`.

        Args:
            *inputs: Token ID tensor `inputs[0]` of shape `(B, 4)` and dtype `int32`.

        Returns:
            ztf.Tensor: Projected spatial-sequence logits of shape `(B, 1, 3, 3)`.
        """
        tok_h: ztf.Tensor = self.embed(inputs[0])
        seq_h: ztf.Tensor = self.gqa(self.rms(tok_h))
        nhwc_h: ztf.Tensor = ztf.expand_dims(seq_h, axis=1)
        conv_h: ztf.Tensor = self.bn(self.conv(nhwc_h), training=False)
        return self.head(conv_h) * self.scale_buf


def _clean_broken_optional_spec_entries() -> None:
    """Remove half-initialized placeholder entries from `sys.modules` before probing 23 backends."""
    for opt_pkg in (
        "torch",
        "tensorflow",
        "mlx",
        "dask",
        "numba",
        "cupy",
        "sparse",
        "dpnp",
        "awkward",
        "pyarrow",
    ):
        try:
            _ = importlib.util.find_spec(opt_pkg)
        except ValueError:
            sys.modules.pop(opt_pkg, None)


def test_all_14_wrapped_keras_layers_return_tf_tensor_and_sync_weights() -> None:
    """Verify all 14 `ztf.keras.layers` wrappers return `ztf.Tensor` and sync weights bidirectionally."""
    tok_ids: ztf.Tensor = ztf.constant([[0, 1, 2], [2, 1, 0]], dtype=ztf.int32)
    emb_layer = ztf.keras.layers.Embedding(4, 4)
    emb_out: ztf.Tensor = emb_layer(tok_ids)
    assert type(emb_out) is ztf.Tensor and emb_out.shape == (2, 3, 4)

    rms_out: ztf.Tensor = ztf.keras.layers.RMSNormalization(zero_centered=True)(emb_out)
    assert type(rms_out) is ztf.Tensor and rms_out.shape == (2, 3, 4)

    ln_out: ztf.Tensor = ztf.keras.layers.LayerNormalization()(rms_out)
    assert type(ln_out) is ztf.Tensor and ln_out.shape == (2, 3, 4)

    rope_out: ztf.Tensor = ztf.keras.layers.RotaryEmbedding(max_seq_len=8)(ln_out, start_index=0)
    assert type(rope_out) is ztf.Tensor and rope_out.shape == (2, 3, 4)

    mha = ztf.keras.layers.MultiHeadAttention(num_heads=2, key_dim=2)
    mha_out: ztf.Tensor = mha(rope_out, rope_out, use_causal_mask=True)
    assert type(mha_out) is ztf.Tensor and mha_out.shape == (2, 3, 4)
    mha_pair: tuple[ztf.Tensor, ztf.Tensor] = mha(
        rope_out,
        rope_out,
        return_attention_scores=True,
    )
    assert type(mha_pair[0]) is ztf.Tensor and type(mha_pair[1]) is ztf.Tensor
    assert mha_pair[1].shape == (2, 2, 3, 3)

    # Exercise general positional/keyword overload on GroupQueryAttention & GroupedQueryAttention
    gqa = ztf.keras.layers.GroupQueryAttention(
        head_dim=2,
        num_query_heads=2,
        num_key_value_heads=1,
        use_qk_norm=True,
        rope_theta=10000.0,
        use_causal_mask=True,
    )
    assert ztf.keras.layers.GroupedQueryAttention is ztf.keras.layers.GroupQueryAttention
    gqa_out: ztf.Tensor = gqa(rope_out)
    assert type(gqa_out) is ztf.Tensor and gqa_out.shape == (2, 3, 4)
    dyn_flag: bool = False
    gqa_dyn = gqa(rope_out, rope_out, return_attention_scores=dyn_flag)
    assert isinstance(gqa_dyn, ztf.Tensor)

    dense_out: ztf.Tensor = ztf.keras.layers.Dense(4)(gqa_out)
    assert type(dense_out) is ztf.Tensor and dense_out.shape == (2, 3, 4)

    gelu_exact = ztf.keras.layers.GELU(approximate=False, name="gelu_exact")
    gelu_out: ztf.Tensor = gelu_exact(dense_out)
    assert type(gelu_out) is ztf.Tensor and gelu_out.shape == (2, 3, 4)
    gelu_cfg = gelu_exact.get_config()
    assert gelu_cfg["approximate"] is False
    gelu_restored = ztf.keras.layers.deserialize({"class_name": "GELU", "config": gelu_cfg})
    assert isinstance(gelu_restored, ztf.keras.layers.GELU)

    relu_out: ztf.Tensor = ztf.keras.layers.ReLU()(gelu_out)
    act_out: ztf.Tensor = ztf.keras.layers.Activation("sigmoid")(relu_out)
    assert type(relu_out) is ztf.Tensor and type(act_out) is ztf.Tensor

    img: ztf.Tensor = ztf.ones((2, 4, 4, 2), dtype=ztf.float32)
    conv_out: ztf.Tensor = ztf.keras.layers.Conv2D(3, kernel_size=2)(img)
    bn_out: ztf.Tensor = ztf.keras.layers.BatchNormalization()(conv_out, training=True)
    flat_out: ztf.Tensor = ztf.keras.layers.Flatten()(bn_out)
    assert type(conv_out) is ztf.Tensor and conv_out.shape == (2, 3, 3, 3)
    assert type(bn_out) is ztf.Tensor and type(flat_out) is ztf.Tensor
    assert flat_out.shape == (2, 27)

    # Cover all helper unwrapping/wrapping branches in `_keras_layers.py`
    ct_raw = as_eager_tensor([1.0, 2.0], dtype="float32")
    kt_raw = KerasTensor(shape=(2,), dtype="float32", data=ct_raw)
    custom_op: TensorOperand = _CustomNumpyOperand()
    assert _unwrap_pos_for_keras(ct_raw) is ct_raw
    assert isinstance(_unwrap_pos_for_keras([ztf.constant(1.0), 2.0]), list)
    assert _unwrap_pos_for_keras(None) == 0.0
    assert _unwrap_pos_for_keras("ignored") == 0.0
    pos_unwrapped = _unwrap_pos_for_keras(custom_op)
    assert isinstance(pos_unwrapped, CompilerTensor) and pos_unwrapped.shape == (2,)
    assert _unwrap_nested_for_keras(None) is None
    assert isinstance(_unwrap_nested_for_keras({"a": ztf.constant([1.0])}), dict)
    assert isinstance(_unwrap_nested_for_keras((ztf.constant([1.0]),)), tuple)
    assert isinstance(_unwrap_nested_for_keras([ztf.constant([1.0])]), list)
    assert isinstance(_unwrap_kw_for_keras(ztf.constant([1.0])), CompilerTensor)
    assert _unwrap_kw_for_keras({"k": 1}) == {"k": 1}
    assert isinstance(_unwrap_kw_for_keras([ztf.constant(1.0)]), list)
    assert isinstance(_unwrap_kw_for_keras(custom_op), CompilerTensor)
    assert type(_wrap_keras_tensor_output(kt_raw)) is ztf.Tensor

    # Bidirectional weight sync: eager GradientTape + assign_sub/assign/assign_add/scatter AND direct layer.kernel = ztf.constant(...)
    class _HybridTrainMod(ztf.Module):
        """Hybrid `ztf.Module` containing `ztf.keras.layers.Dense` and `_KerasVariableCarrierLayer`."""

        def __init__(self) -> None:
            """Initialize and build hybrid layers."""
            super().__init__(name="hybrid_train")
            self.fc: ztf.keras.layers.Dense = ztf.keras.layers.Dense(2, use_bias=True)
            self.kvl: _KerasVariableCarrierLayer = _KerasVariableCarrierLayer()
            _ = self(ztf.constant([[1.0, 2.0]], dtype=ztf.float32))

        def __call__(self, *inputs: ztf.Tensor) -> ztf.Tensor:
            """Run `fc` followed by `kvl`.

            Args:
                *inputs: Input tensor `(B, 2)`.

            Returns:
                ztf.Tensor: Output tensor `(B, 2)`.
            """
            h: ztf.Tensor = self.fc(inputs[0])
            return _wrap_keras_tensor_output(self.kvl(_to_tensor(h)))

    hmod = _HybridTrainMod()
    x_tr: ztf.Tensor = ztf.constant([[1.0, -1.0], [0.5, 2.0]], dtype=ztf.float32)
    y_tr: ztf.Tensor = ztf.constant([[2.0, -1.0], [1.0, 3.0]], dtype=ztf.float32)
    with ztf.GradientTape() as tape:
        pred0 = hmod(x_tr)
        loss0 = ztf.reduce_mean(ztf.math.square(pred0 - y_tr))
    grads = tape.gradient(loss0, list(hmod.trainable_variables))
    assert isinstance(grads, list) and len(grads) == len(hmod.trainable_variables) == 3
    for tv, g in zip(hmod.trainable_variables, grads, strict=True):
        assert isinstance(g, ztf.Tensor)
        tv.assign_sub(g * 0.1)
    loss1 = ztf.reduce_mean(ztf.math.square(hmod(x_tr) - y_tr))
    assert _scalar_float(loss1) < _scalar_float(loss0)

    # Also test assign_add, scatter_nd_update, non-trainable KerasTensor buffer assign, and direct layer.kernel assignment
    hmod.non_trainable_variables[0].assign(ztf.constant([0.5, -0.5], dtype=ztf.float32))
    bias_var = hmod.trainable_variables[1]
    bias_var.assign_add(ztf.constant([0.01, -0.01], dtype=ztf.float32))
    bias_var.scatter_nd_update([[0]], [0.25])
    new_k = ztf.constant([[2.0, 0.0], [0.0, 3.0]], dtype=ztf.float32)
    hmod.fc.kernel = new_k
    kernel_vars = [v for v in hmod.trainable_variables if v.shape == (2, 2)]
    assert len(kernel_vars) == 1
    ztf.debugging.assert_near(kernel_vars[0], new_k)


def test_constant_non_optional_and_nd_batched_matmul_eager_and_aot() -> None:
    """Verify `ztf.constant(...) -> ztf.Tensor` and 3-D x 2-D / 4-D batched `matmul` in Eager & AoT."""
    # Direct non-optional `ztf.Tensor` typing (no `Optional` unwrap needed)
    a_3d: ztf.Tensor = ztf.constant(
        [[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], [[-1.0, 0.0, 1.0], [2.0, -2.0, 0.5]]],
        dtype=ztf.float32,
    )
    w_2d: ztf.Tensor = ztf.constant(
        [[1.0, -1.0], [0.5, 2.0], [-0.5, 1.0]],
        dtype=ztf.float32,
    )
    assert ztf.make_tensor_proto(None) is None

    # 3-D x 2-D: (2, 2, 3) @ (3, 2) -> (2, 2, 2)
    eager_3x2: ztf.Tensor = ztf.matmul(a_3d, w_2d)
    linalg_3x2: ztf.Tensor = ztf.linalg.matmul(a_3d, w_2d)
    assert eager_3x2.shape == (2, 2, 2)
    ztf.debugging.assert_near(eager_3x2, linalg_3x2)
    # Row [1, 2, 3] @ [[1, -1], [0.5, 2], [-0.5, 1]] = [1 + 1 - 1.5, -1 + 4 + 3] = [0.5, 6.0]
    ztf.debugging.assert_near(eager_3x2[0, 0], ztf.constant([0.5, 6.0], dtype=ztf.float32))

    # 3-D x 2-D with transpose_b=True and output_type
    w_2d_t: ztf.Tensor = ztf.transpose(w_2d, (1, 0))
    tb_out: ztf.Tensor = ztf.matmul(a_3d, w_2d_t, transpose_b=True, output_type=ztf.float64)
    ltb_out: ztf.Tensor = ztf.linalg.matmul(
        a_3d,
        w_2d_t,
        transpose_b=True,
        output_type=ztf.float64,
    )
    assert tb_out.dtype == ztf.float64 and ltb_out.dtype == ztf.float64
    ztf.debugging.assert_near(ztf.cast(tb_out, ztf.float32), eager_3x2)
    ztf.debugging.assert_near(ztf.cast(ltb_out, ztf.float32), eager_3x2)

    # 4-D batched: (B=2, H=2, T=3, D=2) @ (B=2, H=2, D=2, S=4) -> (2, 2, 3, 4)
    q_4d: ztf.Tensor = ztf.reshape(ztf.range(24, dtype=ztf.float32) * 0.1, (2, 2, 3, 2))
    k_4d: ztf.Tensor = ztf.reshape(ztf.range(32, dtype=ztf.float32) * 0.05, (2, 2, 4, 2))
    att_eager: ztf.Tensor = ztf.matmul(q_4d, k_4d, transpose_b=True)
    att_linalg: ztf.Tensor = ztf.linalg.matmul(q_4d, k_4d, adjoint_b=True)
    assert att_eager.shape == (2, 2, 3, 4)
    ztf.debugging.assert_near(att_eager, att_linalg)

    # Also test transpose_a / adjoint_a on 4-D batched
    q_4d_t: ztf.Tensor = ztf.transpose(q_4d, (0, 1, 3, 2))
    att_ta: ztf.Tensor = ztf.matmul(q_4d_t, k_4d, adjoint_a=True, transpose_b=True)
    att_lta: ztf.Tensor = ztf.linalg.matmul(q_4d_t, k_4d, adjoint_a=True, transpose_b=True)
    ztf.debugging.assert_near(att_ta, att_eager)
    ztf.debugging.assert_near(att_lta, att_eager)

    # Verify AoT `@ztf.function` compilation for both 3-D x 2-D and 4-D batched matmul
    @ztf.function
    def _compiled_batched_matmul(
        act_3d: ztf.Tensor,
        proj_2d: ztf.Tensor,
        q_bhtd: ztf.Tensor,
        k_bhsd: ztf.Tensor,
    ) -> tuple[ztf.Tensor, ztf.Tensor]:
        """Compile 3-D x 2-D and 4-D batched `matmul` into a single `ProvenGraph`.

        Args:
            act_3d: `(2, 2, 3)` activation tensor.
            proj_2d: `(3, 2)` projection matrix.
            q_bhtd: `(2, 2, 3, 2)` query tensor.
            k_bhsd: `(2, 2, 4, 2)` key tensor.

        Returns:
            tuple[ztf.Tensor, ztf.Tensor]: Projected `(2, 2, 2)` and attention `(2, 2, 3, 4)` tensors.
        """
        p = ztf.matmul(act_3d, proj_2d)
        scores = ztf.linalg.matmul(q_bhtd, k_bhsd, transpose_b=True)
        return (p, scores)

    aot_3x2, aot_4d = _compiled_batched_matmul(a_3d, w_2d, q_4d, k_4d)
    ztf.debugging.assert_near(aot_3x2, eager_3x2)
    ztf.debugging.assert_near(aot_4d, att_eager)

    # Also verify non-last-axis stepped Slice VJP (`v[:, ::2, :]`) under `GradientTape`
    v_mid_step: ztf.Variable = ztf.Variable(ztf.ones((2, 4, 2), dtype=ztf.float32))
    with ztf.GradientTape() as step_tape:
        sliced_mid = v_mid_step[:, ::2, :] * 3.0
        step_loss = ztf.reduce_sum(sliced_mid)
    g_mid = step_tape.gradient(step_loss, v_mid_step)
    assert isinstance(g_mid, ztf.Tensor) and g_mid.shape == (2, 4, 2)
    ztf.debugging.assert_near(g_mid[0, :, 0], ztf.constant([3.0, 0.0, 3.0, 0.0], dtype=ztf.float32))


def test_module_non_variable_tensor_buffer_capture_and_bare_module() -> None:
    """Verify non-`Variable` `ztf.Tensor` buffer lifting (zero list `Constant`s) and bare `ztf.Module()`."""
    # 1. Bare `ztf.Module()` functionalizes cleanly while user subclass without `__call__` returns `Err`
    bare_mod = ztf.Module(name="bare_empty")
    bare_res = functionalize_tf_module(bare_mod)
    assert isinstance(bare_res, Ok)
    bare_fm = bare_res.value
    assert bare_fm.trainable_params == {}
    assert bare_fm.non_trainable_buffers == {}

    x1 = as_eager_tensor([[1.0, 2.0]], dtype="float32")
    x2 = as_eager_tensor([[3.0, 4.0]], dtype="float32")
    fwd_0 = bare_fm.pure_forward({}, {}, ())
    fwd_1 = bare_fm.pure_forward({}, {}, (x1,))
    fwd_2 = bare_fm.pure_forward({}, {}, (x1, x2))
    assert isinstance(fwd_0, Ok) and isinstance(fwd_0.value[0], CompilerTensor)
    assert isinstance(fwd_1, Ok) and fwd_1.value[0] is x1
    assert isinstance(fwd_2, Ok) and isinstance(fwd_2.value[0], tuple)
    assert isinstance(bare_fm.reconstruct({"bad": x1}, {}), Err)
    assert isinstance(functionalize_tf_module(_UncallableWave4CSubModule()), Err)

    # 2-level diamond `_tensor_buffers` deduplication (covers `mid in visited_mods` guard)
    class _BufDiamondBranch(ztf.Module):
        """Intermediate branch holding a shared `_ChildBufferModule` leaf."""

        def __init__(self, leaf: _ChildBufferModule, side: str) -> None:
            """Initialize `_BufDiamondBranch` referencing `leaf`.

            Args:
                leaf: Shared `_ChildBufferModule`.
                side: Branch label.
            """
            super().__init__(name=f"buf_branch_{side}")
            self.leaf = leaf

    class _BufDiamondRoot(ztf.Module):
        """Root module forming a 2-level diamond over `_ChildBufferModule`."""

        def __init__(self, left: _BufDiamondBranch, right: _BufDiamondBranch) -> None:
            """Initialize `_BufDiamondRoot` with two branches sharing one leaf.

            Args:
                left: Left `_BufDiamondBranch`.
                right: Right `_BufDiamondBranch`.
            """
            super().__init__(name="buf_diamond_root")
            self.left = left
            self.right = right

    shared_leaf = _ChildBufferModule(ztf.constant([1.0], dtype=ztf.float32))
    d_root = _BufDiamondRoot(
        _BufDiamondBranch(shared_leaf, "l"),
        _BufDiamondBranch(shared_leaf, "r"),
    )
    assert len(d_root._tensor_buffers) == 2

    # 2. Nested non-`Variable` `ztf.Tensor` buffer capture on `_NestedBuffersModule`
    buf_mod = _NestedBuffersModule()
    # `variables` remains strictly `tuple[Variable, ...]` (1 trainable Variable)
    assert len(buf_mod.variables) == 1
    assert len(buf_mod.trainable_variables) == 1
    assert len(buf_mod.non_trainable_variables) == 0
    # 6 unique non-Variable buffers: bn_mean, cos_buf, sin_buf, masks[0], cache['offset'], child.child_scale
    assert len(buf_mod._tensor_buffers) == 6

    fn_res = functionalize_tf_module(buf_mod)
    assert isinstance(fn_res, Ok)
    fm = fn_res.value
    assert isinstance(fm.trainable_params, Mapping) and len(fm.trainable_params) == 1
    assert isinstance(fm.non_trainable_buffers, Mapping) and len(fm.non_trainable_buffers) == 6

    sample_in = as_eager_tensor([[2.0, -1.0]], dtype="float32")
    verified_res = trace_and_verify_module(
        TENSORFLOW_FRONTEND_CONTRACT,
        buf_mod,
        [sample_in],
        workload_name="Wave4CNestedBuffers",
    )
    assert isinstance(verified_res, Ok), f"trace_and_verify_module failed: {verified_res}"
    v_bundle = verified_res.value
    assert v_bundle.parity_verdict.matched is True
    traced_g = v_bundle.proven_graph.thaw()
    assert audit_graph_grounding(traced_g).hallucination_score == 0.0
    list_constants = [
        n
        for n in traced_g.nodes.values()
        if n.op_type == "Constant" and isinstance(n.attributes.get("value"), (list, tuple))
    ]
    assert list_constants == []
    buffer_inputs = [inp for inp in traced_g.inputs if inp.startswith("buffer_")]
    assert len(buffer_inputs) == 6


def test_canonicalize_traced_graph_square_and_identity_cast_elision() -> None:
    """Verify `_canonicalize_traced_graph` rewrites `Square -> Mul` and elides interior/trailing identity `Cast`s."""
    for mode in ("single", "tuple", "dict", "passthrough"):
        mod = _TrailingCastAndSquareModule(mode=mode)
        pg_res = trace_functionalized_module_to_proven_graph(
            TENSORFLOW_FRONTEND_CONTRACT,
            mod,
            [IrTensorSpec(shape=(1, 2), dtype=IrDType("float32"))],
            name=f"Wave4CCanon_{mode}",
        )
        assert isinstance(pg_res, Ok), f"Failed for mode={mode}: {pg_res}"
        thawed = pg_res.value.thaw()
        op_types = [n.op_type for n in thawed.nodes.values()]
        assert "Square" not in op_types
        assert "Cast" not in op_types

    # Also test direct `_canonicalize_traced_graph` on a hand-crafted `Square` node + `_remap_traced_tree_proxies`
    manual_g = LogicalGraph(
        name="manual_sq",
        inputs=["x"],
        outputs=["sq_1"],
        input_specs={"x": IrTensorSpec(shape=(2,), dtype=IrDType("float32"))},
        nodes={
            "sq_1": LogicalNode(
                id="sq_1",
                op_type="Square",
                domain="ai.custom",
                inputs=["x"],
                outputs=["sq_1"],
                shape_metadata=(2,),
            )
        },
    )
    remap = _canonicalize_traced_graph(manual_g)
    assert remap == {}
    assert manual_g.nodes["sq_1"].op_type == "Mul"
    assert manual_g.nodes["sq_1"].domain == "ai.onnx"
    assert manual_g.nodes["sq_1"].inputs == ["x", "x"]

    # Exercise `_infer_tf_graph_elem_code` across Cast, Constant(float/int/bool/list), unknown input, and opaque op
    from zero_tensorflow.contracts import _infer_tf_graph_elem_code

    elem_g = LogicalGraph(
        name="elem_code_branches",
        inputs=["in_i32", "untyped_ext"],
        outputs=["cast_after_cast"],
        input_specs={"in_i32": IrTensorSpec(shape=(2,), dtype=IrDType("int32"))},
        nodes={
            "c_i2f": LogicalNode(
                id="c_i2f",
                op_type="Cast",
                domain="ai.onnx",
                inputs=["in_i32"],
                outputs=["c_i2f"],
                attributes={"to": 1},
            ),
            "cast_after_cast": LogicalNode(
                id="cast_after_cast",
                op_type="Cast",
                domain="ai.onnx",
                inputs=["c_i2f"],
                outputs=["cast_after_cast"],
                attributes={"to": 1},
            ),
            "kf": LogicalNode(
                id="kf",
                op_type="Constant",
                domain="ai.onnx",
                inputs=[],
                outputs=["kf"],
                attributes={"value": [1.5, 2.5]},
            ),
            "ki": LogicalNode(
                id="ki",
                op_type="Constant",
                domain="ai.onnx",
                inputs=[],
                outputs=["ki"],
                attributes={"value": 3},
            ),
            "kb": LogicalNode(
                id="kb",
                op_type="Constant",
                domain="ai.onnx",
                inputs=[],
                outputs=["kb"],
                attributes={"value": True},
            ),
            "ks": LogicalNode(
                id="ks",
                op_type="Constant",
                domain="ai.onnx",
                inputs=[],
                outputs=["ks"],
                attributes={"value": []},
            ),
            "opaque": LogicalNode(
                id="opaque",
                op_type="CustomOpaqueOp",
                domain="ai.custom",
                inputs=["in_i32"],
                outputs=["opaque"],
            ),
        },
    )
    memo_ec: dict[str, int | None] = {}
    assert _infer_tf_graph_elem_code("untyped_ext", elem_g, {}, memo_ec) is None
    assert _infer_tf_graph_elem_code("c_i2f", elem_g, {}, memo_ec) == 1
    assert _infer_tf_graph_elem_code("kf", elem_g, {}, memo_ec) == 1
    assert _infer_tf_graph_elem_code("ki", elem_g, {}, memo_ec) == 6
    assert _infer_tf_graph_elem_code("kb", elem_g, {}, memo_ec) == 9
    assert _infer_tf_graph_elem_code("ks", elem_g, {}, memo_ec) is None
    assert _infer_tf_graph_elem_code("opaque", elem_g, {}, memo_ec) is None
    remap_chain = _canonicalize_traced_graph(elem_g)
    assert remap_chain.get("cast_after_cast") == "c_i2f"

    with TracerSession():
        pt_old = CompilerTensor(
            data=ProxyTensor(id="cast_old", shape=(2,), dtype="float32"),
            config=TensorConfig(shape=(2,), dtype=CompilerDType.float32, device=None),
        )
        pt_keep = CompilerTensor(
            data=ProxyTensor(id="keep_id", shape=(2,), dtype="float32"),
            config=TensorConfig(shape=(2,), dtype=CompilerDType.float32, device=None),
        )
        nested_tree: TensorTree = {"a": (pt_old, pt_keep)}
        remapped = _remap_traced_tree_proxies(nested_tree, {"cast_old": "src_new"})
        assert isinstance(remapped, Mapping)
        pair = remapped["a"]
        assert isinstance(pair, tuple)
        first_leaf = pair[0]
        assert isinstance(first_leaf, CompilerTensor)
        assert isinstance(first_leaf.data, ProxyTensor) and first_leaf.data.id == "src_new"


def test_hydrate_tf_module_from_archive_and_error_branches() -> None:
    """Verify `hydrate_tf_module_from_archive` across flat, dotted, transposed, OIHW->HWIO, scalar, and `Err` cases."""
    template = _HydratableCompositeModule()
    # Conv2D kernel slot has HWIO shape (2, 2, 1, 2) -> 8 floats; archive stores OIHW (2, 1, 2, 2):
    # filter 0 = [[1, 2], [3, 4]], filter 1 = [[10, 20], [30, 40]]
    conv_oihw = (1.0, 2.0, 3.0, 4.0, 10.0, 20.0, 30.0, 40.0)
    # Dense kernel slot has shape (8, 2) -> 16 floats; archive stores (2, 8) PyTorch out_features x in_features:
    dense_pt = tuple(float(i + 1) for i in range(16))
    archive = FrozenTensorArchive.from_dict(
        {
            "gain_w": (2.5,),
            "conv_w_oihw": conv_oihw,
            "bn_mean": (0.5, -0.5),
            "dense_w_pt": dense_pt,
            "dense_b": (0.25, -0.25),
            "seq_w": (1.0, 0.0, 0.0, 1.0),
            "kv_scale_w": (2.0, 3.0),
            "kv_shift_b": (0.1, -0.1),
            "shift_buf_b": (1.5, -1.5),
            "bad_numel": (1.0, 2.0, 3.0),
        }
    )

    hydrated_res = hydrate_tf_module_from_archive(
        template,
        archive,
        {
            "scalar_gain": "gain_w",
            "conv.kernel": "conv_w_oihw",
            "bn.moving_mean": "bn_mean",
            "dense.kernel": "dense_w_pt",
            "dense.bias": "dense_b",
            "seq.0.kernel": "seq_w",
            "kv_layer.kv_scale": "kv_scale_w",
            "kv_layer.kt_shift": "kv_shift_b",
            "shift_buf": "shift_buf_b",
        },
        transpose_linear=("dense.kernel",),
        permute_conv_oihw_to_hwio=("conv.kernel",),
    )
    assert isinstance(hydrated_res, Ok), f"Hydration failed: {hydrated_res}"
    hydrated: _HydratableCompositeModule = hydrated_res.value

    # Original template remains unmutated
    assert _scalar_float(template.scalar_gain) == pytest.approx(1.0)
    assert _scalar_float(hydrated.scalar_gain) == pytest.approx(2.5)
    ztf.debugging.assert_near(hydrated.shift_buf, ztf.constant([1.5, -1.5], dtype=ztf.float32))

    # Verify OIHW -> HWIO permutation: filter 0 at [:, :, 0, 0] == [[1, 2], [3, 4]]
    conv_hwio = ztf.convert_to_tensor(as_eager_tensor(hydrated.conv.kernel))
    assert conv_hwio.shape == (2, 2, 1, 2)
    ztf.debugging.assert_near(
        conv_hwio[:, :, 0, 0],
        ztf.constant([[1.0, 2.0], [3.0, 4.0]], dtype=ztf.float32),
    )
    ztf.debugging.assert_near(
        conv_hwio[:, :, 0, 1],
        ztf.constant([[10.0, 20.0], [30.0, 40.0]], dtype=ztf.float32),
    )

    # Verify 2-D linear transpose: row 0 of (8, 2) equals [dense_pt[0], dense_pt[8]] == [1.0, 9.0]
    dense_k = ztf.convert_to_tensor(as_eager_tensor(hydrated.dense.kernel))
    assert dense_k.shape == (8, 2)
    ztf.debugging.assert_near(dense_k[0], ztf.constant([1.0, 9.0], dtype=ztf.float32))

    # Error branches: uncallable subclass, unknown slot, missing archive key, element count mismatch
    assert isinstance(
        hydrate_tf_module_from_archive(_UncallableWave4CSubModule(), archive, {}),
        Err,
    )
    assert isinstance(
        hydrate_tf_module_from_archive(template, archive, {"nonexistent.slot": "gain_w"}),
        Err,
    )
    assert isinstance(
        hydrate_tf_module_from_archive(template, archive, {"scalar_gain": "missing_archive_key"}),
        Err,
    )
    assert isinstance(
        hydrate_tf_module_from_archive(template, archive, {"scalar_gain": "bad_numel"}),
        Err,
    )


def test_wave4c_composite_keras_modules_lower_to_all_23_backends() -> None:
    """Verify `ztf.Module`s composed of `ztf.keras.layers` + `ztf.Tensor` buffers lower cleanly to all 23 backends."""
    _clean_broken_optional_spec_entries()
    assert len(ALL_23_COMPILER_BACKENDS) == 23

    decoder_mod = _Wave4CDecoderBlockModule()
    tok_sample = as_eager_tensor([[1, 2, 3]], dtype="int32")

    vision_mod = _Wave4CVisionBlockModule()
    img_sample = as_eager_tensor(
        [
            [
                [[0.5, -0.5], [1.0, 0.25], [-0.25, 0.75], [0.1, 0.2]],
                [[0.3, -0.1], [0.4, 0.6], [-0.5, 0.2], [0.8, -0.4]],
                [[-0.2, 0.9], [0.7, -0.3], [0.2, 0.5], [-0.6, 0.1]],
                [[0.4, 0.4], [-0.1, 0.3], [0.9, -0.7], [0.0, 0.5]],
            ]
        ],
        dtype="float32",
    )

    unified_mod = _UnifiedAll6KerasLayersModule()
    unified_sample = as_eager_tensor([[1, 2, 3, 4]], dtype="int32")

    workloads: tuple[tuple[str, ztf.Module, CompilerTensor, frozenset[str]], ...] = (
        ("Wave4CDecoderBlock", decoder_mod, tok_sample, EDGE_VALIDATED_BACKENDS),
        (
            "Wave4CVisionBlock",
            vision_mod,
            img_sample,
            EDGE_VALIDATED_BACKENDS - {"edge_wasm_simd"},
        ),
        (
            "Wave4CUnifiedAll6",
            unified_mod,
            unified_sample,
            EDGE_VALIDATED_BACKENDS - {"edge_wasm_simd"},
        ),
    )

    for graph_name, mod, sample_ct, edge_targets in workloads:
        verified = trace_and_verify_module(
            TENSORFLOW_FRONTEND_CONTRACT,
            mod,
            [sample_ct],
            rtol=1e-4,
            atol=1e-4,
            workload_name=graph_name,
        )
        assert isinstance(verified, Ok), f"{graph_name} trace_and_verify_module failed: {verified}"
        bundle = verified.value
        assert bundle.parity_verdict.matched is True

        traced_graph = bundle.proven_graph.thaw()
        assert audit_graph_grounding(traced_graph).hallucination_score == 0.0
        op_types = {n.op_type for n in traced_graph.nodes.values()}
        assert "Square" not in op_types

        list_constants = [
            n
            for n in traced_graph.nodes.values()
            if n.op_type == "Constant" and isinstance(n.attributes.get("value"), (list, tuple))
        ]
        assert list_constants == [], (
            f"{graph_name} emitted list Constants: {[n.id for n in list_constants]}"
        )

        buffer_inputs = [inp for inp in traced_graph.inputs if inp.startswith("buffer_")]
        assert len(buffer_inputs) >= 1

        for backend_name in ALL_23_COMPILER_BACKENDS:
            avail = BackendRegistry.detect_runtime_availability(backend_name)
            assert avail.registered is True, f"Backend {backend_name!r} not registered"
            assert avail.codegen_available is True, f"Backend {backend_name!r} codegen unavailable"

            sanitized = sanitize_graph_node_identifiers(bundle.proven_graph.thaw())
            lowered = normalize_graph_input_nodes(lower_graph_for_backend(sanitized, backend_name))
            gen_cls = BackendRegistry.get(backend_name)
            generator = gen_cls(lowered)
            payload: str | bytes = (
                generator.serialize_model_to_bytes()
                if isinstance(generator, ONNXCodeGenerator)
                else generator.generate()
            )
            assert len(payload) > 0, f"{graph_name} -> {backend_name!r} emitted empty payload"
            if backend_name in edge_targets:
                edge_res = validate_edge_artifact(backend_name, payload)
                assert isinstance(edge_res, Ok), (
                    f"Edge validation failed for {graph_name} -> {backend_name!r}: {edge_res}"
                )
                assert edge_res.value.signature_valid is True
    assert not math.isnan(_scalar_float(decoder_mod(ztf.constant([[1, 2, 3]], dtype=ztf.int32))))
    with pytest.raises(ZeroTensorFlowError):
        _ = ztf.constant(None)
