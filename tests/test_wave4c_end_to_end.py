"""Wave 4C end-to-end verification suite for `zero_tensorflow`.

Tests eager IR routing (`get_eager_ir_step_count() > 0`), `@ztf.function` compilation to
`ProvenGraph[FullyVerifiedPhase]` via `PassManager`, multi-output PyTree returns, outer AoT
`TracerSession` inlining, `ztf.cond` tuple `false_fn` preservation, `ztf.while_loop` ONNX `Loop`
subgraphs, symbolic `ztf.gradients`, `ztf.Module` hierarchy/container/hybrid-Keras/tied-weight
tracking, `TENSORFLOW_FRONTEND_CONTRACT` (`ztf.Module` and `ztf.keras.Model`), and
`ztf.GradientTape` vs `grad_proven` training parity across `MLP`, `CNN`, `NanoGPT`, `Gemma 4`,
`Qwen 3`, and synthetic MNIST digit classification.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import TypeAlias

import zero_tensorflow as ztf
from zero_tensorflow._typing import as_operand
from zero_tensorflow.autodiff import (
    _build_structured_outputs,
    _canonicalize_traced_tf_graph,
    _compile_traced_graph,
    _extract_seed_float_from_inputs,
    _to_pytree_value,
    prepare_tf_graph_for_autodiff,
)
from zero_tensorflow.contracts import (
    TENSORFLOW_FRONTEND_CONTRACT,
    TF_RNG_DISCIPLINE,
    _output_to_tensor_tree,
    functionalize_tf_module,
)
from zero_tensorflow.control_flow_ops import _select_cond_leaf, _to_bool
from zero_tensorflow.core_tensor import _TfGraphEvalBackend, _to_tensor, _wrap_tensor
from zero_tensorflow.errors_adt import ZeroTensorFlowError

import pytest
from ml_switcheroo_compiler.contracts import TensorTree, trace_functionalized_module_to_proven_graph
from ml_switcheroo_compiler.core.shape import OpValue
from ml_switcheroo_compiler.interpreter import get_eager_ir_step_count
from ml_switcheroo_compiler.interpreter.evaluator import evaluate_graph
from ml_switcheroo_compiler.ops.configs import ConvConfig
from ml_switcheroo_compiler.ops.linalg.conv import conv_general_dilated
from ml_switcheroo_compiler.tracing import TracerSession
from ml_switcheroo_compiler.transforms.autodiff import grad_proven
from ml_switcheroo_ir import DType as IrDType
from ml_switcheroo_ir import FullyVerifiedPhase, LogicalGraph, LogicalNode, ProvenGraph
from ml_switcheroo_ir import TensorSpec as IrTensorSpec
from ml_switcheroo_ir.typeclasses import Err, Ok
from zero_keras.tensors import KerasTensor

_CyclicMap: TypeAlias = "dict[str, _CyclicMap]"
_CyclicModList: TypeAlias = "list[_CyclicModList | ztf.Module]"


def _scalar_float(t: ztf.Tensor) -> float:
    """Extract a scalar Python `float` from a 0-D `ztf.Tensor`.

    Args:
        t: Scalar `ztf.Tensor`.

    Returns:
        float: Extracted scalar float value.
    """
    vals = ztf.debugging._flatten_floats(t)
    return float(vals[0]) if vals else 0.0


def _rms_norm(x: ztf.Tensor, scale: ztf.Variable, eps: float = 1e-5) -> ztf.Tensor:
    """Apply root-mean-square layer normalization (`x * rsqrt(mean(x^2) + eps) * scale`).

    Args:
        x: Input activation tensor of shape `(..., D)`.
        scale: Learned 1-D scale `Variable` of shape `(D,)`.
        eps: Numerical stability epsilon.

    Returns:
        ztf.Tensor: Normalized activation tensor of shape `(..., D)`.
    """
    ms = ztf.reduce_mean(x * x, axis=-1, keepdims=True)
    inv_rms = 1.0 / ztf.sqrt(ms + eps)
    return (x * inv_rms) * scale


def _apply_rope_even_odd(
    x: ztf.Tensor,
    cos_half: ztf.Tensor,
    sin_half: ztf.Tensor,
) -> ztf.Tensor:
    """Apply Rotary Position Embedding using step slices `x[..., ::2]` and `x[..., 1::2]`.

    Args:
        x: Query or key tensor of shape `(B, H, T, head_dim)` with even `head_dim`.
        cos_half: Cosine table slice of shape `(1, 1, T, head_dim // 2)`.
        sin_half: Sine table slice of shape `(1, 1, T, head_dim // 2)`.

    Returns:
        ztf.Tensor: Rotated tensor of shape `(B, H, T, head_dim)`.
    """
    x_even = x[..., ::2]
    x_odd = x[..., 1::2]
    rot_even = x_even * cos_half - x_odd * sin_half
    rot_odd = x_even * sin_half + x_odd * cos_half
    return ztf.concat([rot_even, rot_odd], axis=-1)


def _repeat_kv_heads(kv: ztf.Tensor, n_rep: int) -> ztf.Tensor:
    """Expand Grouped-Query Attention KV heads `(B, H_kv, T, D_h)` to `(B, H_q, T, D_h)`.

    Args:
        kv: Key or value tensor of shape `(B, H_kv, T, D_h)`.
        n_rep: Repetition factor `H_q // H_kv`.

    Returns:
        ztf.Tensor: Expanded KV tensor of shape `(B, H_kv * n_rep, T, D_h)`.
    """
    if n_rep == 1:
        return kv
    b_dim, h_kv, t_dim, d_head = kv.shape
    expanded = kv[:, :, None, :, :]
    tiled = ztf.concat([expanded for _ in range(n_rep)], axis=2)
    return ztf.reshape(tiled, (b_dim, h_kv * n_rep, t_dim, d_head))


def _causal_mask_matrix(max_seq: int) -> ztf.Tensor:
    """Construct an additive upper-triangular causal mask matrix `(max_seq, max_seq)`.

    Args:
        max_seq: Maximum supported sequence length.

    Returns:
        ztf.Tensor: Float32 mask with `0.0` on/below diagonal and `-1e4` above diagonal.
    """
    rows: list[list[float]] = [
        [0.0 if col <= row else -1e4 for col in range(max_seq)] for row in range(max_seq)
    ]
    return ztf.Tensor(rows, dtype=ztf.float32)


class _MLPModule(ztf.Module):
    """Two-layer `MLP` `ztf.Module` for AoT compilation and gradient parity tests."""

    def __init__(self, in_dim: int = 6, hidden_dim: int = 8, out_dim: int = 3) -> None:
        """Initialize `_MLPModule` weights and biases.

        Args:
            in_dim: Input feature dimension.
            hidden_dim: Hidden layer width.
            out_dim: Output logit dimension.
        """
        super().__init__(name="mlp_model")
        gen = ztf.random.Generator.from_seed(11)
        self.w1 = ztf.Variable(gen.normal((in_dim, hidden_dim), stddev=0.25))
        self.b1 = ztf.Variable(ztf.zeros((hidden_dim,)))
        self.w2 = ztf.Variable(gen.normal((hidden_dim, out_dim), stddev=0.25))
        self.b2 = ztf.Variable(ztf.zeros((out_dim,)))

    def __call__(self, *inputs: ztf.Tensor) -> ztf.Tensor:
        """Run forward pass `relu(x @ w1 + b1) @ w2 + b2`.

        Args:
            *inputs: Single input tensor `(B, in_dim)`.

        Returns:
            ztf.Tensor: Logit tensor `(B, out_dim)`.
        """
        x = inputs[0]
        h = ztf.nn.relu(ztf.matmul(x, self.w1) + self.b1)
        return ztf.matmul(h, self.w2) + self.b2


class _CNNModule(ztf.Module):
    """2-D `CNN` `ztf.Module` exercising `ztf.conv` with `strides`, `SAME` padding, and `groups`."""

    def __init__(self, num_classes: int = 4) -> None:
        """Initialize `_CNNModule` convolution kernels and linear classifier head.

        Args:
            num_classes: Number of output classes.
        """
        super().__init__(name="cnn_model")
        gen = ztf.random.Generator.from_seed(23)
        self.k1 = ztf.Variable(gen.normal((3, 3, 2, 4), stddev=0.2))
        self.b1 = ztf.Variable(ztf.zeros((4,)))
        self.k2_grouped = ztf.Variable(gen.normal((3, 3, 2, 4), stddev=0.2))
        self.b2 = ztf.Variable(ztf.zeros((4,)))
        self.head_w = ztf.Variable(gen.normal((4, num_classes), stddev=0.2))
        self.head_b = ztf.Variable(ztf.zeros((num_classes,)))

    def __call__(self, *inputs: ztf.Tensor) -> ztf.Tensor:
        """Run 2-stage strided + grouped convolution, global average pooling, and linear head.

        Args:
            *inputs: Input image batch `(B, H, W, 2)`.

        Returns:
            ztf.Tensor: Class logits `(B, num_classes)`.
        """
        x = inputs[0]
        h1 = ztf.nn.relu(
            ztf.conv(x, self.k1, strides=[1, 2, 2, 1], padding="SAME", data_format="NHWC") + self.b1
        )
        h2 = ztf.nn.relu(
            ztf.conv(
                h1,
                self.k2_grouped,
                strides=1,
                padding="SAME",
                data_format="NHWC",
                groups=2,
            )
            + self.b2
        )
        pooled = ztf.reduce_mean(h2, axis=[1, 2])
        return ztf.matmul(pooled, self.head_w) + self.head_b


class _NanoGPTBlock(ztf.Module):
    """Causal multi-head self-attention + GELU FFN block for `_NanoGPTModule`."""

    def __init__(self, d_model: int, n_heads: int, max_seq: int) -> None:
        """Initialize `_NanoGPTBlock` projections, layer-norm weights, and causal mask buffer.

        Args:
            d_model: Transformer hidden dimension.
            n_heads: Number of attention heads.
            max_seq: Maximum sequence length.
        """
        super().__init__(name="nanogpt_block")
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        gen = ztf.random.Generator.from_seed(37)
        self.ln1_g = ztf.Variable(ztf.ones((d_model,)))
        self.ln1_b = ztf.Variable(ztf.zeros((d_model,)))
        self.wq = ztf.Variable(gen.normal((d_model, d_model), stddev=0.15))
        self.wk = ztf.Variable(gen.normal((d_model, d_model), stddev=0.15))
        self.wv = ztf.Variable(gen.normal((d_model, d_model), stddev=0.15))
        self.wo = ztf.Variable(gen.normal((d_model, d_model), stddev=0.15))
        self.ln2_g = ztf.Variable(ztf.ones((d_model,)))
        self.ln2_b = ztf.Variable(ztf.zeros((d_model,)))
        self.fc1 = ztf.Variable(gen.normal((d_model, 2 * d_model), stddev=0.15))
        self.fc2 = ztf.Variable(gen.normal((2 * d_model, d_model), stddev=0.15))
        self.causal_mask = ztf.Variable(_causal_mask_matrix(max_seq), trainable=False)

    def _layer_norm(self, x: ztf.Tensor, gamma: ztf.Variable, beta: ztf.Variable) -> ztf.Tensor:
        """Compute standard LayerNorm over the last axis.

        Args:
            x: Input tensor `(B, T, D)`.
            gamma: Scale parameter `(D,)`.
            beta: Shift parameter `(D,)`.

        Returns:
            ztf.Tensor: Normalized tensor `(B, T, D)`.
        """
        mean = ztf.reduce_mean(x, axis=-1, keepdims=True)
        centered = x - mean
        var = ztf.reduce_mean(centered * centered, axis=-1, keepdims=True)
        return (centered / ztf.sqrt(var + 1e-5)) * gamma + beta

    def __call__(self, *inputs: ztf.Tensor) -> ztf.Tensor:
        """Apply pre-norm causal self-attention and pre-norm GELU FFN.

        Args:
            *inputs: Hidden state tensor `(B, T, D)`.

        Returns:
            ztf.Tensor: Updated hidden state tensor `(B, T, D)`.
        """
        x = inputs[0]
        b_sz, t_len, d_mod = x.shape
        normed = self._layer_norm(x, self.ln1_g, self.ln1_b)
        q = ztf.transpose(
            ztf.reshape(ztf.matmul(normed, self.wq), (b_sz, t_len, self.n_heads, self.head_dim)),
            (0, 2, 1, 3),
        )
        k = ztf.transpose(
            ztf.reshape(ztf.matmul(normed, self.wk), (b_sz, t_len, self.n_heads, self.head_dim)),
            (0, 2, 1, 3),
        )
        v = ztf.transpose(
            ztf.reshape(ztf.matmul(normed, self.wv), (b_sz, t_len, self.n_heads, self.head_dim)),
            (0, 2, 1, 3),
        )
        scores = ztf.matmul(q, ztf.transpose(k, (0, 1, 3, 2))) * (1.0 / math.sqrt(self.head_dim))
        mask_slice = self.causal_mask[:t_len, :t_len][None, None, :, :]
        probs = ztf.nn.softmax(scores + mask_slice, axis=-1)
        ctx = ztf.reshape(ztf.transpose(ztf.matmul(probs, v), (0, 2, 1, 3)), (b_sz, t_len, d_mod))
        x = x + ztf.matmul(ctx, self.wo)

        h2 = self._layer_norm(x, self.ln2_g, self.ln2_b)
        ffn = ztf.matmul(ztf.nn.gelu(ztf.matmul(h2, self.fc1)), self.fc2)
        return x + ffn


class _NanoGPTModule(ztf.Module):
    """Compact `NanoGPT` decoder model exercising `ztf.gather` `(B, T, D)` + `list` block container."""

    def __init__(
        self,
        vocab_size: int = 12,
        d_model: int = 8,
        n_heads: int = 2,
        max_seq: int = 6,
    ) -> None:
        """Initialize `_NanoGPTModule` token/position embeddings, block list, and LM head.

        Args:
            vocab_size: Token vocabulary size.
            d_model: Embedding dimension.
            n_heads: Number of attention heads.
            max_seq: Maximum sequence length.
        """
        super().__init__(name="nanogpt")
        gen = ztf.random.Generator.from_seed(41)
        self.wte = ztf.Variable(gen.normal((vocab_size, d_model), stddev=0.15))
        self.wpe = ztf.Variable(gen.normal((max_seq, d_model), stddev=0.15))
        block = _NanoGPTBlock(d_model=d_model, n_heads=n_heads, max_seq=max_seq)
        self.blocks = [block]
        self.ln_f_g = ztf.Variable(ztf.ones((d_model,)))
        self.lm_head = ztf.Variable(gen.normal((d_model, vocab_size), stddev=0.15))

    def __call__(self, *inputs: ztf.Tensor) -> ztf.Tensor:
        """Compute next-token logits `(B, T, vocab_size)` from integer token IDs `(B, T)`.

        Args:
            *inputs: Integer token ID tensor `(B, T)`.

        Returns:
            ztf.Tensor: Vocabulary logits `(B, T, vocab_size)`.
        """
        token_ids = inputs[0]
        _, t_len = token_ids.shape
        tok_emb = ztf.gather(self.wte, token_ids)
        pos_emb = self.wpe[:t_len, :][None, :, :]
        h = tok_emb + pos_emb
        for blk in self.blocks:
            h = blk(h)
        h = _rms_norm(h, self.ln_f_g)
        return ztf.matmul(h, self.lm_head)


class _Gemma4Module(ztf.Module):
    """Compact `Gemma 4` model exercising RMSNorm, RoPE `::2`/`1::2`, GQA, and GeGLU."""

    def __init__(
        self,
        vocab_size: int = 10,
        d_model: int = 8,
        n_q_heads: int = 2,
        n_kv_heads: int = 1,
        max_seq: int = 6,
    ) -> None:
        """Initialize `_Gemma4Module` parameters and RoPE / causal mask buffers.

        Args:
            vocab_size: Vocabulary size.
            d_model: Model hidden dimension.
            n_q_heads: Number of query heads.
            n_kv_heads: Number of KV heads (`n_q_heads // n_kv_heads` GQA ratio).
            max_seq: Maximum sequence length.
        """
        super().__init__(name="gemma4")
        self.d_model = d_model
        self.n_q_heads = n_q_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = d_model // n_q_heads
        gen = ztf.random.Generator.from_seed(53)
        self.embed = ztf.Variable(gen.normal((vocab_size, d_model), stddev=0.15))
        self.attn_norm = ztf.Variable(ztf.ones((d_model,)))
        self.wq = ztf.Variable(gen.normal((d_model, n_q_heads * self.head_dim), stddev=0.15))
        self.wk = ztf.Variable(gen.normal((d_model, n_kv_heads * self.head_dim), stddev=0.15))
        self.wv = ztf.Variable(gen.normal((d_model, n_kv_heads * self.head_dim), stddev=0.15))
        self.wo = ztf.Variable(gen.normal((d_model, d_model), stddev=0.15))
        self.ffn_norm = ztf.Variable(ztf.ones((d_model,)))
        self.gate_proj = ztf.Variable(gen.normal((d_model, 2 * d_model), stddev=0.15))
        self.up_proj = ztf.Variable(gen.normal((d_model, 2 * d_model), stddev=0.15))
        self.down_proj = ztf.Variable(gen.normal((2 * d_model, d_model), stddev=0.15))
        self.final_norm = ztf.Variable(ztf.ones((d_model,)))

        half = self.head_dim // 2
        cos_rows = [
            [math.cos(pos / (10.0 ** (2.0 * i / self.head_dim))) for i in range(half)]
            for pos in range(max_seq)
        ]
        sin_rows = [
            [math.sin(pos / (10.0 ** (2.0 * i / self.head_dim))) for i in range(half)]
            for pos in range(max_seq)
        ]
        self.rope_cos = ztf.Variable(ztf.Tensor(cos_rows, dtype=ztf.float32), trainable=False)
        self.rope_sin = ztf.Variable(ztf.Tensor(sin_rows, dtype=ztf.float32), trainable=False)
        self.causal_mask = ztf.Variable(_causal_mask_matrix(max_seq), trainable=False)

    def __call__(self, *inputs: ztf.Tensor) -> ztf.Tensor:
        """Run Gemma 4 forward pass with `sqrt(d_model)` embedding scale, RoPE, GQA, and GeGLU.

        Args:
            *inputs: Integer token IDs `(B, T)`.

        Returns:
            ztf.Tensor: Next-token logits `(B, T, vocab_size)`.
        """
        token_ids = inputs[0]
        b_sz, t_len = token_ids.shape
        x = ztf.gather(self.embed, token_ids) * math.sqrt(float(self.d_model))

        norm_x = _rms_norm(x, self.attn_norm)
        q = ztf.transpose(
            ztf.reshape(ztf.matmul(norm_x, self.wq), (b_sz, t_len, self.n_q_heads, self.head_dim)),
            (0, 2, 1, 3),
        )
        k = ztf.transpose(
            ztf.reshape(ztf.matmul(norm_x, self.wk), (b_sz, t_len, self.n_kv_heads, self.head_dim)),
            (0, 2, 1, 3),
        )
        v = ztf.transpose(
            ztf.reshape(ztf.matmul(norm_x, self.wv), (b_sz, t_len, self.n_kv_heads, self.head_dim)),
            (0, 2, 1, 3),
        )

        cos_sl = self.rope_cos[:t_len, :][None, None, :, :]
        sin_sl = self.rope_sin[:t_len, :][None, None, :, :]
        q = _apply_rope_even_odd(q, cos_sl, sin_sl)
        k = _apply_rope_even_odd(k, cos_sl, sin_sl)

        rep = self.n_q_heads // self.n_kv_heads
        k_exp = _repeat_kv_heads(k, rep)
        v_exp = _repeat_kv_heads(v, rep)

        scores = ztf.matmul(q, ztf.transpose(k_exp, (0, 1, 3, 2))) * (
            1.0 / math.sqrt(float(self.head_dim))
        )
        probs = ztf.nn.softmax(scores + self.causal_mask[:t_len, :t_len][None, None, :, :], axis=-1)
        attn_out = ztf.reshape(
            ztf.transpose(ztf.matmul(probs, v_exp), (0, 2, 1, 3)),
            (b_sz, t_len, self.d_model),
        )
        x = x + ztf.matmul(attn_out, self.wo)

        ffn_in = _rms_norm(x, self.ffn_norm)
        geglu = ztf.nn.gelu(ztf.matmul(ffn_in, self.gate_proj)) * ztf.matmul(ffn_in, self.up_proj)
        x = x + ztf.matmul(geglu, self.down_proj)

        h_final = _rms_norm(x, self.final_norm)
        return ztf.matmul(h_final, ztf.transpose(self.embed, (1, 0)))


class _Qwen3HeadProj(ztf.Module):
    """Linear projection child module used inside `_Qwen3Module`'s `dict` container."""

    def __init__(self, in_dim: int, out_dim: int, shared_var: ztf.Variable | None = None) -> None:
        """Initialize `_Qwen3HeadProj` with a new or shared/tied `Variable`.

        Args:
            in_dim: Input feature dimension.
            out_dim: Output feature dimension.
            shared_var: Optional shared `Variable` to test tied-weight deduplication.
        """
        super().__init__(name="qwen3_proj")
        gen = ztf.random.Generator.from_seed(61 + in_dim + out_dim)
        self.weight = (
            shared_var
            if shared_var is not None
            else ztf.Variable(gen.normal((in_dim, out_dim), stddev=0.15))
        )

    def __call__(self, *inputs: ztf.Tensor) -> ztf.Tensor:
        """Project `inputs[0]` by `self.weight`.

        Args:
            *inputs: Input activation tensor.

        Returns:
            ztf.Tensor: Projected activation tensor.
        """
        return ztf.matmul(inputs[0], self.weight)


class _Qwen3Module(ztf.Module):
    """Compact `Qwen 3` model exercising QK-RMSNorm, RoPE, GQA, SwiGLU, `dict` modules, and tied weights."""

    def __init__(
        self,
        vocab_size: int = 10,
        d_model: int = 8,
        n_q_heads: int = 2,
        n_kv_heads: int = 1,
        max_seq: int = 6,
    ) -> None:
        """Initialize `_Qwen3Module` with QK-RMSNorm, `dict` projections, and tied embedding weight.

        Args:
            vocab_size: Vocabulary size.
            d_model: Hidden dimension.
            n_q_heads: Query head count.
            n_kv_heads: Key/value head count.
            max_seq: Maximum sequence length.
        """
        super().__init__(name="qwen3")
        self.d_model = d_model
        self.n_q_heads = n_q_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = d_model // n_q_heads
        gen = ztf.random.Generator.from_seed(71)

        self.wte = ztf.Variable(gen.normal((vocab_size, d_model), stddev=0.15))
        self.tied_wte_alias = self.wte
        self.attn_norm = ztf.Variable(ztf.ones((d_model,)))
        self.q_norm = ztf.Variable(ztf.ones((self.head_dim,)))
        self.k_norm = ztf.Variable(ztf.ones((self.head_dim,)))
        self.projs = {
            "q": _Qwen3HeadProj(d_model, n_q_heads * self.head_dim),
            "k": _Qwen3HeadProj(d_model, n_kv_heads * self.head_dim),
            "v": _Qwen3HeadProj(d_model, n_kv_heads * self.head_dim),
            "o": _Qwen3HeadProj(d_model, d_model),
        }
        self.ffn_norm = ztf.Variable(ztf.ones((d_model,)))
        self.w_gate = ztf.Variable(gen.normal((d_model, 2 * d_model), stddev=0.15))
        self.w_up = ztf.Variable(gen.normal((d_model, 2 * d_model), stddev=0.15))
        self.w_down = ztf.Variable(gen.normal((2 * d_model, d_model), stddev=0.15))
        self.final_norm = ztf.Variable(ztf.ones((d_model,)))

        half = self.head_dim // 2
        cos_rows = [
            [math.cos(pos / (12.0 ** (2.0 * i / self.head_dim))) for i in range(half)]
            for pos in range(max_seq)
        ]
        sin_rows = [
            [math.sin(pos / (12.0 ** (2.0 * i / self.head_dim))) for i in range(half)]
            for pos in range(max_seq)
        ]
        self.rope_cos = ztf.Variable(ztf.Tensor(cos_rows, dtype=ztf.float32), trainable=False)
        self.rope_sin = ztf.Variable(ztf.Tensor(sin_rows, dtype=ztf.float32), trainable=False)
        self.causal_mask = ztf.Variable(_causal_mask_matrix(max_seq), trainable=False)

    def __call__(self, *inputs: ztf.Tensor) -> ztf.Tensor:
        """Run Qwen 3 forward pass with QK-RMSNorm, RoPE, GQA, SwiGLU, and tied output head.

        Args:
            *inputs: Integer token IDs `(B, T)`.

        Returns:
            ztf.Tensor: Next-token logits `(B, T, vocab_size)`.
        """
        token_ids = inputs[0]
        b_sz, t_len = token_ids.shape
        x = ztf.gather(self.wte, token_ids)

        norm_x = _rms_norm(x, self.attn_norm)
        q = ztf.transpose(
            ztf.reshape(self.projs["q"](norm_x), (b_sz, t_len, self.n_q_heads, self.head_dim)),
            (0, 2, 1, 3),
        )
        k = ztf.transpose(
            ztf.reshape(self.projs["k"](norm_x), (b_sz, t_len, self.n_kv_heads, self.head_dim)),
            (0, 2, 1, 3),
        )
        v = ztf.transpose(
            ztf.reshape(self.projs["v"](norm_x), (b_sz, t_len, self.n_kv_heads, self.head_dim)),
            (0, 2, 1, 3),
        )

        q = _rms_norm(q, self.q_norm)
        k = _rms_norm(k, self.k_norm)
        cos_sl = self.rope_cos[:t_len, :][None, None, :, :]
        sin_sl = self.rope_sin[:t_len, :][None, None, :, :]
        q = _apply_rope_even_odd(q, cos_sl, sin_sl)
        k = _apply_rope_even_odd(k, cos_sl, sin_sl)

        rep = self.n_q_heads // self.n_kv_heads
        k_exp = _repeat_kv_heads(k, rep)
        v_exp = _repeat_kv_heads(v, rep)

        scores = ztf.matmul(q, ztf.transpose(k_exp, (0, 1, 3, 2))) * (
            1.0 / math.sqrt(float(self.head_dim))
        )
        probs = ztf.nn.softmax(scores + self.causal_mask[:t_len, :t_len][None, None, :, :], axis=-1)
        attn_out = ztf.reshape(
            ztf.transpose(ztf.matmul(probs, v_exp), (0, 2, 1, 3)),
            (b_sz, t_len, self.d_model),
        )
        x = x + self.projs["o"](attn_out)

        ffn_in = _rms_norm(x, self.ffn_norm)
        gate_raw = ztf.matmul(ffn_in, self.w_gate)
        swiglu = (gate_raw * ztf.nn.sigmoid(gate_raw)) * ztf.matmul(ffn_in, self.w_up)
        x = x + ztf.matmul(swiglu, self.w_down)

        h_final = _rms_norm(x, self.final_norm)
        return ztf.matmul(h_final, ztf.transpose(self.tied_wte_alias, (1, 0)))


def _verify_module_aot_and_grad_parity(
    model: _MLPModule | _CNNModule | _NanoGPTModule | _Gemma4Module | _Qwen3Module,
    sample_input: ztf.Tensor,
    input_spec: IrTensorSpec,
) -> None:
    """Verify eager IR steps, AoT `ProvenGraph[FullyVerifiedPhase]`, and `GradientTape` vs `grad_proven` parity.

    Args:
        model: Target `ztf.Module` architecture (`MLP`, `CNN`, `NanoGPT`, `Gemma 4`, or `Qwen 3`).
        sample_input: Concrete sample input batch `ztf.Tensor`.
        input_spec: Matching `ml_switcheroo_ir.TensorSpec` for AoT compilation.
    """
    before_steps = get_eager_ir_step_count()
    eager_out = model(sample_input)
    after_steps = get_eager_ir_step_count()
    assert after_steps > before_steps

    proven_res = trace_functionalized_module_to_proven_graph(
        TENSORFLOW_FRONTEND_CONTRACT,
        model,
        [input_spec],
        name=model.name,
    )
    assert isinstance(proven_res, Ok), f"AoT compilation failed for {model.name}: {proven_res}"
    proven: ProvenGraph[FullyVerifiedPhase] = proven_res.value
    assert isinstance(proven, ProvenGraph)

    logical = proven.graph
    assert all(n.domain != "ml.switcheroo.state" for n in logical.nodes.values())

    feeds: dict[str, OpValue] = {}
    t_vars = model.trainable_variables
    nt_vars = model.non_trainable_variables
    ordered_tensors = [
        *[_to_tensor(v) for v in t_vars],
        *[_to_tensor(b) for b in nt_vars],
        _to_tensor(sample_input),
    ]
    for in_id, ct in zip(logical.inputs, ordered_tensors, strict=True):
        feeds[in_id] = ct.data

    aot_eval = evaluate_graph(proven, feeds, backend=_TfGraphEvalBackend)
    aot_out = _wrap_tensor(as_operand(aot_eval[logical.outputs[0]]))
    ztf.debugging.assert_near(eager_out, aot_out, rtol=1e-4, atol=1e-4)

    @ztf.function
    def _compiled_loss(x_in: ztf.Tensor) -> ztf.Tensor:
        """Compute scalar mean-square loss on `model(x_in)` for `@ztf.function` verification.

        Args:
            x_in: Model input batch.

        Returns:
            ztf.Tensor: Scalar mean-square objective.
        """
        preds = model(x_in)
        return ztf.reduce_mean(preds * preds)

    cf_loss = _compiled_loss.get_concrete_function(sample_input)
    assert isinstance(cf_loss.proven_graph, ProvenGraph)
    fn_loss_val = _compiled_loss(sample_input)

    with ztf.GradientTape() as tape:
        for tv in t_vars:
            tape.watch(tv)
        tape_preds = model(sample_input)
        tape_loss = ztf.reduce_mean(tape_preds * tape_preds)
    ztf.debugging.assert_near(fn_loss_val, tape_loss, rtol=1e-4, atol=1e-4)

    raw_tape_grads = tape.gradient(tape_loss, list(t_vars))
    assert isinstance(raw_tape_grads, list)
    assert all(isinstance(g, ztf.Tensor) for g in raw_tape_grads)

    loss_logical = cf_loss.proven_graph.graph
    var_in_ids = [in_id for in_id, _ in cf_loss._captured_vars if in_id in loss_logical.inputs]
    trainable_ids_set = {id(tv) for tv in t_vars}
    trainable_in_ids = [
        in_id for in_id, cap_v in cf_loss._captured_vars if id(cap_v) in trainable_ids_set
    ]
    assert len(trainable_in_ids) == len(t_vars)
    assert len(var_in_ids) >= len(t_vars)

    gp_res = grad_proven(
        prepare_tf_graph_for_autodiff(loss_logical),
        trainable_in_ids,
        loss_logical.outputs[0],
    )
    assert isinstance(gp_res, Ok), f"grad_proven failed for {model.name}: {gp_res}"

    loss_feeds: dict[str, OpValue] = {cf_loss._arg_input_ids[0]: _to_tensor(sample_input).data}
    for cap_id, cap_var in cf_loss._captured_vars:
        loss_feeds[cap_id] = _to_tensor(cap_var).data
    gp_graph = gp_res.value.graph
    gp_eval = evaluate_graph(gp_graph, loss_feeds, backend=_TfGraphEvalBackend)
    gp_outs = gp_graph.outputs

    cap_order = [cap_v for _, cap_v in cf_loss._captured_vars if id(cap_v) in trainable_ids_set]
    tape_grad_by_id = {
        id(tv): g for tv, g in zip(t_vars, raw_tape_grads, strict=True) if isinstance(g, ztf.Tensor)
    }
    for cap_var, g_out_id in zip(cap_order, gp_outs, strict=True):
        compiled_g = _wrap_tensor(as_operand(gp_eval[g_out_id]))
        ztf.debugging.assert_near(tape_grad_by_id[id(cap_var)], compiled_g, rtol=1e-3, atol=1e-3)

    loss_before = _scalar_float(tape_loss)
    for tv, g_opt in zip(t_vars, raw_tape_grads, strict=True):
        if isinstance(g_opt, ztf.Tensor):
            tv.assign_sub(g_opt * 0.05)
    after_preds = model(sample_input)
    loss_after = _scalar_float(ztf.reduce_mean(after_preds * after_preds))
    assert loss_after < loss_before


def test_workstream1_gather_conv_onehot_indexing_rng_and_gradients() -> None:
    """Verify Workstream 1 eager IR routing (`get_eager_ir_step_count() > 0`) and AoT tracing."""
    # 1. ztf.gather default axis=0 on 2-D embedding table -> 3-D (B, T, D)
    emb_table = ztf.Tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0], [10.0, 11.0, 12.0]])
    tok_ids = ztf.Tensor([[0, 2, 1], [3, 1, 0]], dtype=ztf.int32)
    s0 = get_eager_ir_step_count()
    gathered = ztf.gather(emb_table, tok_ids)
    assert get_eager_ir_step_count() > s0
    assert gathered.shape == (2, 3, 3)
    ztf.debugging.assert_near(gathered[0, 1], [7.0, 8.0, 9.0])

    # Batched gather (batch_dims=1) in eager and AoT
    batched_g = ztf.gather(
        ztf.Tensor([[[10.0, 11.0], [12.0, 13.0]], [[20.0, 21.0], [22.0, 23.0]]]),
        ztf.Tensor([[1, 0], [0, 1]], dtype=ztf.int32),
        axis=1,
        batch_dims=1,
    )
    assert batched_g.shape == (2, 2, 2)

    # 2. ztf.conv with strides, SAME/EXPLICIT padding, NHWC/NCHW, dilations, and groups
    img_nhwc = ztf.ones((1, 4, 4, 4))
    ker_grp = ztf.ones((2, 2, 2, 4))
    s_conv = get_eager_ir_step_count()
    c_same = ztf.conv(
        img_nhwc,
        ker_grp,
        strides=[1, 2, 2, 1],
        padding="SAME",
        data_format="NHWC",
        dilations=[1, 1, 1, 1],
        groups=2,
    )
    assert get_eager_ir_step_count() > s_conv
    assert c_same.shape == (1, 2, 2, 4)

    c_exp_nhwc = ztf.conv(
        ztf.ones((1, 3, 3, 2)),
        ztf.ones((2, 2, 2, 2)),
        strides=1,
        padding="EXPLICIT",
        explicit_paddings=[0, 0, 1, 1, 1, 1, 0, 0],
        data_format="NHWC",
    )
    assert c_exp_nhwc.shape == (1, 4, 4, 2)

    c_exp_nchw = ztf.conv(
        ztf.ones((1, 2, 3, 3)),
        ztf.ones((2, 2, 2, 2)),
        strides=[1, 1, 1, 1],
        padding="EXPLICIT",
        explicit_paddings=[0, 0, 0, 0, 1, 0, 0, 1],
        data_format="NCHW",
    )
    assert c_exp_nchw.shape == (1, 2, 3, 3)

    c_exp_short = ztf.conv(
        ztf.ones((1, 3, 3, 2)),
        ztf.ones((2, 2, 2, 2)),
        strides=(1, 1),
        padding="EXPLICIT",
        explicit_paddings=[1, 0, 0, 1],
        data_format="channels_last",
        dilations=(2, 2),
    )
    assert c_exp_short.shape == (1, 2, 2, 2)

    # 3. ztf.one_hot with negative out-of-range index, custom on/off values, axis=0, and AoT trace
    s_oh = get_eager_ir_step_count()
    oh = ztf.one_hot([-1, 0, 2, 5], depth=3, on_value=2.0, off_value=-1.0, axis=-1)
    assert get_eager_ir_step_count() > s_oh
    ztf.debugging.assert_near(
        oh,
        [[-1.0, -1.0, -1.0], [2.0, -1.0, -1.0], [-1.0, -1.0, 2.0], [-1.0, -1.0, -1.0]],
    )
    oh_ax0 = ztf.one_hot([0, 1], depth=2, axis=0, dtype=ztf.int32)
    assert isinstance(oh_ax0, ztf.Tensor)
    assert oh_ax0.shape == (2, 2) and oh_ax0.dtype == ztf.int32

    @ztf.function
    def _traced_onehot_where_gathernd(
        idx_in: ztf.Tensor,
        mat_in: ztf.Tensor,
    ) -> tuple[ztf.Tensor, ztf.Tensor, ztf.Tensor, ztf.Tensor]:
        """Trace `one_hot`, 1-arg `where`, boolean mask `__getitem__`, and `gather_nd` in AoT mode.

        Args:
            idx_in: 1-D integer indices.
            mat_in: 2-D float matrix.

        Returns:
            tuple[ztf.Tensor, ztf.Tensor, ztf.Tensor, ztf.Tensor]: Traced outputs.
        """
        oh_t_opt = ztf.one_hot(
            idx_in, depth=3, on_value=3.0, off_value=1.0, axis=0, dtype=ztf.float32
        )
        oh_t = oh_t_opt if isinstance(oh_t_opt, ztf.Tensor) else mat_in
        mask = mat_in > 2.0
        nz_coords = ztf.where(mask)
        masked_vals = mat_in[mask]
        gnd_t = ztf.gather_nd(
            ztf.reshape(mat_in, (2, 2, 1)),
            ztf.Tensor([[[1]], [[0]]], dtype=ztf.int32),
            batch_dims=-1,
        )
        return (oh_t, nz_coords, masked_vals, gnd_t)

    cf_comb = _traced_onehot_where_gathernd.get_concrete_function(
        ztf.Tensor([0, 2], dtype=ztf.int32),
        ztf.Tensor([[1.0, 4.0], [3.0, 0.5]]),
    )
    assert isinstance(cf_comb.proven_graph, ProvenGraph)
    oh_r, nz_r, mv_r, gnd_r = _traced_onehot_where_gathernd(
        ztf.Tensor([0, 2], dtype=ztf.int32),
        ztf.Tensor([[1.0, 4.0], [3.0, 0.5]]),
    )
    assert oh_r.shape == (3, 2)
    assert nz_r.shape == (2, 2)
    ztf.debugging.assert_near(mv_r, [4.0, 3.0])
    ztf.debugging.assert_near(gnd_r, [[[4.0]], [[3.0]]])

    # Eager 1-arg where (empty & non-empty) and Variable.scatter_nd_* inside @ztf.function
    assert ztf.where(ztf.Tensor([[False, False]])).shape == (0, 2)
    assert ztf.where(ztf.Tensor(True)).shape == (1, 0)
    assert ztf.where(ztf.Tensor(False)).shape == (0, 0)

    v_scat = ztf.Variable([[1.0, 2.0], [3.0, 4.0]])

    @ztf.function
    def _traced_scatter(upd_row: ztf.Tensor) -> ztf.Tensor:
        """Trace `Variable.scatter_nd_update`, `scatter_nd_add`, and `scatter_nd_sub`.

        Args:
            upd_row: Replacement row vector `(1, 2)`.

        Returns:
            ztf.Tensor: Updated variable value.
        """
        v_scat.scatter_nd_update([[0]], upd_row)
        v_scat.scatter_nd_add([[1]], [[2.0, 2.0]])
        v_scat.scatter_nd_sub([[0]], [[1.0, 1.0]])
        return v_scat.read_value()

    scat_out = _traced_scatter(ztf.Tensor([[10.0, 20.0]]))
    ztf.debugging.assert_near(scat_out, [[9.0, 19.0], [5.0, 6.0]])
    ztf.debugging.assert_near(v_scat, [[9.0, 19.0], [5.0, 6.0]])

    # 4. ztf.random.Generator & stateless RNG without .tolist()
    gen_unseeded = ztf.random.Generator(seed=None)
    s_rng = get_eager_ir_step_count()
    r_u = gen_unseeded.uniform((2, 3), minval=0.0, maxval=5.0, dtype=ztf.int32)
    r_n = gen_unseeded.normal((), mean=1.0, stddev=0.5, dtype=ztf.float64)
    r_tn = gen_unseeded.truncated_normal(
        ztf.Tensor([2, 2]), mean=0.0, stddev=1.0, dtype=ztf.float64
    )
    assert get_eager_ir_step_count() > s_rng
    assert r_u.shape == (2, 3) and r_u.dtype == ztf.int32
    assert r_n.shape == () and r_n.dtype == ztf.float64
    assert r_tn.shape == (2, 2) and r_tn.dtype == ztf.float64

    assert ztf.random.uniform(None, seed=3).shape == (1,)
    assert ztf.random.truncated_normal((), dtype=ztf.float32, seed=5).shape == ()
    assert ztf.random.stateless_uniform((2,), seed=ztf.Tensor([7, 9])).shape == (2,)
    assert ztf.random.Generator.from_key_counter("non_numeric_key").state.shape == (2,)

    traced_gen = ztf.random.Generator.from_seed(99)

    @ztf.function
    def _traced_rng_fn() -> tuple[ztf.Tensor, ztf.Tensor, ztf.Tensor, ztf.Tensor]:
        """Trace stateful and stateless RNG ops (`RandomUniform`, `RandomNormal`, `ParameterizedTruncatedNormal`).

        Returns:
            tuple[ztf.Tensor, ztf.Tensor, ztf.Tensor, ztf.Tensor]: Sampled tensors.
        """
        u_t = traced_gen.uniform((), minval=0.0, maxval=4.0, dtype=ztf.int32)
        n_t = traced_gen.normal((2, 2), mean=0.0, stddev=1.0, dtype=ztf.float64)
        tn_t = traced_gen.truncated_normal((), mean=1.0, stddev=0.5)
        sn_t = ztf.random.stateless_normal(ztf.Tensor([2]), seed=ztf.Tensor([1, 2]))
        return (u_t, n_t, tn_t, sn_t)

    cf_rng = _traced_rng_fn.get_concrete_function()
    assert isinstance(cf_rng.proven_graph, ProvenGraph)
    u_ev, n_ev, tn_ev, sn_ev = _traced_rng_fn()
    assert u_ev.shape == () and n_ev.shape == (2, 2) and tn_ev.shape == () and sn_ev.shape == ()

    # 5. ztf.gradients real symbolic differentiation via ml_switcheroo_compiler.grad
    @ztf.function
    def _symbolic_gradients_fn(
        x_in: ztf.Tensor,
        unused_in: ztf.Tensor,
    ) -> tuple[ztf.Tensor, ztf.Tensor, ztf.Tensor]:
        """Compute symbolic `ztf.gradients` with multi-`ys`, `grad_ys`, `stop_gradients`, and `'zero'`.

        Args:
            x_in: Differentiated variable tensor.
            unused_in: Disconnected tensor to verify `unconnected_gradients='zero'`.

        Returns:
            tuple[ztf.Tensor, ztf.Tensor, ztf.Tensor]: `(dy_dx, stopped_dx, unconnected_zero)`.
        """
        y1 = x_in * x_in * x_in
        y2 = 2.0 * x_in
        g_list = ztf.gradients(
            [y1, y2],
            [x_in, unused_in],
            grad_ys=[ztf.ones_like(x_in), ztf.ones_like(x_in)],
            unconnected_gradients="zero",
        )
        g_main = g_list[0] if g_list and g_list[0] is not None else ztf.zeros_like(x_in)
        g_unconn = g_list[1] if g_list and g_list[1] is not None else ztf.ones_like(unused_in)

        stopped_branch = x_in * 5.0
        stopped_total = stopped_branch + x_in * 2.0
        g_stop_list = ztf.gradients(
            stopped_total,
            [x_in],
            stop_gradients=[stopped_branch],
        )
        g_stop = (
            g_stop_list[0] if g_stop_list and g_stop_list[0] is not None else ztf.zeros_like(x_in)
        )
        return (g_main, g_stop, g_unconn)

    cf_grad = _symbolic_gradients_fn.get_concrete_function(
        ztf.Tensor([2.0, 3.0]), ztf.Tensor([9.0])
    )
    assert isinstance(cf_grad.proven_graph, ProvenGraph)
    g_poly, g_stopped, g_zero = _symbolic_gradients_fn(ztf.Tensor([2.0, 3.0]), ztf.Tensor([9.0]))
    # d/dx (x^3 + 2x) = 3x^2 + 2 -> at [2, 3] = [14, 29]
    ztf.debugging.assert_near(g_poly, [14.0, 29.0])
    ztf.debugging.assert_near(g_stopped, [2.0, 2.0])
    ztf.debugging.assert_near(g_zero, [0.0])

    # Eager ztf.gradients unconnected 'none' vs 'zero' and grad_ys
    vx_e = ztf.Variable([4.0, 5.0])
    vy_e = ztf.Variable([1.0, 2.0])
    eg_cot = ztf.gradients(vx_e, [vx_e, vy_e], grad_ys=ztf.Tensor([3.0, 7.0]))
    assert eg_cot is not None and eg_cot[0] is not None and eg_cot[1] is None
    ztf.debugging.assert_near(eg_cot[0], [3.0, 7.0])
    eg_zero = ztf.gradients(vx_e, [vy_e], unconnected_gradients=ztf.UnconnectedGradients.ZERO)
    assert eg_zero is not None and eg_zero[0] is not None
    ztf.debugging.assert_near(eg_zero[0], [0.0, 0.0])


def test_workstream2_aot_slicing_state_pytrees_inlining_cond_and_while_loop() -> None:
    """Verify Workstream 2 AoT slicing, stateful `Variable.assign*`, PyTree `@ztf.function`, `cond`, and `while_loop`."""
    # 1. RoPE step slicing (::2, 1::2), Ellipsis, None, negative slice, causal mask, rank>=2 constant lifting
    closure_2d_const = ztf.Tensor([[1.0, 0.5], [-0.5, 2.0]])
    trace_counter = [0]

    @ztf.function
    def _pytree_slicing_fn(
        x_4d: ztf.Tensor,
        nested_in: dict[str, tuple[ztf.Tensor, list[ztf.Tensor]]],
    ) -> dict[str, tuple[ztf.Tensor, list[ztf.Tensor]]]:
        """Exercise N-D slicing, rank-2 constant lifting, and nested `dict`/`tuple`/`list` PyTrees.

        Args:
            x_4d: 4-D tensor `(1, 2, 3, 4)`.
            nested_in: Nested input PyTree.

        Returns:
            dict[str, tuple[ztf.Tensor, list[ztf.Tensor]]]: Nested output PyTree.
        """
        trace_counter[0] += 1
        even = x_4d[..., ::2]
        odd = x_4d[..., 1::2]
        last_two = x_4d[:, :, -2:, :2]
        proj = ztf.matmul(even[:, 0, 0, :], closure_2d_const)
        passthrough, inner_list = nested_in["pair"]
        return {
            "sliced": (even + odd, [last_two[:, None, ...], proj + inner_list[0]]),
            "echo": (passthrough, [passthrough * 2.0]),
        }

    x_sample = ztf.reshape(ztf.Tensor([float(i) for i in range(24)]), (1, 2, 3, 4))
    nested_arg = {"pair": (ztf.Tensor([3.0, 4.0]), [ztf.Tensor([[1.0, 1.0]])])}

    out1 = _pytree_slicing_fn(x_sample, nested_arg)
    out2 = _pytree_slicing_fn(x_sample * 2.0, nested_arg)
    assert trace_counter[0] == 1
    assert out1["sliced"][0].shape == (1, 2, 3, 2)
    assert out1["sliced"][1][0].shape == (1, 1, 2, 2, 2)
    ztf.debugging.assert_near(out1["echo"][0], [3.0, 4.0])
    ztf.debugging.assert_near(out2["echo"][1][0], [6.0, 8.0])

    cf_slice = _pytree_slicing_fn.get_concrete_function(x_sample, nested_arg)
    assert isinstance(cf_slice.proven_graph, ProvenGraph)
    slice_ops = {n.op_type for n in cf_slice.proven_graph.graph.nodes.values()}
    assert "Slice" in slice_ops

    # List and flat dict structured_outputs branches + TensorSpec inside nested PyTree in get_concrete_function
    @ztf.function
    def _list_out_fn(pair: tuple[ztf.Tensor, list[ztf.Tensor]]) -> list[ztf.Tensor]:
        """Return a `list[Tensor]` from a nested tuple/list input.

        Args:
            pair: `(a, [b])` input container.

        Returns:
            list[ztf.Tensor]: `[a + b, a - b]`.
        """
        return [pair[0] + pair[1][0], pair[0] - pair[1][0]]

    cf_list = _list_out_fn.get_concrete_function(
        (ztf.TensorSpec((2,), ztf.float32), [ztf.TensorSpec((2,), ztf.float32)])
    )
    assert isinstance(cf_list.proven_graph, ProvenGraph)
    assert isinstance(cf_list.structured_outputs, list) and len(cf_list.structured_outputs) == 2
    list_res = _list_out_fn((ztf.Tensor([5.0, 6.0]), [ztf.Tensor([1.0, 2.0])]))
    ztf.debugging.assert_near(list_res[0], [6.0, 8.0])
    ztf.debugging.assert_near(list_res[1], [4.0, 4.0])

    @ztf.function
    def _dict_out_fn(cfg: dict[str, ztf.Tensor]) -> dict[str, ztf.Tensor]:
        """Return a flat `dict[str, Tensor]` output.

        Args:
            cfg: Input tensor mapping.

        Returns:
            dict[str, ztf.Tensor]: Output tensor mapping.
        """
        return {"scaled": cfg["x"] * 3.0}

    cf_dict = _dict_out_fn.get_concrete_function({"x": ztf.TensorSpec((2,), ztf.float32)})
    assert isinstance(cf_dict.structured_outputs, dict)
    ztf.debugging.assert_near(_dict_out_fn({"x": ztf.Tensor([2.0, 4.0])})["scaled"], [6.0, 12.0])

    # 2. Outer AoT TracerSession inlining of @ztf.function
    @ztf.function
    def _inner_block(v_in: ztf.Tensor) -> ztf.Tensor:
        """Inner `@ztf.function` to be inlined inside an outer `TracerSession`.

        Args:
            v_in: Input tensor.

        Returns:
            ztf.Tensor: `relu(v_in * 2.0 + 1.0)`.
        """
        return ztf.nn.relu(v_in * 2.0 + 1.0)

    class _CallingTfFunctionModule(ztf.Module):
        """`ztf.Module` invoking an inner `@ztf.function` during `trace_functionalized_module_to_proven_graph`."""

        def __init__(self) -> None:
            """Initialize `_CallingTfFunctionModule` with a scale `Variable`."""
            super().__init__(name="inlined_fn_mod")
            self.w = ztf.Variable([0.5, 1.5])

        def __call__(self, *inputs: ztf.Tensor) -> ztf.Tensor:
            """Invoke `_inner_block` inside the module forward pass.

            Args:
                *inputs: Input tensor `(B, 2)`.

            Returns:
                ztf.Tensor: Scaled inner block activation.
            """
            return _inner_block(inputs[0]) * self.w

    inlined_mod = _CallingTfFunctionModule()
    inlined_proven = trace_functionalized_module_to_proven_graph(
        TENSORFLOW_FRONTEND_CONTRACT,
        inlined_mod,
        [IrTensorSpec(shape=(2, 2), dtype=IrDType("float32"))],
    )
    assert isinstance(inlined_proven, Ok)

    # 3. Constrained Variable.assign / assign_add / assign_sub in @ztf.function with side-effect writeback
    def _clip_0_10(t: ztf.Tensor) -> ztf.Tensor:
        """Clamp `t` into `[0.0, 10.0]`.

        Args:
            t: Input tensor.

        Returns:
            ztf.Tensor: Clipped tensor.
        """
        clipped = ztf.clip_by_value(t, 0.0, 10.0)
        return clipped if isinstance(clipped, ztf.Tensor) else t

    v_const = ztf.Variable(
        [1.0, 2.0],
        constraint=_clip_0_10,
    )

    @ztf.function
    def _mutate_side_effect_only(delta: ztf.Tensor) -> ztf.Tensor:
        """Mutate `v_const` via constrained `assign*` while returning an unrelated expression.

        Args:
            delta: Additive delta tensor.

        Returns:
            ztf.Tensor: `delta * 2.0` (distinct from `v_const` output node).
        """
        v_const.assign([5.0, 6.0], read_value=False)
        v_const.assign_add(delta, read_value=False)
        v_const.assign_sub([1.0, 20.0], read_value=False)
        return delta * 2.0

    cf_mut = _mutate_side_effect_only.get_concrete_function(ztf.Tensor([3.0, 3.0]))
    mut_domains = {n.domain for n in cf_mut.proven_graph.graph.nodes.values()}
    assert "ml.switcheroo.state" in mut_domains
    ret_val = _mutate_side_effect_only(ztf.Tensor([3.0, 3.0]))
    ztf.debugging.assert_near(ret_val, [6.0, 6.0])
    # (5+3-1=7, 6+3-20=-11 -> clipped to [7.0, 0.0])
    ztf.debugging.assert_near(v_const, [7.0, 0.0])

    # 4. ztf.cond preserving false_fn on tuple and list returns
    @ztf.function
    def _cond_tuple_and_list(
        flag: ztf.Tensor,
        x_val: ztf.Tensor,
    ) -> tuple[tuple[ztf.Tensor, ztf.Tensor], list[ztf.Tensor]]:
        """Return both tuple and list `ztf.cond` outputs to verify `false_fn` preservation.

        Args:
            flag: Boolean predicate tensor.
            x_val: Numeric tensor.

        Returns:
            tuple[tuple[ztf.Tensor, ztf.Tensor], list[ztf.Tensor]]: Conditional tuple and list results.
        """
        tup_res = ztf.cond(
            flag,
            lambda: (x_val + 10.0, x_val * 2.0),
            lambda: (x_val - 10.0, x_val * 5.0),
        )
        lst_res = ztf.cond(
            flag,
            lambda: [x_val + 1.0],
            lambda: [x_val + 99.0],
        )
        t_pair = (
            (tup_res[0], tup_res[1])
            if isinstance(tup_res, tuple) and len(tup_res) == 2
            else (x_val, x_val)
        )
        l_only = lst_res if isinstance(lst_res, list) else [x_val]
        return (t_pair, l_only)

    true_tup, true_lst = _cond_tuple_and_list(ztf.Tensor(True), ztf.Tensor([3.0, 4.0]))
    false_tup, false_lst = _cond_tuple_and_list(ztf.Tensor(False), ztf.Tensor([3.0, 4.0]))
    ztf.debugging.assert_near(true_tup[0], [13.0, 14.0])
    ztf.debugging.assert_near(true_tup[1], [6.0, 8.0])
    ztf.debugging.assert_near(true_lst[0], [4.0, 5.0])
    ztf.debugging.assert_near(false_tup[0], [-7.0, -6.0])
    ztf.debugging.assert_near(false_tup[1], [15.0, 20.0])
    ztf.debugging.assert_near(false_lst[0], [102.0, 103.0])

    # 5. ztf.while_loop AoT Loop subgraphs (single Tensor, multi-Tensor tuple, and multi-Tensor list + outer capture)
    @ztf.function
    def _while_multi_state(
        limit: ztf.Tensor, init_acc: ztf.Tensor
    ) -> tuple[ztf.Tensor, ztf.Tensor, ztf.Tensor]:
        """Run single, tuple, and list `while_loop`s capturing outer `limit` in AoT `Loop` subgraphs.

        Args:
            limit: Integer/float loop bound captured from outer `@ztf.function` scope.
            init_acc: Initial accumulator vector `(2,)`.

        Returns:
            tuple[ztf.Tensor, ztf.Tensor, ztf.Tensor]: `(single_res, tuple_acc, list_acc)`.
        """

        def _s_cond(c: ztf.Tensor) -> ztf.Tensor:
            """Check `c < limit`.

            Args:
                c: Scalar loop counter.

            Returns:
                ztf.Tensor: Boolean tensor.
            """
            return c < limit

        def _s_body(c: ztf.Tensor) -> ztf.Tensor:
            """Increment `c` by `1.0`.

            Args:
                c: Scalar loop counter.

            Returns:
                ztf.Tensor: Incremented counter.
            """
            return c + 1.0

        def _t_cond(i: ztf.Tensor, _acc: ztf.Tensor) -> ztf.Tensor:
            """Check `i < 4`.

            Args:
                i: Integer iteration counter.
                _acc: Accumulator vector.

            Returns:
                ztf.Tensor: Boolean tensor.
            """
            return i < 4

        def _t_body(i: ztf.Tensor, acc: ztf.Tensor) -> tuple[ztf.Tensor, ztf.Tensor]:
            """Advance `(i, acc)` by one step.

            Args:
                i: Integer iteration counter.
                acc: Accumulator vector.

            Returns:
                tuple[ztf.Tensor, ztf.Tensor]: Updated `(i, acc)`.
            """
            return (i + 1, acc + ztf.cast(i, ztf.float32) + 1.0)

        def _l_cond(c: ztf.Tensor) -> ztf.Tensor:
            """Check `c < 3.0`.

            Args:
                c: List loop state scalar.

            Returns:
                ztf.Tensor: Boolean tensor.
            """
            return c < 3.0

        def _l_body(c: ztf.Tensor) -> list[ztf.Tensor]:
            """Advance `[c]` by `1.5`.

            Args:
                c: List loop state scalar.

            Returns:
                list[ztf.Tensor]: Updated 1-element list.
            """
            return [c + 1.5]

        single_out = ztf.while_loop(_s_cond, _s_body, ztf.Tensor(0.0))
        tup_out = ztf.while_loop(
            _t_cond,
            _t_body,
            (ztf.Tensor(0, dtype=ztf.int32), init_acc),
        )
        lst_out = ztf.while_loop(_l_cond, _l_body, [ztf.Tensor(0.0)])
        s_t = single_out if isinstance(single_out, ztf.Tensor) else ztf.Tensor(0.0)
        t_acc = tup_out[1] if isinstance(tup_out, tuple) else init_acc
        l_acc = lst_out[0] if isinstance(lst_out, list) else ztf.Tensor(0.0)
        return (s_t, t_acc, l_acc)

    cf_while = _while_multi_state.get_concrete_function(ztf.Tensor(5.0), ztf.Tensor([10.0, 20.0]))
    assert isinstance(cf_while.proven_graph, ProvenGraph)
    loop_nodes = [n for n in cf_while.proven_graph.graph.nodes.values() if n.op_type == "Loop"]
    assert len(loop_nodes) == 3
    s_res, t_res, l_res = _while_multi_state(ztf.Tensor(5.0), ztf.Tensor([10.0, 20.0]))
    ztf.debugging.assert_near(s_res, 5.0)
    # init_acc + (1 + 2 + 3 + 4) = init_acc + 10
    ztf.debugging.assert_near(t_res, [20.0, 30.0])
    ztf.debugging.assert_near(l_res, 3.0)


def test_workstream3_module_tracking_hybrid_keras_and_frontend_contract() -> None:
    """Verify `ztf.Module` pre-constructed/container/hybrid/lazy/tied tracking and `TENSORFLOW_FRONTEND_CONTRACT`."""
    shared_weight = ztf.Variable([[1.0, 0.5], [-0.5, 2.0]])
    pre_leaf_a = _Qwen3HeadProj(2, 2, shared_var=shared_weight)
    pre_leaf_b = _Qwen3HeadProj(2, 2, shared_var=shared_weight)
    arg_only_sub = _Qwen3HeadProj(2, 2)

    class _ComplexCompositeModule(ztf.Module):
        """Module combining pre-constructed args, `list`/`tuple`/`dict` containers, hybrid Keras, lazy, and tied vars."""

        def __init__(
            self,
            passed_in_sub: ztf.Module,
            *,
            kw_container: Sequence[ztf.Module],
        ) -> None:
            """Initialize `_ComplexCompositeModule` without storing `passed_in_sub` on a public attr.

            Args:
                passed_in_sub: Pre-constructed child module passed positionally.
                kw_container: Pre-constructed child modules passed via keyword sequence.
            """
            super().__init__(name="composite_mod")
            del passed_in_sub, kw_container
            self.seq_children = [pre_leaf_a, (pre_leaf_b,)]
            self.map_vars = {"shared": shared_weight}
            self.hybrid_dense = ztf.keras.layers.Dense(2)
            self.hybrid_bn = ztf.keras.layers.BatchNormalization()
            _ = self.hybrid_bn(self.hybrid_dense(ztf.ones((2, 2))))

            def _clip_0_5(t: ztf.Tensor) -> ztf.Tensor:
                """Clamp `t` into `[0.0, 5.0]`.

                Args:
                    t: Input tensor.

                Returns:
                    ztf.Tensor: Clipped tensor.
                """
                clipped = ztf.clip_by_value(t, 0.0, 5.0)
                return clipped if isinstance(clipped, ztf.Tensor) else t

            self.step_buf = ztf.Variable(0.0, trainable=False)
            self.step_assign_buf = ztf.Variable(0.0, trainable=False)
            self.step_constraint_buf = ztf.Variable(
                1.0,
                trainable=False,
                constraint=_clip_0_5,
            )
            self.lazy_bias: ztf.Variable | None = None
            # Cyclic container safety check
            cyc_list: _CyclicModList = []
            cyc_list.append(cyc_list)
            self.cyc = cyc_list
            self.self_ref = self

        def __call__(self, *inputs: ztf.Tensor) -> ztf.Tensor:
            """Execute hybrid forward pass with lazy `Variable` init and functional buffer updates.

            Args:
                *inputs: Input batch `(B, 2)`.

            Returns:
                ztf.Tensor: Composite output `(B, 2)`.
            """
            if self.lazy_bias is None:
                self.lazy_bias = ztf.Variable([0.1, -0.1])
            self.step_buf.assign_add(1.0)
            self.step_assign_buf.assign(7.0)
            self.step_constraint_buf.assign_add(2.0)
            self.step_constraint_buf.assign_sub(0.5)
            x = inputs[0]
            h = pre_leaf_a(x) + pre_leaf_b(x)
            k_out = ztf.Tensor(self.hybrid_bn(self.hybrid_dense(h)))
            return k_out + self.lazy_bias

    comp = _ComplexCompositeModule(arg_only_sub, kw_container=(pre_leaf_a,))
    # Trigger lazy_bias creation
    x_in = ztf.Tensor([[1.0, 2.0], [3.0, 4.0]])
    eager_y = comp(x_in)
    assert eager_y.shape == (2, 2)

    # Verify deduplication: shared_weight referenced in pre_leaf_a, pre_leaf_b, AND map_vars appears ONCE!
    all_vars = comp.variables
    shared_occurrences = [v for v in all_vars if v is shared_weight]
    assert len(shared_occurrences) == 1
    assert any(v is comp.lazy_bias for v in comp.trainable_variables)
    assert any(m is arg_only_sub for m in comp.submodules)
    assert any(m is pre_leaf_a for m in comp.submodules) and any(
        m is pre_leaf_b for m in comp.submodules
    )

    # GradientTape differentiates through hybrid Dense + BatchNormalization + lazy_bias + shared_weight
    with ztf.GradientTape() as tape:
        y_tape = comp(x_in)
        loss_tape = ztf.reduce_mean(y_tape * y_tape)
    comp_grads = tape.gradient(loss_tape, list(comp.trainable_variables))
    assert isinstance(comp_grads, list)
    # arg_only_sub.weight is unused in forward pass -> None; active weights all have Tensor gradients
    active_grads = [g for g in comp_grads if isinstance(g, ztf.Tensor)]
    assert len(active_grads) >= 5

    # TENSORFLOW_FRONTEND_CONTRACT functionalization: nested TensorTrees, buffer updates, zero Assign pollution
    f_res = functionalize_tf_module(comp)
    assert isinstance(f_res, Ok)
    f_mod = f_res.value
    assert isinstance(f_mod.trainable_params, Mapping)
    assert isinstance(f_mod.non_trainable_buffers, Mapping)
    p_flat = list(f_mod.trainable_params.values())
    b_flat = list(f_mod.non_trainable_buffers.values())
    nested_params: TensorTree = {
        "group_a": {"first": p_flat[0]},
        "group_b": tuple(p_flat[1:]),
    }
    nested_buffers: TensorTree = {
        "buf_seq": tuple(b_flat),
    }
    fwd_nested = f_mod.pure_forward(nested_params, nested_buffers, (_to_tensor(x_in),))
    assert isinstance(fwd_nested, Ok)
    _, updated_bufs = fwd_nested.value
    assert isinstance(updated_bufs, dict) and len(updated_bufs) == len(b_flat)

    # Error branches on nested TensorTrees (empty mapping, empty sequence, nested arity mismatch)
    assert isinstance(f_mod.reconstruct({"empty_map": {}}, f_mod.non_trainable_buffers), Err)
    assert isinstance(f_mod.reconstruct({"empty_seq": ()}, f_mod.non_trainable_buffers), Err)
    assert isinstance(f_mod.reconstruct({"short": (p_flat[0],)}, f_mod.non_trainable_buffers), Err)

    comp_proven = trace_functionalized_module_to_proven_graph(
        TENSORFLOW_FRONTEND_CONTRACT,
        comp,
        [IrTensorSpec(shape=(2, 2), dtype=IrDType("float32"))],
    )
    assert isinstance(comp_proven, Ok)
    assert all(n.domain != "ml.switcheroo.state" for n in comp_proven.value.graph.nodes.values())

    # Passthrough identity module (verifying _ensure_traced_tree_nodes on direct input-to-output)
    class _IdentityPassthroughModule(ztf.Module):
        """Module returning `(inputs[0], {'out': inputs[0]})` directly without intermediate ops."""

        def __call__(self, *inputs: ztf.Tensor) -> tuple[ztf.Tensor, dict[str, ztf.Tensor]]:
            """Return input directly in a nested tuple/dict structure.

            Args:
                *inputs: Single input tensor.

            Returns:
                tuple[ztf.Tensor, dict[str, ztf.Tensor]]: Direct passthrough tree.
            """
            return (inputs[0], {"out": inputs[0]})

    id_proven = trace_functionalized_module_to_proven_graph(
        TENSORFLOW_FRONTEND_CONTRACT,
        _IdentityPassthroughModule(name="passthrough"),
        [IrTensorSpec(shape=(2, 3), dtype=IrDType("float32"))],
    )
    assert isinstance(id_proven, Ok)

    # TENSORFLOW_FRONTEND_CONTRACT on ztf.keras.Model / Sequential (built and unbuilt)
    unbuilt_dense = ztf.keras.layers.Dense(3)
    assert isinstance(functionalize_tf_module(unbuilt_dense), Err)

    keras_model = ztf.keras.Sequential(
        [
            ztf.keras.layers.Dense(6, activation="relu"),
            ztf.keras.layers.BatchNormalization(),
            ztf.keras.layers.Dense(3),
        ]
    )
    _ = keras_model(ztf.ones((2, 4)))
    fk_res = functionalize_tf_module(keras_model)
    assert isinstance(fk_res, Ok)
    assert isinstance(fk_res.value.reconstruct({}, fk_res.value.non_trainable_buffers), Err)
    assert isinstance(fk_res.value.reconstruct(fk_res.value.trainable_params, {}), Err)
    assert isinstance(
        fk_res.value.pure_forward(
            {}, fk_res.value.non_trainable_buffers, (_to_tensor(ztf.ones((2, 4))),)
        ),
        Err,
    )

    keras_proven = trace_functionalized_module_to_proven_graph(
        TENSORFLOW_FRONTEND_CONTRACT,
        keras_model,
        [IrTensorSpec(shape=(2, 4), dtype=IrDType("float32"))],
        name="KerasSequentialModel",
    )
    assert isinstance(keras_proven, Ok)


@pytest.mark.parametrize("arch_name", ["mlp", "cnn", "nanogpt", "gemma4", "qwen3"])
def test_workstream4_all_five_architectures_aot_and_training_parity(arch_name: str) -> None:
    """Verify eager IR, AoT `ProvenGraph[FullyVerifiedPhase]`, and `GradientTape` vs `grad_proven` parity.

    Args:
        arch_name: Architecture key (`'mlp'`, `'cnn'`, `'nanogpt'`, `'gemma4'`, or `'qwen3'`).
    """
    if arch_name == "mlp":
        x_mlp = ztf.Tensor([[0.5, -0.3, 0.8, 0.1, -0.6, 0.4], [-0.2, 0.7, -0.4, 0.9, 0.3, -0.5]])
        _verify_module_aot_and_grad_parity(
            _MLPModule(in_dim=6, hidden_dim=8, out_dim=3),
            x_mlp,
            IrTensorSpec(shape=(2, 6), dtype=IrDType("float32")),
        )
    elif arch_name == "cnn":
        gen = ztf.random.Generator.from_seed(101)
        x_cnn = gen.normal((2, 6, 6, 2))
        _verify_module_aot_and_grad_parity(
            _CNNModule(num_classes=4),
            x_cnn,
            IrTensorSpec(shape=(2, 6, 6, 2), dtype=IrDType("float32")),
        )
    elif arch_name == "nanogpt":
        toks = ztf.Tensor([[1, 3, 5, 2], [0, 4, 2, 7]], dtype=ztf.int32)
        _verify_module_aot_and_grad_parity(
            _NanoGPTModule(vocab_size=12, d_model=8, n_heads=2, max_seq=6),
            toks,
            IrTensorSpec(shape=(2, 4), dtype=IrDType("int32")),
        )
    elif arch_name == "gemma4":
        toks_g = ztf.Tensor([[2, 1, 4, 3], [5, 0, 2, 6]], dtype=ztf.int32)
        _verify_module_aot_and_grad_parity(
            _Gemma4Module(vocab_size=10, d_model=8, n_q_heads=2, n_kv_heads=1, max_seq=6),
            toks_g,
            IrTensorSpec(shape=(2, 4), dtype=IrDType("int32")),
        )
    else:
        toks_q = ztf.Tensor([[1, 2, 3, 4], [4, 3, 2, 1]], dtype=ztf.int32)
        qwen = _Qwen3Module(vocab_size=10, d_model=8, n_q_heads=2, n_kv_heads=1, max_seq=6)
        # Confirm tied embedding variable is deduplicated
        assert sum(1 for v in qwen.trainable_variables if v is qwen.wte) == 1
        _verify_module_aot_and_grad_parity(
            qwen,
            toks_q,
            IrTensorSpec(shape=(2, 4), dtype=IrDType("int32")),
        )


def test_workstream4_mnist_end_to_end_training_convergence() -> None:
    """Train a 28x28x1 10-class MNIST classifier end-to-end using `@ztf.function` and `GradientTape`."""
    # Construct 10 deterministic 28x28x1 synthetic digit templates (one per class 0..9)
    images_nested: list[list[list[list[float]]]] = []
    labels_list: list[int] = []
    for digit in range(10):
        band_start = (digit * 2) % 20
        img: list[list[list[float]]] = [
            [
                [1.0 if (band_start <= r < band_start + 5 and ((c + digit) % 4 == 0)) else 0.0]
                for c in range(28)
            ]
            for r in range(28)
        ]
        images_nested.append(img)
        labels_list.append(digit)

    x_mnist = ztf.Tensor(images_nested, dtype=ztf.float32)
    y_mnist = ztf.Tensor(labels_list, dtype=ztf.int32)
    assert x_mnist.shape == (10, 28, 28, 1)

    class _MNISTConvClassifier(ztf.Module):
        """Compact 28x28x1 -> 10-class MNIST CNN classifier."""

        def __init__(self) -> None:
            """Initialize `_MNISTConvClassifier` strided conv filter and classification head."""
            super().__init__(name="mnist_cnn")
            gen = ztf.random.Generator.from_seed(2026)
            self.conv_w = ztf.Variable(gen.normal((4, 4, 1, 6), stddev=0.2))
            self.conv_b = ztf.Variable(ztf.zeros((6,)))
            # Stride 4 on 28x28 with VALID -> 7x7x6 = 294 features
            self.fc_w = ztf.Variable(gen.normal((7 * 7 * 6, 10), stddev=0.15))
            self.fc_b = ztf.Variable(ztf.zeros((10,)))

        def __call__(self, *inputs: ztf.Tensor) -> ztf.Tensor:
            """Compute 10-class MNIST logits `(B, 10)` from `(B, 28, 28, 1)` images.

            Args:
                *inputs: Batch of `(B, 28, 28, 1)` grayscale digit images.

            Returns:
                ztf.Tensor: Unnormalized class logits `(B, 10)`.
            """
            imgs = inputs[0]
            b_sz = imgs.shape[0]
            feat = ztf.nn.relu(
                ztf.conv(imgs, self.conv_w, strides=[1, 4, 4, 1], padding="VALID") + self.conv_b
            )
            flat = ztf.reshape(feat, (b_sz, 7 * 7 * 6))
            return ztf.matmul(flat, self.fc_w) + self.fc_b

    mnist_model = _MNISTConvClassifier()
    mnist_proven = trace_functionalized_module_to_proven_graph(
        TENSORFLOW_FRONTEND_CONTRACT,
        mnist_model,
        [IrTensorSpec(shape=(10, 28, 28, 1), dtype=IrDType("float32"))],
    )
    assert isinstance(mnist_proven, Ok)

    @ztf.function
    def _predict_logits(batch_x: ztf.Tensor) -> ztf.Tensor:
        """Compiled `@ztf.function` MNIST inference graph.

        Args:
            batch_x: Image batch `(10, 28, 28, 1)`.

        Returns:
            ztf.Tensor: Predicted logits `(10, 10)`.
        """
        return mnist_model(batch_x)

    assert isinstance(_predict_logits.get_concrete_function(x_mnist).proven_graph, ProvenGraph)

    y_onehot = ztf.one_hot(y_mnist, depth=10, dtype=ztf.float32)
    losses: list[float] = []
    lr = 0.5
    params = list(mnist_model.trainable_variables)
    for _ in range(25):
        with ztf.GradientTape() as tape:
            logits = mnist_model(x_mnist)
            probs = ztf.nn.softmax(logits, axis=-1)
            loss = -ztf.reduce_mean(ztf.reduce_sum(y_onehot * ztf.math.log(probs + 1e-6), axis=-1))
        losses.append(_scalar_float(loss))
        grads = tape.gradient(loss, params)
        assert isinstance(grads, list)
        for p_var, g_val in zip(params, grads, strict=True):
            if isinstance(g_val, ztf.Tensor):
                p_var.assign_sub(g_val * lr)

    assert losses[-1] < losses[0] * 0.35
    final_logits = _predict_logits(x_mnist)
    preds = ztf.argmax(final_logits, axis=-1, output_type=ztf.int32)
    correct = ztf.reduce_sum(ztf.cast(ztf.equal(preds, y_mnist), ztf.int32))
    assert int(_scalar_float(correct)) >= 9


def test_traced_tensordot_axes_tuple_and_outer_session() -> None:
    """Verify `ztf.tensordot` with explicit `(axes_a, axes_b)` tuple under AoT `TracerSession`."""
    a = ztf.ones((2, 3, 4))
    b = ztf.ones((4, 5, 3))

    @ztf.function
    def _td_fn(x: ztf.Tensor, y: ztf.Tensor) -> ztf.Tensor:
        """Contract axes `(1, 2)` of `x` with axes `(2, 0)` of `y`.

        Args:
            x: Tensor `(2, 3, 4)`.
            y: Tensor `(4, 5, 3)`.

        Returns:
            ztf.Tensor: Contracted tensor `(2, 5)`.
        """
        return ztf.tensordot(x, y, axes=([1, -1], [-1, 0]))

    cf = _td_fn.get_concrete_function(a, b)
    assert isinstance(cf.proven_graph, ProvenGraph)
    res = _td_fn(a, b)
    assert res.shape == (2, 5)
    ztf.debugging.assert_near(res, [[12.0] * 5, [12.0] * 5])

    with TracerSession() as outer_sess:
        inlined_out = _td_fn(a, b)
        assert inlined_out.shape == (2, 5)
        assert len(outer_sess.graph.nodes) > 0


def test_wave4c_residual_branch_coverage() -> None:
    """Exercise residual edge-case branches across Wave 4C modules for 100% branch coverage."""
    # 1. random.py: int shape, unseeded float64 uniform, unseeded normal
    assert ztf.random.uniform(4).shape == (4,)
    u64 = ztf.random.uniform((2,), dtype=ztf.float64)
    assert u64.shape == (2,) and u64.dtype == ztf.float64
    assert ztf.random.normal((2,)).shape == (2,)

    # 2. array_ops.py: conv edge cases (<2 args, rank-2 fallback, 1-element stride list, batch_dims=2)
    assert ztf.conv().shape == ()
    assert ztf.conv(ztf.ones((2, 2)), ztf.ones((2, 2))).shape == (2, 2)
    assert ztf.conv(ztf.ones((1, 4, 4, 2)), ztf.ones((2, 2, 2, 2)), strides=[1]).shape == (
        1,
        3,
        3,
        2,
    )
    assert ztf.conv(ztf.ones((2, 3, 4, 4, 2)), ztf.ones((2, 2, 2, 2)), batch_dims=2).shape == (
        2,
        3,
        3,
        3,
        2,
    )

    # 3. core_tensor.py: Reduce without keepdims, nested Tensor/CompilerTensor/NumpyConvertible list, traced sequence stack
    raw_arr = ztf.Tensor([1.0, 2.0]).numpy()
    red_res = _TfGraphEvalBackend.execute_op("ReduceSum", raw_arr)
    assert float(ztf.debugging._flatten_floats(as_operand(red_res))[0]) == pytest.approx(3.0)

    class _NpBox:
        """Minimal `NumpyConvertibleProtocol` test box returning a scalar."""

        def numpy(self) -> float:
            """Return scalar float payload.

            Returns:
                float: Constant `4.5`.
            """
            return 4.5

    class _NpArrBox:
        """Minimal `NumpyConvertibleProtocol` test box returning a 1-D array."""

        def numpy(self) -> float | int | bool | complex | list[float]:
            """Return 1-D array payload matching shape `(1,)`.

            Returns:
                float | int | bool | complex | list[float]: Underlying 1-D array.
            """
            return ztf.Tensor([5.5]).numpy()

    seq_t = ztf.Tensor([ztf.Tensor(1.5), _to_tensor(2.5), as_operand(_NpBox())])
    ztf.debugging.assert_near(seq_t, [1.5, 2.5, 4.5])
    arr_box_t = ztf.Tensor(as_operand(_NpArrBox()))
    ztf.debugging.assert_near(arr_box_t, [5.5])

    @ztf.function
    def _traced_list_stack_and_ones0d(v: ztf.Tensor) -> ztf.Tensor:
        """Stack symbolic tensors via `ztf.Tensor([...])` and add 0-D `ztf.ones(())` and `ztf.zeros((2,))`.

        Args:
            v: Scalar input tensor.

        Returns:
            ztf.Tensor: 1-D 2-element stacked tensor.
        """
        return ztf.Tensor([v, v + ztf.ones(())]) + ztf.zeros((2,))

    ztf.debugging.assert_near(_traced_list_stack_and_ones0d(ztf.Tensor(3.0)), [3.0, 4.0])

    # Multi-row constant indices in scatter_nd_update (exercises ArrayLikeProtocol index_nids folding)
    v_multi_scat = ztf.Variable([[1.0, 1.0], [2.0, 2.0], [3.0, 3.0]])

    @ztf.function
    def _multi_scat_fn(u: ztf.Tensor) -> ztf.Tensor:
        """Scatter 2 constant index rows `[[0], [2]]` into `v_multi_scat`.

        Args:
            u: Update matrix `(2, 2)`.

        Returns:
            ztf.Tensor: Updated `(3, 2)` variable snapshot.
        """
        v_multi_scat.scatter_nd_update([[0], [2]], u)
        return v_multi_scat.read_value()

    ztf.debugging.assert_near(
        _multi_scat_fn(ztf.Tensor([[9.0, 9.0], [8.0, 8.0]])),
        [[9.0, 9.0], [2.0, 2.0], [8.0, 8.0]],
    )

    # 4. spec_types.py: non-Module metaclass fallback, raw __new__ empty state, cyclic dict, 2-level diamond Module/KerasLayer
    meta_cls = type(ztf.Module)
    dyn_non_mod_cls = type.__new__(meta_cls, "_WeirdMetaReturn", (), {})
    weird_inst = meta_cls.__call__(dyn_non_mod_cls)
    assert isinstance(weird_inst, ztf.Module)

    raw_uninit_mod = ztf.Module.__new__(ztf.Module)
    assert raw_uninit_mod.variables == ()

    shared_kl = ztf.keras.layers.Dense(2)
    _ = shared_kl(ztf.ones((1, 2)))
    shared_kl._tracked_attrs["static_tag"] = "noop"

    class _DiamondLeaf(ztf.Module):
        """Leaf module holding a shared hybrid `Dense` layer."""

        def __init__(self, kl: ztf.keras.layers.Dense) -> None:
            """Initialize `_DiamondLeaf` with `kl`.

            Args:
                kl: Shared hybrid `Dense` layer.
            """
            super().__init__(name="diamond_leaf")
            self.kl = kl

    class _DiamondBranch(ztf.Module):
        """Intermediate branch module holding `_DiamondLeaf`."""

        def __init__(self, leaf: _DiamondLeaf, tag: str) -> None:
            """Initialize `_DiamondBranch` referencing `leaf`.

            Args:
                leaf: Shared `_DiamondLeaf` submodule.
                tag: Branch name suffix.
            """
            super().__init__(name=f"diamond_branch_{tag}")
            self.leaf = leaf

    class _DiamondRoot(ztf.Module):
        """Root module forming a 2-level diamond `root -> (left, right) -> leaf`."""

        def __init__(
            self,
            left: _DiamondBranch,
            right: _DiamondBranch,
            kl: ztf.keras.layers.Dense,
        ) -> None:
            """Initialize `_DiamondRoot` with two distinct branches sharing one leaf.

            Args:
                left: Left `_DiamondBranch`.
                right: Right `_DiamondBranch`.
                kl: Shared hybrid `Dense` layer.
            """
            super().__init__(name="diamond_root")
            self.left = left
            self.right = right
            self.kl_root = kl
            cyc_d: _CyclicMap = {}
            cyc_d["loop"] = cyc_d
            self.cyc_map = cyc_d
            wrappers = self._collect_keras_layer_variables(kl)
            self.direct_alias = wrappers[0]

    diamond_leaf = _DiamondLeaf(shared_kl)
    diamond_left = _DiamondBranch(diamond_leaf, "l")
    diamond_right = _DiamondBranch(diamond_leaf, "r")
    diamond_root = _DiamondRoot(diamond_left, diamond_right, shared_kl)
    assert len(diamond_root.submodules) == 3
    assert len(diamond_root._iter_all_keras_layers()) == 1
    assert len(diamond_root.variables) == 2

    # 5. contracts.py: 0-length generator state, KerasTensor output tree, nested inner empty dict/tuple,
    #    eager _pure_forward_keras, KerasLayer returning None, unbuilt hybrid child & Variable(None),
    #    and functional buffer Assign
    g_empty = ztf.random.Generator.from_seed(11)
    g_empty.state._rebind_tensor(_to_tensor(ztf.zeros((0,), dtype=ztf.int64)))
    assert isinstance(TF_RNG_DISCIPLINE.to_canonical_seed(g_empty), Ok)

    kt_sample = KerasTensor(shape=(2, 2), dtype="float32", data=_to_tensor(ztf.ones((2, 2))))
    assert isinstance(_output_to_tensor_tree(kt_sample), Ok)

    class _BufAssignAndUnbuiltModule(ztf.Module):
        """Module exercising functional `Variable.assign`, unbuilt hybrid layer, and `Variable(None)`."""

        def __init__(self) -> None:
            """Initialize buffer, unbuilt hybrid `Dense`, and `None`-initialized `Variable`s."""
            super().__init__(name="buf_assign_mod")
            self.buf = ztf.Variable([0.0, 0.0], trainable=False)
            self.unbuilt_kl = ztf.keras.layers.Dense(2)
            self.kl_built = shared_kl
            self.empty_train = ztf.Variable(None, trainable=True)
            self.empty_buf = ztf.Variable(None, trainable=False)

        def __call__(self, *inputs: ztf.Tensor) -> ztf.Tensor:
            """Update `self.buf` via `assign` and return `inputs[0] + self.buf`.

            Args:
                *inputs: Input tensor `(1, 2)`.

            Returns:
                ztf.Tensor: Shifted output.
            """
            self.buf.assign(inputs[0][0])
            return ztf.Tensor(self.kl_built(inputs[0])) + self.buf

    buf_mod = _BufAssignAndUnbuiltModule()
    fm_buf_res = functionalize_tf_module(buf_mod)
    assert isinstance(fm_buf_res, Ok)
    fm_buf = fm_buf_res.value
    assert isinstance(
        fm_buf.reconstruct({"outer": {"inner_empty": {}}}, fm_buf.non_trainable_buffers), Err
    )
    assert isinstance(fm_buf.reconstruct({"outer": ((),)}, fm_buf.non_trainable_buffers), Err)
    assert isinstance(
        fm_buf.pure_forward(
            fm_buf.trainable_params,
            fm_buf.non_trainable_buffers,
            (_to_tensor(ztf.ones((1, 2))),),
        ),
        Ok,
    )

    # Eager _pure_forward_keras and KerasLayer returning None
    fk_dense_res = functionalize_tf_module(shared_kl)
    assert isinstance(fk_dense_res, Ok)
    assert isinstance(
        fk_dense_res.value.pure_forward(
            fk_dense_res.value.trainable_params,
            fk_dense_res.value.non_trainable_buffers,
            (_to_tensor(ztf.ones((1, 2))),),
        ),
        Ok,
    )

    def _make_dynamic_kt(_x: KerasTensor) -> KerasTensor:
        """Return an unbacked symbolic `KerasTensor(shape=(None, 2))` so `KERAS_TENSOR_ISO` returns `Err`.

        Args:
            _x: Unused input tensor.

        Returns:
            KerasTensor: Dynamic-shape `KerasTensor` with `data=None`.
        """
        return KerasTensor(shape=(None, 2), dtype="float32", data=None)

    none_kl = ztf.keras.layers.Lambda(_make_dynamic_kt)
    none_kl.built = True
    fk_none_res = functionalize_tf_module(none_kl)
    assert isinstance(fk_none_res, Ok)
    assert isinstance(
        fk_none_res.value.pure_forward({}, {}, (_to_tensor(ztf.ones((1, 2))),)),
        Err,
    )

    # 6. control_flow_ops.py: _to_bool on tape-traced ProxyTensor, eager _select_cond_leaf,
    #    while_loop capturing intermediate parent node + returning outer node, and input stop_gradients
    t_watch = ztf.Tensor(2.0)
    with ztf.GradientTape() as bool_tape:
        bool_tape.watch(t_watch)
        cmp_traced = t_watch > 1.0
    assert _to_bool(cmp_traced) is True
    ztf.debugging.assert_near(
        _select_cond_leaf(_to_tensor(True), ztf.Tensor(5.0), ztf.Tensor(9.0)),
        5.0,
    )

    @ztf.function
    def _while_capturing_intermediate(lim_in: ztf.Tensor) -> ztf.Tensor:
        """Capture intermediate `lim_plus = lim_in + 1.0` inside `while_loop` and return it directly.

        Args:
            lim_in: Scalar bound tensor.

        Returns:
            ztf.Tensor: `lim_in + 1.0`.
        """
        lim_plus = lim_in + 1.0

        def _cap_cond(cur: ztf.Tensor) -> ztf.Tensor:
            """Check `cur < lim_plus`.

            Args:
                cur: Loop state tensor.

            Returns:
                ztf.Tensor: Boolean condition tensor.
            """
            return cur < lim_plus

        def _cap_body(_cur: ztf.Tensor) -> ztf.Tensor:
            """Return outer `lim_plus` directly.

            Args:
                _cur: Unused loop state tensor.

            Returns:
                ztf.Tensor: Captured outer `lim_plus`.
            """
            return lim_plus

        w_out = ztf.while_loop(_cap_cond, _cap_body, ztf.Tensor(0.0))
        return w_out if isinstance(w_out, ztf.Tensor) else lim_plus

    ztf.debugging.assert_near(_while_capturing_intermediate(ztf.Tensor(3.0)), 4.0)

    # Eager stop_gradients on an input x (sg_id in graph.inputs, not graph.nodes)
    eager_gx = ztf.Tensor([1.0, 2.0])
    eager_stopped = ztf.gradients(eager_gx * 3.0, [eager_gx], stop_gradients=[eager_gx])
    assert isinstance(eager_stopped, list)

    # 7. autodiff.py: _to_pytree_value custom object, _extract_seed_float_from_inputs edge cases,
    #    _normalize_folded_constants 0-D array, _compile_traced_graph Err, _build_structured_outputs mixed list,
    #    **kwargs @ztf.function, _ConcreteFunction.__call__ during tracing, NCHW conv autodiff, and nested GradientTape
    class _OpaqueObj:
        """Non-tensor opaque object returning `None` from `_to_pytree_value`."""

    assert _to_pytree_value(_OpaqueObj()) is None

    rng_g = LogicalGraph(name="rng_edge")
    rng_g.nodes["bad_const"] = LogicalNode(
        id="bad_const", op_type="Constant", attributes={"value": "not_a_num"}
    )
    assert (
        _extract_seed_float_from_inputs(
            LogicalNode(id="r0", op_type="RandomNormal", inputs=[]), rng_g
        )
        == 0.0
    )
    assert (
        _extract_seed_float_from_inputs(
            LogicalNode(id="r1", op_type="RandomNormal", inputs=["bad_const"]), rng_g
        )
        == 0.0
    )

    # Non-LogicalGraph entry in node.subgraphs for _iter_logical_subgraphs False branch
    sub_meta_g = LogicalGraph(name="sub_meta")
    sub_meta_g.nodes["n_sub"] = LogicalNode(
        id="n_sub", op_type="Identity", inputs=[], subgraphs={"tag": "meta_str"}
    )
    _canonicalize_traced_tf_graph(sub_meta_g)

    bogus_g = LogicalGraph(name="bogus")
    bogus_g.nodes["u"] = LogicalNode(
        id="u",
        op_type="UngroundedBogusOp",
        domain="bogus.domain",
        outputs=["u"],
        shape_metadata=(1,),
    )
    bogus_g.outputs = ["u"]
    with pytest.raises(ZeroTensorFlowError):
        _compile_traced_graph(bogus_g)

    mixed_struct = _build_structured_outputs([ztf.Tensor([1.0]), None])
    assert isinstance(mixed_struct, list) and len(mixed_struct) == 1

    @ztf.function
    def _var_kw_fn(**kw: ztf.Tensor) -> ztf.Tensor:
        """Accept `**kw` to exercise `VAR_KEYWORD` branch in `_filter_accepted_kwargs`.

        Args:
            **kw: Keyword tensor arguments.

        Returns:
            ztf.Tensor: Scaled `kw['val']`.
        """
        return kw["val"] * 2.0

    cf_kw = _var_kw_fn.get_concrete_function(val=ztf.Tensor([2.0, 3.0]))
    ztf.debugging.assert_near(cf_kw(val=ztf.Tensor([4.0, 5.0])), [8.0, 10.0])
    with TracerSession():
        inlined_cf = cf_kw(val=ztf.Tensor([1.0, 2.0]))
        assert inlined_cf.shape == (2,)

    # prepare_tf_graph_for_autodiff edge cases (unknown shape, 0-D ReduceSum, int axis ReduceSum, unknown Concat, 1-D Conv)
    edge_ad_g = LogicalGraph(name="edge_ad")
    edge_ad_g.nodes["r_empty"] = LogicalNode(
        id="r_empty", op_type="ReduceSum", inputs=["missing_in"], attributes={}
    )
    edge_ad_g.nodes["src_vec"] = LogicalNode(
        id="src_vec",
        op_type="Constant",
        domain="ai.onnx",
        attributes={"value": [1.0, 2.0]},
        shape_metadata=(2,),
    )
    edge_ad_g.nodes["r_int_ax"] = LogicalNode(
        id="r_int_ax",
        op_type="ReduceSum",
        inputs=["src_vec"],
        attributes={"axis": 0},
        shape_metadata=(),
    )
    edge_ad_g.nodes["cat_unk"] = LogicalNode(
        id="cat_unk", op_type="Concat", inputs=["missing_in"], attributes={"axis": 0}
    )
    edge_ad_g.nodes["conv_1d"] = LogicalNode(
        id="conv_1d",
        op_type="ConvGeneralDilated",
        inputs=["src_vec", "src_vec"],
        attributes={"config": "not_conv_cfg"},
        shape_metadata=(2,),
    )
    norm_edge_g = prepare_tf_graph_for_autodiff(edge_ad_g)
    assert "r_int_ax" in norm_edge_g.nodes

    # NCHW + non-HWIO ConvGeneralDilated under GradientTape (exercises NCHW Conv2D VJP lowering)
    x_nchw_v = ztf.Variable(ztf.ones((1, 2, 3, 3)))
    w_oihw_v = ztf.Variable(ztf.ones((2, 2, 2, 2)))
    nchw_cfg = ConvConfig(
        window_strides=(1, 1),
        padding="VALID",
        rhs_dilation=(1, 1),
        dimension_numbers=((0, 1, 2, 3), (0, 1, 2, 3), (0, 1, 2, 3)),
        feature_group_count=1,
    )
    with ztf.GradientTape() as nchw_tape:
        y_nchw = _wrap_tensor(
            as_operand(conv_general_dilated(_to_tensor(x_nchw_v), _to_tensor(w_oihw_v), nchw_cfg))
        )
        loss_nchw = ztf.reduce_sum(y_nchw)
    nchw_grads = nchw_tape.gradient(loss_nchw, [x_nchw_v, w_oihw_v])
    assert isinstance(nchw_grads, list) and len(nchw_grads) == 2
    gx_nchw, gw_nchw = nchw_grads[0], nchw_grads[1]
    assert isinstance(gx_nchw, ztf.Tensor) and gx_nchw.shape == (1, 2, 3, 3)
    assert isinstance(gw_nchw, ztf.Tensor) and gw_nchw.shape == (2, 2, 2, 2)

    # Nested second-order GradientTape (d^2(w * x^3)/dx^2 = 6 * w * x) + tape inside TracerSession
    w_quad = ztf.Variable(2.0)
    x_quad = ztf.Tensor(3.0)
    with TracerSession():
        x_sym = _wrap_tensor(_to_tensor(ztf.Tensor(2.0)))
        with ztf.GradientTape() as outer_tape:
            outer_tape.watch(x_quad)
            outer_tape.watch(x_sym)
            with ztf.GradientTape() as inner_tape:
                inner_tape.watch(x_quad)
                y_cubic = w_quad * x_quad * x_quad * x_quad
            dy_dx = inner_tape.gradient(y_cubic, x_quad)
            assert isinstance(dy_dx, ztf.Tensor)
        d2y_dx2 = outer_tape.gradient(dy_dx, x_quad)
    assert isinstance(d2y_dx2, ztf.Tensor)
    ztf.debugging.assert_near(d2y_dx2, 36.0)
