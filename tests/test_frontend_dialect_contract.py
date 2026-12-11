"""Algebraic law and failure-branch tests for `zero_tensorflow.contracts`."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import zero_tensorflow as tf
from zero_tensorflow._typing import TensorOperand
from zero_tensorflow.contracts import (
    GENERATOR_EQ,
    TENSORFLOW_FRONTEND_CONTRACT,
    TF_KERAS_TENSOR_ISO,
    TF_RNG_DISCIPLINE,
    TF_TENSOR_ISO,
    _extract_generator_pair,
    _output_to_tensor_tree,
    functionalize_tf_module,
    verify_tensorflow_frontend_contract,
    verify_tf_keras_tensor_iso,
)

from ml_switcheroo_ir.typeclasses import Err, Ok, Valid
from zero_keras.ops.core import as_eager_tensor
from zero_keras.tensors import KerasTensor


class _UncallableModule(tf.Module):
    """Non-callable `tf.Module` test fixture without `__call__`."""


class _MultiOutModule(tf.Module):
    """Callable `tf.Module` returning nested sequence or mapping outputs."""

    def __init__(self, mode: str) -> None:
        """Initialize `_MultiOutModule` with trainable and non-trainable variables.

        Args:
            mode: Output structure selector (`'seq'`, `'map'`, `'bad_seq'`, `'bad_map'`, `'none'`, `'scalar'`).
        """
        super().__init__(name="multi_out")
        self.mode = mode
        self.w = tf.Variable([2.0], trainable=True)
        self.b = tf.Variable([1.0], trainable=False)

    def __call__(
        self, *inputs: tf.Tensor
    ) -> tf.Tensor | Sequence[tf.Tensor] | Mapping[str, tf.Tensor]:
        """Compute forward output matching `self.mode`.

        Args:
            *inputs: Positional input tensors.

        Returns:
            tf.Tensor | Sequence[tf.Tensor] | Mapping[str, tf.Tensor]: Structured output.
        """
        x = inputs[0] * self.w + self.b
        if self.mode == "seq":
            return (x, x + 1.0)
        if self.mode == "map":
            return {"primary": x}
        if self.mode == "bad_seq":
            return (tf.Tensor(),)
        if self.mode == "bad_map":
            return {"broken": tf.Tensor()}
        return x


def test_tensorflow_frontend_contract_and_keras_tensor_iso_laws() -> None:
    """Verify `TENSORFLOW_FRONTEND_CONTRACT` and `TF_KERAS_TENSOR_ISO` pass all algebraic laws."""
    assert TENSORFLOW_FRONTEND_CONTRACT.dialect_name == "tensorflow"
    assert verify_tensorflow_frontend_contract() == Valid(None)
    assert verify_tf_keras_tensor_iso() == Valid(None)


def test_contracts_error_branches_and_edge_cases() -> None:
    """Cover every `Err` branch across tensor isos, RNG discipline, and `functionalize_tf_module`."""
    # Uninitialized Tensor and symbolic KerasTensor without data
    uninit_tf = tf.Tensor()
    assert isinstance(TF_TENSOR_ISO.to_target(uninit_tf), Err)
    assert isinstance(TF_KERAS_TENSOR_ISO.to_target(uninit_tf), Err)

    sym_kt = KerasTensor(shape=(None, 3), dtype="float32", data=None)
    assert isinstance(TF_KERAS_TENSOR_ISO.from_target(sym_kt), Err)

    # RNG discipline branches: scalar state fallback, non-positive split, 1-element & empty canonical seeds
    g1 = tf.random.Generator.from_seed(7)
    g2 = tf.random.Generator.from_seed(7)
    assert GENERATOR_EQ.eq(g1, g2) is True

    g_scalar = tf.random.Generator(seed=13)
    g_scalar._state_var = tf.Variable(13)
    assert _extract_generator_pair(g_scalar) == (13, 0)

    assert isinstance(TF_RNG_DISCIPLINE.split_key(g1, 0), Err)
    split_ok = TF_RNG_DISCIPLINE.split_key(g1, 3)
    assert isinstance(split_ok, Ok) and len(split_ok.value) == 3

    empty_seed = as_eager_tensor([], dtype="int32")
    assert isinstance(TF_RNG_DISCIPLINE.from_canonical_seed(empty_seed), Err)
    single_seed = as_eager_tensor([99], dtype="int32")
    dec_single = TF_RNG_DISCIPLINE.from_canonical_seed(single_seed)
    assert isinstance(dec_single, Ok) and _extract_generator_pair(dec_single.value) == (99, 0)

    # _output_to_tensor_tree helper branches
    raw_c = as_eager_tensor([1.0, 2.0], dtype="float32")
    assert isinstance(_output_to_tensor_tree(raw_c), Ok)
    assert isinstance(_output_to_tensor_tree(None), Err)
    scalar_operand: TensorOperand = 5.0
    assert isinstance(_output_to_tensor_tree(scalar_operand), Ok)

    # functionalize_tf_module branches
    assert isinstance(functionalize_tf_module(_UncallableModule(name="uncallable")), Err)

    seq_mod = _MultiOutModule("seq")
    fn_seq = functionalize_tf_module(seq_mod)
    assert isinstance(fn_seq, Ok)
    bundle = fn_seq.value
    in_c = as_eager_tensor([3.0], dtype="float32")

    assert isinstance(bundle.reconstruct(in_c, bundle.non_trainable_buffers), Err)
    assert isinstance(bundle.reconstruct({}, bundle.non_trainable_buffers), Err)
    assert isinstance(bundle.reconstruct(bundle.trainable_params, {}), Err)
    assert isinstance(bundle.reconstruct({"wrong_key": in_c}, bundle.non_trainable_buffers), Err)
    assert isinstance(bundle.reconstruct(bundle.trainable_params, {"wrong_buf": in_c}), Err)
    assert isinstance(bundle.pure_forward(in_c, bundle.non_trainable_buffers, (in_c,)), Err)

    seq_fwd = bundle.pure_forward(bundle.trainable_params, bundle.non_trainable_buffers, (in_c,))
    assert isinstance(seq_fwd, Ok)

    map_bundle = functionalize_tf_module(_MultiOutModule("map"))
    assert isinstance(map_bundle, Ok)
    assert isinstance(
        map_bundle.value.pure_forward(
            map_bundle.value.trainable_params,
            map_bundle.value.non_trainable_buffers,
            (in_c,),
        ),
        Ok,
    )

    for broken_mode in ("bad_seq", "bad_map"):
        b_res = functionalize_tf_module(_MultiOutModule(broken_mode))
        assert isinstance(b_res, Ok)
        assert isinstance(
            b_res.value.pure_forward(
                b_res.value.trainable_params,
                b_res.value.non_trainable_buffers,
                (in_c,),
            ),
            Err,
        )
