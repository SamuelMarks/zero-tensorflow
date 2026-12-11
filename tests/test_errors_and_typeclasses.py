"""Unit and algebraic-law tests for `errors_adt`, `typeclasses`, and `_typing` boundary parsers."""

from __future__ import annotations

import zero_tensorflow as tf
from zero_tensorflow import _typing
from zero_tensorflow.errors_adt import (
    ZERO_TF_ERROR_EQ,
    ZERO_TF_ERROR_PRETTY,
    AutodiffTapeFault,
    AxisBoundsFault,
    CheckpointFault,
    CompilerUpstreamFault,
    ConfigurationFault,
    ControlFlowFault,
    DatasetPipelineFault,
    DTypeResolutionFault,
    GraphTopologyFault,
    IndexBoundsFault,
    KerasUpstreamFault,
    LookupKeyFault,
    SerializationFault,
    ShapeUnificationFault,
    ZeroTensorFlowDomainError,
    ZeroTensorFlowError,
    ZeroTensorFlowIndexError,
    ZeroTensorFlowKeyError,
    ZeroTensorFlowRuntimeError,
    ZeroTensorFlowTypeError,
    ZeroTensorFlowValueError,
    fault_to_exception,
    format_zero_tf_domain_error,
    raise_on_fault,
    raise_on_invalid,
)
from zero_tensorflow.typeclasses import (
    DEVICE_SPEC_EQ,
    DTYPE_EQ,
    INDEXED_SLICES_EQ,
    RAGGED_TENSOR_EQ,
    SPARSE_TENSOR_EQ,
    TENSOR_TUPLE_MONOID,
    TF_DEVICE_CODEC,
    TF_DEVICE_WIRE_CODEC,
    TF_DTYPE_CODEC,
    TF_DTYPE_WIRE_CODEC,
    TF_TENSOR_EQ,
    TF_TENSOR_SHAPE_EQ,
    TF_TENSOR_SHAPE_MONOID,
    TF_TENSOR_SHAPE_ORD,
    TF_VARIABLE_EQ,
    decode_numeric_list,
    decode_req_str,
    parse_tf_device_wire,
    parse_tf_dtype_wire,
)

import pytest
from ml_switcheroo_compiler.core.device import Device, DeviceType
from ml_switcheroo_compiler.core.dtype import DType as MscDType
from ml_switcheroo_compiler.core.errors import InvariantViolationFault
from ml_switcheroo_ir.typeclasses import (
    CodecError,
    Err,
    Invalid,
    NonEmpty,
    Ok,
    Ordering,
    Valid,
)
from zero_keras.errors import ConfigurationFault as KerasConfigFault


def test_domain_error_adt_variants_and_exception_bridging() -> None:
    """Verify every `ZeroTensorFlowDomainError` variant, `Eq`/`Pretty`, and exception bridging."""
    variants: tuple[ZeroTensorFlowDomainError, ...] = (
        ShapeUnificationFault("matmul", "(2, 3)", (2, 4), "inner dims differ"),
        DTypeResolutionFault("fp99", "unsupported width"),
        AxisBoundsFault(axis=3, rank=2, operation="reduce_sum"),
        IndexBoundsFault(index=5, limit=3, operation="gather"),
        GraphTopologyFault(node_desc="op_1", reason="missing input"),
        AutodiffTapeFault(operation="gradient", reason="disconnected graph"),
        ControlFlowFault(construct="tf.cond", reason="branch mismatch"),
        SerializationFault(
            codec_error=CodecError(
                path=("layer", "units"),
                expected="int",
                actual_description="str",
                message="must be int",
            ),
            target_type="SavedModel",
        ),
        SerializationFault(
            codec_error=CodecError(
                path=(),
                expected="dict",
                actual_description="list",
                message="root must be mapping",
            ),
            target_type="RootPayload",
        ),
        DatasetPipelineFault(stage="TFRecord", reason="truncated frame"),
        CheckpointFault(prefix="/tmp/ckpt", reason="corrupt index"),
        ConfigurationFault(component="conv2d", parameter="padding", reason="must be VALID/SAME"),
        LookupKeyFault(namespace="StaticHashTable", key="missing_k"),
        KerasUpstreamFault(
            keras_error=KerasConfigFault(
                component="Dense",
                parameter="units",
                reason="must be positive",
            )
        ),
        CompilerUpstreamFault(
            compiler_error=InvariantViolationFault(
                subsystem="ir",
                invariant="non_empty",
                context="empty nodes",
            )
        ),
    )

    for idx, err in enumerate(variants):
        rendered = ZERO_TF_ERROR_PRETTY.render(err)
        assert rendered == format_zero_tf_domain_error(err)
        assert len(rendered) > 5
        assert ZERO_TF_ERROR_EQ.eq(err, err) is True
        other = variants[(idx + 1) % len(variants)]
        assert ZERO_TF_ERROR_EQ.eq(err, other) is False

    custom_exc = ZeroTensorFlowError(variants[0], message_override="custom override")
    assert str(custom_exc) == "custom override"
    assert custom_exc.fault == variants[0]

    assert isinstance(fault_to_exception(LookupKeyFault("ns", "k")), ZeroTensorFlowKeyError)
    assert isinstance(fault_to_exception(IndexBoundsFault(4, 2, "take")), ZeroTensorFlowIndexError)
    assert isinstance(fault_to_exception(DTypeResolutionFault("x", "bad")), ZeroTensorFlowTypeError)
    assert isinstance(
        fault_to_exception(GraphTopologyFault("n", "cycle")), ZeroTensorFlowRuntimeError
    )
    assert isinstance(
        fault_to_exception(ShapeUnificationFault("add", "(2,)", (3,), "mismatch")),
        ZeroTensorFlowValueError,
    )

    # Verify tf.errors.OpError subclasses ZeroTensorFlowError
    op_err = tf.errors.InvalidArgumentError(None, None, "bad arg")
    assert isinstance(op_err, ZeroTensorFlowError)

    assert raise_on_fault(Ok(42)) == 42
    with pytest.raises(ZeroTensorFlowKeyError):
        raise_on_fault(Err(LookupKeyFault("table", "k0")))

    assert raise_on_invalid(Valid("ok_val")) == "ok_val"
    with pytest.raises(ZeroTensorFlowValueError):
        raise_on_invalid(Invalid(NonEmpty(head=AxisBoundsFault(2, 1, "squeeze"), tail=())))


def test_typeclasses_eq_ord_monoid_and_codecs() -> None:
    """Verify `Eq`, `Ord`, `Monoid`, and `Codec` algebraic laws and failure branches."""
    s_empty = TF_TENSOR_SHAPE_MONOID.empty()
    s_a = tf.TensorShape([2, 3])
    s_b = tf.TensorShape([4, None])
    s_c = tf.TensorShape([5])
    s_unk1 = tf.TensorShape(None)
    s_unk2 = tf.TensorShape(None)

    # Monoid identity and associativity laws
    assert TF_TENSOR_SHAPE_EQ.eq(TF_TENSOR_SHAPE_MONOID.semigroup.combine(s_empty, s_a), s_a)
    assert TF_TENSOR_SHAPE_EQ.eq(TF_TENSOR_SHAPE_MONOID.semigroup.combine(s_a, s_empty), s_a)
    lhs_assoc = TF_TENSOR_SHAPE_MONOID.semigroup.combine(
        TF_TENSOR_SHAPE_MONOID.semigroup.combine(s_a, s_b),
        s_c,
    )
    rhs_assoc = TF_TENSOR_SHAPE_MONOID.semigroup.combine(
        s_a,
        TF_TENSOR_SHAPE_MONOID.semigroup.combine(s_b, s_c),
    )
    assert TF_TENSOR_SHAPE_EQ.eq(lhs_assoc, rhs_assoc)

    # Unknown-rank TensorShape Eq and Ord branches
    assert TF_TENSOR_SHAPE_EQ.eq(s_unk1, s_unk2) is True
    assert TF_TENSOR_SHAPE_EQ.eq(s_unk1, s_a) is False
    assert TF_TENSOR_SHAPE_ORD.compare(s_unk1, s_unk2) == Ordering.EQ
    assert TF_TENSOR_SHAPE_ORD.compare(s_unk1, s_a) == Ordering.LT
    assert TF_TENSOR_SHAPE_ORD.compare(s_a, s_unk1) == Ordering.GT
    assert TF_TENSOR_SHAPE_ORD.compare(s_c, s_a) == Ordering.LT

    # DType, DeviceSpec, Tensor, Variable, SparseTensor, RaggedTensor, IndexedSlices Eq
    assert DTYPE_EQ.eq(tf.float32, tf.float32) is True
    assert DTYPE_EQ.eq(tf.float32, tf.int32) is False

    dev_cpu = tf.DeviceSpec(device_type="CPU", device_index=0)
    dev_gpu = tf.DeviceSpec(device_type="GPU", device_index=1)
    assert DEVICE_SPEC_EQ.eq(dev_cpu, tf.DeviceSpec(device_type="CPU")) is True
    assert DEVICE_SPEC_EQ.eq(dev_cpu, dev_gpu) is False

    t_uninit1 = tf.Tensor()
    t_uninit2 = tf.Tensor()
    t_f32 = tf.Tensor([1.0, 2.0], dtype=tf.float32)
    t_i32 = tf.Tensor([1, 2], dtype=tf.int32)
    assert TF_TENSOR_EQ.eq(t_uninit1, t_uninit2) is True
    assert TF_TENSOR_EQ.eq(t_uninit1, t_f32) is False
    assert TF_TENSOR_EQ.eq(t_f32, t_i32) is False
    assert TF_TENSOR_EQ.eq(t_f32, tf.Tensor([1.0, 2.0], dtype=tf.float32)) is True

    v_train = tf.Variable([1.0, 2.0], trainable=True)
    v_frozen = tf.Variable([1.0, 2.0], trainable=False)
    assert TF_VARIABLE_EQ.eq(v_train, tf.Variable([1.0, 2.0], trainable=True)) is True
    assert TF_VARIABLE_EQ.eq(v_train, v_frozen) is False

    sp1 = tf.SparseTensor(indices=[[0, 1]], values=[3.0], dense_shape=[2, 2])
    sp2 = tf.SparseTensor(indices=[[0, 1]], values=[4.0], dense_shape=[2, 2])
    assert SPARSE_TENSOR_EQ.eq(sp1, sp1) is True
    assert SPARSE_TENSOR_EQ.eq(sp1, sp2) is False

    rt1 = tf.ragged.constant([[1, 2], [3]])
    rt2 = tf.ragged.constant([[1], [2, 3]])
    assert RAGGED_TENSOR_EQ.eq(rt1, rt1) is True
    assert RAGGED_TENSOR_EQ.eq(rt1, rt2) is False

    is_no_shape1 = tf.IndexedSlices(values=tf.Tensor([1.0]), indices=tf.Tensor([0]))
    is_no_shape2 = tf.IndexedSlices(values=tf.Tensor([1.0]), indices=tf.Tensor([0]))
    is_with_shape = tf.IndexedSlices(
        values=tf.Tensor([1.0]),
        indices=tf.Tensor([0]),
        dense_shape=tf.Tensor([3]),
    )
    is_diff_val = tf.IndexedSlices(values=tf.Tensor([9.0]), indices=tf.Tensor([0]))
    assert INDEXED_SLICES_EQ.eq(is_no_shape1, is_no_shape2) is True
    assert INDEXED_SLICES_EQ.eq(is_no_shape1, is_with_shape) is False
    assert INDEXED_SLICES_EQ.eq(is_with_shape, is_with_shape) is True
    assert INDEXED_SLICES_EQ.eq(is_no_shape1, is_diff_val) is False

    tup_empty = TENSOR_TUPLE_MONOID.empty()
    assert tup_empty == ()
    assert len(TENSOR_TUPLE_MONOID.semigroup.combine((t_f32,), (t_i32,))) == 2

    # DType & Device codecs (both compiler and wire)
    for tf_dt in (tf.float32, tf.int64, tf.bool):
        enc_dt = TF_DTYPE_CODEC.encode(tf_dt)
        dec_dt = TF_DTYPE_CODEC.decode(enc_dt)
        assert isinstance(dec_dt, Ok) and DTYPE_EQ.eq(dec_dt.value, tf_dt)
        wire_dt = TF_DTYPE_WIRE_CODEC.encode(tf_dt)
        dec_wire_dt = TF_DTYPE_WIRE_CODEC.decode(wire_dt)
        assert isinstance(dec_wire_dt, Ok) and DTYPE_EQ.eq(dec_wire_dt.value, tf_dt)

    assert isinstance(TF_DTYPE_CODEC.decode(MscDType.fp8_e4m3fn), Err)
    assert isinstance(parse_tf_dtype_wire("not_a_dtype"), Err)

    for dev_spec in (
        tf.DeviceSpec(device_type="CPU", device_index=0),
        tf.DeviceSpec(device_type="GPU", device_index=1),
        tf.DeviceSpec(device_type="WEBGPU", device_index=0),
    ):
        c_dev = TF_DEVICE_CODEC.encode(dev_spec)
        rt_dev = TF_DEVICE_CODEC.decode(c_dev)
        assert isinstance(rt_dev, Ok) and DEVICE_SPEC_EQ.eq(rt_dev.value, dev_spec)
        w_str = TF_DEVICE_WIRE_CODEC.encode(dev_spec)
        w_rt = TF_DEVICE_WIRE_CODEC.decode(w_str)
        assert isinstance(w_rt, Ok) and DEVICE_SPEC_EQ.eq(w_rt.value, dev_spec)

    assert TF_DEVICE_CODEC.encode(tf.DeviceSpec(device_type="CUDA", device_index=2)) == Device(
        DeviceType.GPU, 2
    )
    no_idx_dev = parse_tf_device_wire("/device:TPU")
    assert isinstance(no_idx_dev, Ok) and no_idx_dev.value.device_index == 0
    assert isinstance(parse_tf_device_wire("   "), Err)
    assert isinstance(parse_tf_device_wire("/job:worker"), Err)

    # Config payload decoders
    assert decode_req_str({"name": "dense_1"}, "name") == Ok("dense_1")
    assert isinstance(decode_req_str({}, "name"), Err)
    assert isinstance(decode_req_str({"name": 123}, "name"), Err)

    assert decode_numeric_list({"w": [1, 2.5]}, "w") == Ok([1.0, 2.5])
    assert isinstance(decode_numeric_list({}, "w"), Err)
    assert isinstance(decode_numeric_list({"w": "not_seq"}, "w"), Err)
    assert isinstance(decode_numeric_list({"w": [1.0, True]}, "w"), Err)


def test_total_boundary_parsers_in_typing() -> None:
    """Verify `parse_scalar_result`, `parse_shape_result`, `parse_int_shape_result`, and `parse_axes_result`."""
    assert _typing.parse_scalar_result(3.5) == Ok(3.5)
    assert isinstance(_typing.parse_scalar_result([1, 2]), Err)

    assert _typing.parse_shape_result(None) == Ok(())
    assert _typing.parse_shape_result(4) == Ok((4,))
    assert isinstance(_typing.parse_shape_result(-2), Err)
    assert _typing.parse_shape_result([2, None, 3]) == Ok((2, None, 3))
    assert isinstance(_typing.parse_shape_result([2, -1]), Err)
    assert isinstance(_typing.parse_shape_result([2, "bad"]), Err)
    assert isinstance(_typing.parse_shape_result("not_shape"), Err)

    assert _typing.parse_int_shape_result([2, 3]) == Ok((2, 3))
    assert isinstance(_typing.parse_int_shape_result([2, None]), Err)
    assert isinstance(_typing.parse_int_shape_result(-1), Err)

    assert _typing.parse_axes_result(None) == Ok(None)
    assert _typing.parse_axes_result(1) == Ok((1,))
    assert _typing.parse_axes_result([0, -1], rank=3) == Ok((0, 2))
    assert isinstance(_typing.parse_axes_result([0, "bad"]), Err)
    assert isinstance(_typing.parse_axes_result("bad_axis"), Err)
    assert isinstance(_typing.parse_axes_result(4, rank=3), Err)
