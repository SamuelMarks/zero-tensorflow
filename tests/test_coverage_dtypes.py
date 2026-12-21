"""Unit tests for `test_coverage_dtypes`."""

from __future__ import annotations

import contextlib

from zero_tensorflow import DeviceSpec, Tensor, TensorShape, TensorSpec, _to_tensor, _TracingContext

from ml_switcheroo_compiler.tracing import ProxyTensor
from ml_switcheroo_ir import LogicalNode
from ml_switcheroo_types import (
    Device as Tier0Device,
)
from ml_switcheroo_types import (
    DeviceType as Tier0DeviceType,
)
from ml_switcheroo_types import (
    DType as Tier0DType,
)
from ml_switcheroo_types import (
    TensorShape as Tier0TensorShape,
)
from ml_switcheroo_types import (
    TensorSpec as Tier0TensorSpec,
)


def test_tensor_dtypes() -> None:
    """Execute `test_tensor_dtypes`."""
    Tensor(1.0, dtype="float64")
    Tensor(1.0, dtype="float32")
    Tensor(1, dtype="int64")
    Tensor(1, dtype="int32")
    Tensor(True, dtype="bool")
    Tensor(1.0, dtype="float32")
    Tensor(1, dtype="int8")
    Tensor("test string")

    pt = ProxyTensor("test", (), "float32")
    _to_tensor(pt)
    pt_no_dtype = ProxyTensor("test", ())
    _to_tensor(pt_no_dtype)
    pt_invalid_dtype = ProxyTensor("test", (), "invalid_dtype_string")
    _to_tensor(pt_invalid_dtype)
    _to_tensor(Tensor(1, dtype="uint64"))


def test_bool_errors() -> None:
    """Execute `test_bool_errors`."""
    t_multi = Tensor([1, 2])
    with contextlib.suppress(ValueError):
        bool(t_multi)

    t_traced = Tensor(1.0, _traced_node=LogicalNode(id="test_id", op_type="Custom"))
    with contextlib.suppress(TypeError):
        bool(t_traced)


def test_tracing_context() -> None:
    """Execute `test_tracing_context`."""
    _ = _TracingContext()
    _TracingContext.enter()
    _TracingContext.exit()
    _TracingContext.get()


def test_tier0_shape_spec_and_device_projections() -> None:
    """Verify Tier-0 `TensorShape`, `TensorSpec`, and `DeviceSpec` delegation and projections."""
    known_shape = TensorShape([2, None, 4])
    assert known_shape.to_tier0_shape() == Tier0TensorShape((2, -1, 4))
    unknown_shape = TensorShape(None)
    assert unknown_shape.to_tier0_shape() == Tier0TensorShape((-1,))

    spec = TensorSpec(shape=[2, None], dtype="bfloat16")
    assert spec.to_tier0_spec() == Tier0TensorSpec(
        shape=Tier0TensorShape((2, -1)),
        dtype=Tier0DType.BFloat16,
    )

    d_cpu = DeviceSpec.from_string("/CPU:0")
    assert (d_cpu.device_type, d_cpu.device_index) == ("CPU", 0)
    assert d_cpu.to_tier0_device() == Tier0Device(device_type=Tier0DeviceType.CPU, index=0)

    d_gpu = DeviceSpec.from_string("/GPU:0")
    assert (d_gpu.device_type, d_gpu.device_index) == ("GPU", 0)

    d_cpu_lower = DeviceSpec.from_string("cpu:0")
    assert (d_cpu_lower.device_type, d_cpu_lower.device_index) == ("CPU", 0)

    d_cuda = DeviceSpec.from_string("cuda:0")
    assert (d_cuda.device_type, d_cuda.device_index) == ("GPU", 0)

    d_short_no_idx = DeviceSpec.from_string("cpu")
    assert (d_short_no_idx.device_type, d_short_no_idx.device_index) == ("CPU", None)

    d_dev_cuda = DeviceSpec.from_string("/device:CUDA:1")
    assert (d_dev_cuda.device_type, d_dev_cuda.device_index) == ("GPU", 1)

    d_dev_no_idx = DeviceSpec.from_string("/device:CPU")
    assert (d_dev_no_idx.device_type, d_dev_no_idx.device_index) == ("CPU", None)

    d_custom_idx = DeviceSpec.from_string("/device:CUSTOMDEV:2")
    assert (d_custom_idx.device_type, d_custom_idx.device_index) == ("CUSTOMDEV", 2)
    assert d_custom_idx.to_tier0_device() == Tier0Device(device_type=Tier0DeviceType.CPU, index=0)

    d_custom_no_idx = DeviceSpec.from_string("/device:CUSTOMDEV")
    assert (d_custom_no_idx.device_type, d_custom_no_idx.device_index) == ("CUSTOMDEV", None)

    d_unknown_short = DeviceSpec.from_string("unrecognized_token")
    assert d_unknown_short.device_type is None
    assert d_unknown_short.to_tier0_device() == Tier0Device(
        device_type=Tier0DeviceType.CPU, index=0
    )
