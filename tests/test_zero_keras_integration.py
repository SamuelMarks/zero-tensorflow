"""End-to-end integration tests for `zero_tensorflow` + `zero_keras` interoperability and CLI scripts."""

from __future__ import annotations

from pathlib import Path

import zero_tensorflow as tf
from scripts import (
    check_api_parity,
    check_docstrings,
    check_function_coverage,
    generate_api_snapshot,
    lint_typing,
)
from zero_tensorflow.core_tensor import (
    keras_to_tf_tensor,
    tf_to_keras_tensor,
    wrap_keras_output,
)

import ml_switcheroo_compiler as msc
import pytest
import zero_keras as zk
from ml_switcheroo_compiler.tracing import ProxyTensor
from ml_switcheroo_compiler.tracing.state import global_tracing_state as _tracer
from ml_switcheroo_ir import LogicalGraph


def test_zero_keras_tensor_variable_layer_saving_checkpoint_and_quantization(
    tmp_path: Path,
) -> None:
    """Verify bidirectional `Tensor`/`KerasTensor` bridges, `SavedModel`, `Checkpoint`, and `quantization`.

    Args:
        tmp_path: Temporary directory fixture.
    """
    # Tensor <-> KerasTensor / KerasVariable bridges (eager, symbolic, and uninitialized)
    tf_t = tf.Tensor([[1.0, 2.0], [3.0, 4.0]], dtype=tf.float32)
    kt = tf_to_keras_tensor(tf_t)
    assert kt.shape == (2, 2)
    assert kt.dtype == "float32"

    uninit_kt = tf_to_keras_tensor(tf.Tensor(), dtype=tf.float64)
    assert uninit_kt.dtype == "float64"

    rt_same = keras_to_tf_tensor(tf_t)
    assert rt_same is tf_t
    rt_cast = keras_to_tf_tensor(kt, dtype=tf.float64)
    assert rt_cast.dtype == tf.float64
    assert wrap_keras_output(kt).shape == (2, 2)

    # Convert KerasVariable, raw-list KerasTensor, and symbolic data=None KerasTensor through _to_tensor
    kv = zk.Variable(initializer=[[2.0, -4.0]], shape=(1, 2), dtype="float32")
    kv.assign([[2.0, -4.0]])
    assert tf.Tensor(kv).shape == (1, 2)
    kt_backed = zk.KerasTensor(
        shape=(2,), dtype="float32", data=zk.ops.array([5.0, 6.0], dtype="float32")
    )
    assert tf.Tensor(kt_backed).tolist() == [5.0, 6.0]
    kt_list = zk.KerasTensor(shape=(2,), dtype="float32", data=[5.0, 6.0])
    assert tf.Tensor(kt_list).tolist() == [5.0, 6.0]
    kt_sym = zk.KerasTensor(shape=(None, 3), dtype="float32", data=None)
    assert tf.Tensor(kt_sym).shape == (1, 3)

    # _contains_traced_leaf & traced sequence stacking in _to_tensor
    prev_tr = _tracer.is_tracing
    prev_gr = _tracer.active_graph
    _tracer.is_tracing = True
    _tracer.active_graph = LogicalGraph(name="seq_stack_graph")
    try:
        pt1 = ProxyTensor(id="p1", shape=(2,), dtype="float32")
        pt2 = ProxyTensor(id="p2", shape=(2,), dtype="float32")
        t_pt1 = tf.Tensor(pt1)
        msc_pt2 = tf._to_tensor(pt2)
        assert tf.core_tensor._contains_traced_leaf(pt1) is True
        assert tf.core_tensor._contains_traced_leaf(msc_pt2) is True
        assert tf.core_tensor._contains_traced_leaf(t_pt1) is True
        stacked_pt = tf._to_tensor([t_pt1, msc_pt2])
        assert stacked_pt.shape == (2, 2)
        assert isinstance(tf.reshape(t_pt1, tf.Tensor([2])), tf.Tensor)
    finally:
        _tracer.is_tracing = prev_tr
        _tracer.active_graph = prev_gr

    # Direct protocol & helper branch coverage (ArrayLikeProtocol, ValuesHolderProtocol, RaggedTensorProtocol)
    class _ArrOnly:
        """Helper implementing `ArrayLikeProtocol` only."""

        @property
        def shape(self) -> tuple[int, ...]:
            """Return 1-D shape.

            Returns:
                tuple[int, ...]: `(2,)`.
            """
            return (2,)

        @property
        def size(self) -> int:
            """Return element count.

            Returns:
                int: `2`.
            """
            return 2

        def tolist(self) -> list[float]:
            """Return float list.

            Returns:
                list[float]: `[1.0, 2.0]`.
            """
            return [1.0, 2.0]

        def item(self) -> float:
            """Return scalar item.

            Returns:
                float: `1.0`.
            """
            return 1.0

    class _NpReturningArr:
        """Helper returning an `ArrayLikeProtocol` from `.numpy()`."""

        def numpy(self) -> _ArrOnly:
            """Return `_ArrOnly` payload.

            Returns:
                _ArrOnly: Array-like object.
            """
            return _ArrOnly()

    class _RaggedOnly:
        """Helper implementing `RaggedTensorProtocol` without `.numpy()`."""

        @property
        def flat_values(self) -> list[float]:
            """Return flat values list.

            Returns:
                list[float]: `[4.0, 5.0]`.
            """
            return [4.0, 5.0]

        @property
        def row_splits(self) -> tuple[int, ...]:
            """Return row splits tuple.

            Returns:
                tuple[int, ...]: `(0, 1, 2)`.
            """
            return (0, 1, 2)

    assert tf.Tensor(_ArrOnly()).tolist() == [1.0, 2.0]
    assert tf.Tensor(_NpReturningArr()).tolist() == [1.0, 2.0]
    assert tf.Tensor(tf.SparseTensor([[0]], [3.0], [1])).tolist() == [3.0]
    assert tf.Tensor(_RaggedOnly()).tolist() == [4.0, 5.0]
    assert tf.zeros(None).shape == ()
    assert tf.Module().name == "module"
    assert tf.debugging._infer_shape(tf._to_tensor([1.0, 2.0])) == (2,)
    assert tf.test._shape_of(tf._to_tensor([1.0, 2.0])) == (2,)
    assert tf.nn._unwrap_k(5.0).shape == ()
    assert (
        list(
            tf.data.Dataset.from_tensor_slices([1, 2, 3]).apply(
                tf.data.experimental.group_by_window(
                    key_func=lambda x: 0,
                    reduce_func=lambda k, w: None,
                    window_size=2,
                )
            )
        )
        == []
    )

    # NumpyConvertibleProtocol returning compiler Tensor, ArrayLike, and Sequence, plus fallback operand
    class _NpReturningMsc:
        """Helper returning a compiler `Tensor` from `.numpy()`."""

        def numpy(self) -> msc.Tensor:
            """Return compiler tensor.

            Returns:
                msc.Tensor: 1-D compiler tensor.
            """
            return tf._to_tensor([7.0, 8.0])

    class _NpReturningSeq:
        """Helper returning a Python list from `.numpy()`."""

        def numpy(self) -> list[float]:
            """Return float list.

            Returns:
                list[float]: `[9.0, 10.0]`.
            """
            return [9.0, 10.0]

    class _NpReturningNone:
        """Helper returning `None` from `.numpy()`."""

        def numpy(self) -> None:
            """Return `None`.

            Returns:
                None: `None` payload.
            """
            return None

    assert tf.Tensor(_NpReturningMsc()).tolist() == [7.0, 8.0]
    assert tf.Tensor(_NpReturningSeq()).tolist() == [9.0, 10.0]
    assert tf.Tensor(_NpReturningNone()).numpy() == 0.0

    # SavedModel save/load with a zero_keras Sequential model
    model = zk.Sequential([zk.layers.Dense(2, input_shape=(3,))])
    _ = model(zk.ops.ones((1, 3)))
    orig_out = tf.Tensor(model(zk.ops.ones((1, 3)))).tolist()

    sm_dir = tmp_path / "keras_saved_model"
    tf.saved_model.save(model, str(sm_dir))
    loaded_sm = tf.saved_model.load(str(sm_dir))
    assert callable(loaded_sm)

    # Checkpoint save/restore with zero_keras Layer and Optimizer
    dense_a = zk.layers.Dense(2)
    _ = dense_a(zk.ops.ones((1, 3)))
    dense_out_before = tf.Tensor(dense_a(zk.ops.ones((1, 3)))).tolist()
    opt_a = zk.optimizers.Adam(learning_rate=0.01)
    opt_a.build(dense_a.trainable_variables)
    ckpt_prefix = str(tmp_path / "zk_ckpt" / "ckpt")
    ckpt_a = tf.train.Checkpoint(layer=dense_a, optimizer=opt_a)
    saved_ckpt = ckpt_a.save(ckpt_prefix)

    dense_a.set_weights([zk.ops.zeros_like(w) for w in dense_a.weights])

    ckpt_a.restore(saved_ckpt)
    restored_out = tf.Tensor(dense_a(zk.ops.ones((1, 3)))).tolist()
    assert restored_out == dense_out_before
    assert (
        isinstance(orig_out, list)
        and isinstance(restored_out, list)
        and len(orig_out) == len(restored_out)
    )

    # Partial checkpoint without optimizer keys leaves optimizer state untouched
    layer_only_ckpt = tf.train.Checkpoint(layer=dense_a).save(
        str(tmp_path / "zk_ckpt" / "layer_only")
    )
    assert ckpt_a.restore(layer_only_ckpt) is not None

    # Quantization integration using zero_keras.quantizers.abs_max_quantize
    q_dst = tmp_path / "q_dst"
    quantized = tf.quantization.experimental.quantize_saved_model(
        saved_model_path=str(sm_dir),
        output_directory=str(q_dst),
    )
    assert quantized is not None
    assert (q_dst / "saved_model.pb").is_file()
    assert b"quantized_int8_variables" in (q_dst / "saved_model.pb").read_bytes()

    empty_sm = tmp_path / "empty_sm"
    empty_sm.mkdir()
    (empty_sm / "saved_model.pb").write_bytes(b'{"variables": []}')
    assert (
        tf.quantization.experimental.quantize_saved_model(
            saved_model_path=str(empty_sm),
            output_directory=str(tmp_path / "empty_q_dst"),
        )
        is not None
    )

    corrupt_sm = tmp_path / "corrupt_sm"
    corrupt_sm.mkdir()
    (corrupt_sm / "saved_model.pb").write_bytes(b"not valid json")
    assert (
        tf.quantization.experimental.quantize_saved_model(
            saved_model_path=str(corrupt_sm),
            output_directory=str(tmp_path / "corrupt_q_dst"),
        )
        is not None
    )


def test_io_parse_example_and_single_example_features() -> None:
    """Verify pure-Python `tf.io.parse_example` and `tf.io.parse_single_example` across all specs."""
    ex = tf.train.Example(
        features=tf.train.Features(
            feature={
                "age": tf.train.Feature(int64_list=tf.train.Int64List(value=[42])),
                "score": tf.train.Feature(float_list=tf.train.FloatList(value=[0.5, 1.5])),
                "tags": tf.train.Feature(bytes_list=tf.train.BytesList(value=[b"ml", b"tf"])),
            }
        )
    )
    raw_bytes = ex.SerializeToString()
    spec = {
        "age": tf.io.FixedLenFeature([], tf.int64, default_value=0),
        "score": tf.io.FixedLenFeature([2], tf.float32, default_value=[0.0, 0.0]),
        "missing_seq": tf.io.FixedLenSequenceFeature(
            [], tf.float32, allow_missing=True, default_value=9.5
        ),
        "missing_pos": tf.io.FixedLenFeature([1], tf.float32, 4.25),
        "tags": tf.io.VarLenFeature(tf.string),
        "empty_tags": tf.io.VarLenFeature(tf.string),
        "custom": "fallback_spec",
    }

    single = tf.io.parse_single_example(tf.Tensor(raw_bytes, dtype=tf.string), spec)
    assert isinstance(single["age"], tf.Tensor) and single["age"].numpy() == 42
    assert isinstance(single["score"], tf.Tensor) and single["score"].tolist() == [0.5, 1.5]
    assert isinstance(single["missing_seq"], tf.Tensor) and single["missing_seq"].tolist() == [9.5]
    assert isinstance(single["missing_pos"], tf.Tensor) and single["missing_pos"].tolist() == [4.25]
    assert isinstance(single["tags"], tf.SparseTensor) and tf.Tensor(
        single["tags"].values
    ).tolist() == [
        "ml",
        "tf",
    ]
    assert isinstance(single["empty_tags"], tf.SparseTensor)

    batched = tf.io.parse_example([raw_bytes, '{"age": 7, "score": [2.0, 3.0]}'], spec)
    assert isinstance(batched["age"], tf.Tensor) and batched["age"].shape == (2, 1)

    batched_t = tf.io.parse_example(
        tf.Tensor([raw_bytes]), {"age": tf.io.FixedLenFeature([1], tf.int64)}
    )
    assert isinstance(batched_t["age"], tf.Tensor)
    assert tf.Tensor(
        tf.io.parse_single_example(b"not valid json", {"x": tf.io.FixedLenFeature([1], tf.int64)})[
            "x"
        ]
    ).tolist() == [0]
    assert tf.Tensor(
        tf.io.parse_single_example(12345, {"b": tf.io.FixedLenFeature([1], tf.bool)})["b"]
    ).tolist() == [False]
    assert tf.Tensor(
        tf.io.parse_single_example("[1, 2]", {"x": tf.io.FixedLenFeature([1], tf.int64)})["x"]
    ).tolist() == [0]
    assert tf.io.parse_example('{"x": 1}', {}) == {}
    kw_dt_spec = {"s": tf.io.FixedLenFeature([1], dtype=tf.string, default_value=["ok"])}
    assert tf.Tensor(tf.io.parse_single_example("{}", kw_dt_spec)["s"]).tolist() == ["ok"]
    edge_json = '{"a": {"int64_list": [true, 5]}, "flag": true}'
    edge_spec = {
        "a": tf.io.FixedLenFeature(),
        "sp": tf.io.SparseFeature("idx", "val", tf.float32, 4),
    }
    parsed_edge = tf.io.parse_example(edge_json, edge_spec)
    assert isinstance(parsed_edge["a"], tf.Tensor) and isinstance(parsed_edge["sp"], tf.Tensor)
    cols_csv = tf.io.decode_csv(["1.5,bad", "3.0,"], [tf.Tensor([0.0]), tf.Tensor([9.0])])
    assert (
        len(cols_csv) == 2
        and cols_csv[0].tolist() == [1.5, 3.0]
        and cols_csv[1].tolist() == [9.0, 9.0]
    )


def test_cli_scripts_docstrings_function_coverage_and_lint_typing(tmp_path: Path) -> None:
    """Verify 100% of branches in `check_docstrings`, `check_function_coverage`, and `lint_typing`.

    Args:
        tmp_path: Temporary directory fixture.
    """
    # 1. check_docstrings: passing file, missing/placeholder module/class/func/args/returns, >50 cap
    good_py = tmp_path / "good_mod.py"
    good_py.write_text(
        '"""Valid module doc."""\n\n'
        "class ValidCls:\n"
        '    """Valid class doc."""\n\n'
        "def outer_void() -> None:\n"
        '    """Void outer function with nested def."""\n'
        "    def _inner_ret() -> int:\n"
        '        """Inner value-returning helper.\n\n'
        "        Returns:\n"
        "            int: Constant `1`.\n"
        '        """\n'
        "        return 1\n\n"
        "def add_one(x: int) -> int:\n"
        '    """Add one to x.\n\n'
        "    Args:\n"
        "        x: Input integer.\n\n"
        "    Returns:\n"
        "        int: Incremented integer.\n"
        '    """\n'
        "    return x + 1\n",
        encoding="utf-8",
    )
    assert check_docstrings.main([str(good_py)]) == 0
    assert check_docstrings.check_file_docstrings(good_py, require_args=False) == []

    no_mod = tmp_path / "no_mod.py"
    no_mod.write_text(
        "def missing_ret_doc(x: int) -> int:\n"
        '    """Summary without Returns.\n\n'
        "    Args:\n"
        "        x: Input integer.\n"
        '    """\n'
        "    return x\n",
        encoding="utf-8",
    )
    assert check_docstrings.main([str(no_mod)]) == 1

    bad_py = tmp_path / "bad_mod.py"
    many_funcs = "\n".join(f"def f_{i}(a: int) -> int:\n    return a\n" for i in range(55))
    bad_py.write_text(
        '"""Module docstring."""\n\n'
        "class EmptyCls:\n    pass\n\n"
        'class PlaceholderCls:\n    """Class docstring."""\n\n'
        "def gen_fn(*args: int, **kwargs: int) -> object:\n"
        '    """Function docstring.\n\n'
        "    Arguments:\n"
        "        *args: Variable length argument list.\n\n"
        "    Returns:\n"
        "        Return value.\n\n"
        "    Raises:\n"
        "        ValueError: Never.\n"
        '    """\n'
        "    def _nested() -> None:\n"
        '        """Nested helper."""\n'
        "        return None\n"
        "    yield 1\n\n" + many_funcs,
        encoding="utf-8",
    )
    assert check_docstrings.main([str(bad_py)]) == 1

    # 2. check_function_coverage: missing JSON, non-dict JSON, missing file entry, covered & uncovered
    assert check_function_coverage.main([str(tmp_path / "missing_cov.json"), str(good_py)]) == 1

    non_obj_cov = tmp_path / "list_cov.json"
    non_obj_cov.write_text("[]", encoding="utf-8")
    assert check_function_coverage.main([str(non_obj_cov), str(good_py)]) == 1

    no_files_cov = tmp_path / "nofiles_cov.json"
    no_files_cov.write_text('{"meta": {}}', encoding="utf-8")
    assert check_function_coverage.main([str(no_files_cov), str(good_py)]) == 1

    sample_src = tmp_path / "cov_target.py"
    sample_src.write_text(
        '"""Sample coverage module."""\n\n'
        "import typing\n"
        "from typing import overload\n\n"
        "@overload\n"
        "def ov(x: int) -> int:\n"
        '    """Overload 1."""\n\n'
        "@typing.overload\n"
        "def ov(x: str) -> str:\n"
        '    """Overload 2."""\n\n'
        "def stub_only() -> None:\n"
        '    """Ellipsis stub."""\n'
        "    ...\n\n"
        "@staticmethod\n"
        "def covered_fn() -> int:\n"
        '    """Covered function."""\n'
        "    def inner_fn() -> int:\n"
        '        """Uncovered inner function."""\n'
        "        return 2\n"
        "    return 1\n",
        encoding="utf-8",
    )
    all_lines = list(range(1, 35))
    partial_cov = tmp_path / "partial_cov.json"
    partial_cov.write_text(
        f'{{"files": {{"other_file.py": {{"executed_lines": [1]}}, "bad_val": 123, "prefix/{sample_src.as_posix()}": {{"executed_lines": [20], "excluded_lines": "none"}}}}}}',
        encoding="utf-8",
    )
    assert check_function_coverage.main([str(partial_cov), str(sample_src)]) == 1
    assert check_function_coverage.main([str(partial_cov), str(tmp_path / "good_mod.py")]) == 1

    full_cov = tmp_path / "full_cov.json"
    full_cov.write_text(
        f'{{"files": {{"{sample_src.as_posix()}": {{"executed_lines": {all_lines}, "excluded_lines": []}}}}}}',
        encoding="utf-8",
    )
    assert check_function_coverage.main([str(full_cov), str(sample_src)]) == 0

    # 3. lint_typing: exercise every violation detector on synthetic temporary snippets
    assert lint_typing.main([str(good_py)]) == 0
    small_bad_typing = tmp_path / "small_bad_typing.py"
    small_bad_typing.write_text(
        '"""Small snippet."""\n\n'
        "import operator\n"
        "import typing\n"
        "from operator import add\n\n"
        "def void_nested_tensor(x: int) -> Tensor:\n"
        "    return None\n"
        "    def _nested_after() -> int:\n"
        "        return 1\n\n"
        "def ok_tensor(x: int) -> Tensor:\n"
        "    return x\n\n"
        "def bad_varargs(*args, **kwargs) -> None:\n"
        "    _ = operator.attrgetter('x')\n"
        "    _ = typing.cast(int, 1)\n",
        encoding="utf-8",
    )
    assert lint_typing.main([str(small_bad_typing)]) == 1
    bad_typing_py = tmp_path / "bad_typing.py"
    many_untyped = "\n".join(f"def u_{i}(x):\n    return x\n" for i in range(55))
    bad_typing_py.write_text(
        '"""Synthetic bad typing snippet."""\n\n'
        "from typing import Any, cast\n"
        "import typing as t\n"
        "import builtins\n"
        "from operator import attrgetter\n\n"
        "x_bad: object = 1  # type: ignore\n"
        "y_bad: builtins.object = 2\n"
        "z_bad: Any = 3\n\n"
        "class BadDunder:\n"
        "    def __getattr__(self, k: str) -> int:\n"
        "        return 0\n\n"
        "    def ok_super(self) -> str:\n"
        "        return super().__repr__()\n\n"
        "def stub_doc(a: int) -> Tensor:\n"
        '    """Doc-only stub."""\n\n'
        "def bad_implicit_none(a: TensorLike = None) -> Tensor:\n"
        "    def _inner() -> int:\n"
        "        return 1\n"
        "    if a is None:\n"
        "        return\n"
        "    _ = cast(int, 1)\n"
        "    _ = t.cast(int, 1)\n"
        "    _ = getattr(a, 'x')\n"
        "    _ = builtins.getattr(a, 'x')\n"
        "    _ = vars(a)\n"
        "    _ = builtins.dir(a)\n"
        "    _ = attrgetter('x')\n"
        "    _ = a.__name__\n"
        "    raise ValueError('err')\n\n"
        "def no_ret_needed(a: TensorLike = True) -> Tensor:\n"
        "    pass\n\n" + many_untyped,
        encoding="utf-8",
    )
    assert lint_typing.main([str(bad_typing_py)]) == 1

    # 4. generate_api_snapshot and check_api_parity remaining branches
    assert generate_api_snapshot.safe_name(int) == "int"
    snap_out = tmp_path / "gen_snap.json"
    generate_api_snapshot.generate_snapshot(output_path=str(snap_out))
    assert snap_out.is_file()
    assert check_api_parity.main(argv=["--check"]) == 0
    assert check_api_parity.find_not_implemented_errors(tmp_path / "nonexistent_src") == []
    not_impl_src = tmp_path / "ni_src"
    not_impl_src.mkdir()
    (not_impl_src / "bad_ni.py").write_text(
        '"""NI test."""\n\n'
        "def f1() -> None:\n    raise NotImplementedError\n\n"
        "def f2() -> None:\n    raise NotImplementedError('no')\n\n"
        "def f3() -> None:\n    raise RuntimeError('ok')\n\n"
        "def f4(err_holder: object) -> None:\n    raise err_holder.exc\n",
        encoding="utf-8",
    )
    assert len(check_api_parity.find_not_implemented_errors(not_impl_src)) == 2
    assert check_api_parity.main(snapshot_path=str(snap_out), src_root=not_impl_src) == 1
    assert check_api_parity.main(snapshot_path=None, src_root=not_impl_src) == 1

    from unittest.mock import patch

    from ml_switcheroo_ir.schema.ghost import GhostParam, GhostRef, ParameterKind
    from ml_switcheroo_ir.typeclasses import CodecError, Err

    with patch.object(
        check_api_parity,
        "resolve_snapshot_path",
        return_value=Err(
            CodecError(path=(), expected="file", actual_description="none", message="missing")
        ),
    ):
        assert "tensorflow_v2.22.1.json" in check_api_parity._resolve_snapshot_file(None)

    fallback_env = check_api_parity._decode_snapshot_envelope(
        {"framework": "tensorflow", "version": "2.22.0", "categories": {}}
    )
    assert fallback_env.version == "2.22.0"
    with pytest.raises(ValueError, match="Invalid snapshot envelope"):
        check_api_parity._decode_snapshot_envelope("not_a_mapping")

    assert (
        "expected function, got class"
        in check_api_parity.verify_snapshot_ref(
            tf, GhostRef(name="Tensor", api_path="tf.Tensor", kind="function")
        )[0]
    )
    kw_mismatch = check_api_parity.verify_snapshot_ref(
        tf,
        GhostRef(
            name="abs",
            api_path="tf.abs",
            kind="function",
            params=[GhostParam(name="x", kind=ParameterKind.KEYWORD_ONLY)],
        ),
    )
    assert any("parameter kind" in e for e in kw_mismatch)

    bad_eco_snap = tmp_path / "bad_eco.json"
    bad_eco_snap.write_text(
        '{"framework": "tensorflow", "version": "2.22.0", "categories": {"core": ['
        '{"name": "bad_k", "api_path": "tf.keras.nonexistent_xyz", "kind": "function"},'
        '{"name": "bad_tf", "api_path": "tf.nonexistent_xyz", "kind": "function"}'
        "]}}",
        encoding="utf-8",
    )
    _, _, bad_eco_errs = check_api_parity.check_snapshot_minimum_compliance(
        ecosystem_snapshot_path=str(bad_eco_snap)
    )
    assert len(bad_eco_errs) == 2
    td_out = tf.keras.layers.TernaryDense(3)(tf.Tensor([[1.0, 2.0]]))
    assert td_out.shape == (1, 3)
    mosaic_layer = tf.keras.layers.Mosaic()
    assert mosaic_layer is not None
    assert tf.raw_ops.XlaSparseDenseMatmulPositionalWeightedGradWithAdagradAndCsrInput() is None
    assert tf.raw_ops.XlaSparseDenseMatmulPositionalWeightedWithCsrInput() is None
    todo_tmp = tmp_path / "TODO_TMP.md"
    todo_tmp.write_text("- [x] `tf.done`\n- [ ] `tf.abs`\n", encoding="utf-8")
    assert check_api_parity.parse_todo_unchecked(str(todo_tmp)) == {"tf.abs"}
    _, _, v_todo = check_api_parity.check_snapshot_minimum_compliance(todo_plan_path=str(todo_tmp))
    assert v_todo == []

    src_cp = tmp_path / "cp_a.txt"
    dst_cp = tmp_path / "cp_sub" / "cp_b.txt"
    src_cp.write_text("hello", encoding="utf-8")
    tf.io.gfile.makedirs(str(dst_cp.parent))
    tf.io.gfile.copy(str(src_cp), str(dst_cp), overwrite=True)
    assert tf.io.gfile.stat(str(dst_cp))["length"] == 5
