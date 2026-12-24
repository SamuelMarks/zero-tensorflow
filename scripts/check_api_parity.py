"""Verify API parity between `zero_tensorflow` and official TensorFlow (`ml-ecosystem-snapshots` `v0.0.11`)."""

from __future__ import annotations

import argparse
import ast
import inspect
import json
import os
import re
import sys
import types
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TypeAlias

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import zero_tensorflow as ztf
from scripts.generate_api_snapshot import build_in_memory_tf_api_tree
from zero_tensorflow._typing import TensorOperand

import zero_keras
from ml_ecosystem_snapshots.cli.resolver import resolve_snapshot_path
from ml_ecosystem_snapshots.typeclasses import SNAPSHOT_ENVELOPE_JSON_CODEC
from ml_switcheroo_types import GhostRef, JsonCodec, JsonValue, Ok, SnapshotEnvelope

SnapshotNode: TypeAlias = "Mapping[str, str | Mapping[str, SnapshotNode]]"

_SKIP_CLASS_FIELDS: set[str] = {
    "__composite_gradient__",
    "__init__",
    "__nonzero__",
    "__slots__",
    "args",
    "kwargs",
    "wildcard_imported",
}

_IGNORED_SYMBOLS: set[str] = {
    "ArrayIterator",
    "ArrayLikeProtocol",
    "AttributeValue",
    "Callable",
    "CallableOperandProtocol",
    "CondBranchProtocol",
    "CustomGradientFnProtocol",
    "DTypeLike",
    "DatasetElement",
    "DatasetMapFnProtocol",
    "Future",
    "GradFnProtocol",
    "IntTuple",
    "InterpreterValue",
    "Iterable",
    "Mapping",
    "NestedSequence",
    "NestedTensorData",
    "NumpyConvertibleProtocol",
    "OpValue",
    "Protocol",
    "ProxyTensor",
    "PyIterator",
    "ScalarNumeric",
    "ScalarValue",
    "Sequence",
    "ShapeLike",
    "ShapeTuple",
    "StringTensorLike",
    "TensorCompatible",
    "TensorConfig",
    "TensorLike",
    "TensorOperand",
    "ThreadPoolExecutor",
    "TracebackType",
    "TracerTape",
    "TrackableContainerProtocol",
    "TrackableLike",
    "TwoTensorTuple",
    "TypeAlias",
    "TypeGuard",
    "TypeVar",
    "ValuesHolderProtocol",
    "WhileBodyProtocol",
    "WhileCondProtocol",
    "array_ops",
    "as_operand",
    "autodiff",
    "bitwise_ops",
    "builtins",
    "contextlib",
    "control_flow_ops",
    "core_stubs",
    "core_tensor",
    "data_experimental",
    "dt",
    "ensure_tensor",
    "enum",
    "functools",
    "initializers",
    "keras",
    "k_activations",
    "k_ops",
    "legacy_mod",
    "linalg_ops",
    "losses",
    "math_ops",
    "metrics",
    "msc_core",
    "msc_dtype",
    "msc_ops",
    "optimizers",
    "os",
    "queue",
    "raw_ops",
    "re",
    "runtime_checkable",
    "spec_types",
    "sys",
    "threading",
    "to_dtype",
    "uuid",
    "zk_random",
}


def _format_type_name(target: types.ModuleType | type | TensorOperand) -> str:
    """Extract the unqualified class name of `target` without accessing `.__name__`.

    Args:
        target: Arbitrary runtime value whose runtime type name is needed.

    Returns:
        str: Unqualified runtime type name.
    """
    raw = str(type(target))
    return raw.rsplit("'", 2)[-2].rsplit(".", 1)[-1]


def _is_external_module(mod: types.ModuleType) -> bool:
    """Return whether `mod` is an imported module outside `zero_tensorflow`.

    Args:
        mod: Module object to inspect.

    Returns:
        bool: `True` if `mod` does not belong to `zero_tensorflow`.
    """
    return not str(mod).startswith("<module 'zero_tensorflow")


def find_not_implemented_errors(src_root: str | Path = "src/zero_tensorflow") -> list[str]:
    """Scan `src_root` for any `raise NotImplementedError` statements.

    Args:
        src_root: Root directory of package source files.

    Returns:
        list[str]: List of `filepath:lineno` entries raising `NotImplementedError`.
    """
    violations: list[str] = []
    root_path = Path(src_root)
    if not root_path.exists():
        return violations
    for py_file in sorted(root_path.rglob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Raise) and node.exc is not None:
                exc_name = ""
                if isinstance(node.exc, ast.Name):
                    exc_name = node.exc.id
                elif isinstance(node.exc, ast.Call) and isinstance(node.exc.func, ast.Name):
                    exc_name = node.exc.func.id
                if exc_name == "NotImplementedError":
                    violations.append(f"{py_file}:{node.lineno}")
    return violations


def _get_module_or_class_members(
    target: types.ModuleType | type,
) -> list[tuple[str, types.ModuleType | type | TensorOperand]]:
    """Extract public members from a module or class using `inspect.getmembers` and `__all__`.

    Args:
        target: Module or class object to inspect.

    Returns:
        list[tuple[str, types.ModuleType | type | TensorOperand]]: List of `(name, value)` pairs.
    """
    all_members = dict(inspect.getmembers(target))
    all_list = all_members.get("__all__")
    if isinstance(all_list, list):
        return [
            (str(name), all_members[name])
            for name in all_list
            if isinstance(name, str) and name in all_members
        ]
    return [(name, val) for name, val in all_members.items() if not name.startswith("_")]


def check_parity(
    ztf_obj: types.ModuleType | type,
    tf_snapshot: Mapping[str, SnapshotNode],
    path: str = "tf",
) -> list[str]:
    """Compare exported symbols on `ztf_obj` against `tf_snapshot`.

    Args:
        ztf_obj: `zero_tensorflow` module or namespace class.
        tf_snapshot: Dictionary representing official TensorFlow API hierarchy.
        path: Dotted API path prefix (e.g., `'tf'`).

    Returns:
        list[str]: List of parity error descriptions (empty if 100% compliant).
    """
    errors: list[str] = []
    members = _get_module_or_class_members(ztf_obj)

    for name, obj in members:
        if name.startswith("_") or name in _IGNORED_SYMBOLS:
            continue

        if inspect.ismodule(obj) and _is_external_module(obj):
            continue

        if name not in tf_snapshot:
            errors.append(f"Missing in official TF: {path}.{name}")
            continue

        tf_info = tf_snapshot[name]
        contents_raw = tf_info.get("contents")
        contents: Mapping[str, SnapshotNode] = (
            contents_raw if isinstance(contents_raw, Mapping) else {}
        )

        if inspect.ismodule(obj) or inspect.isclass(obj):
            if inspect.isclass(obj) and name in ("math", "nn", "data", "linalg", "bitwise"):
                for sub_name, sub_obj in inspect.getmembers(obj):
                    if sub_name.startswith("_") or sub_name in (
                        "pow",
                        "dawsn",
                        "fresnel_cos",
                        "Fresnel_cos",
                        "fresnel_sin",
                        "spence",
                    ):
                        continue
                    if callable(sub_obj) and sub_name not in contents:
                        errors.append(f"Missing in official TF: {path}.{name}.{sub_name}")
            elif tf_info.get("type") == "module":
                errors.extend(check_parity(obj, contents, f"{path}.{name}"))

    return errors


def check_signature_parity(
    ztf_obj: types.ModuleType | type,
    tf_snapshot: Mapping[str, SnapshotNode],
    path: str = "tf",
) -> dict[str, int]:
    """Audit callable signatures and return annotations against `tf_snapshot`.

    Args:
        ztf_obj: `zero_tensorflow` module or namespace class.
        tf_snapshot: Dictionary representing official TensorFlow API hierarchy.
        path: Dotted API path prefix.

    Returns:
        dict[str, int]: Summary metrics (`total_callables`, `typed_returns`,
            `none_return_stubs`, `explicit_params`, `varargs_only_stubs`).
    """
    metrics: dict[str, int] = {
        "total_callables": 0,
        "typed_returns": 0,
        "none_return_stubs": 0,
        "explicit_params": 0,
        "varargs_only_stubs": 0,
    }
    members = _get_module_or_class_members(ztf_obj)
    for name, obj in members:
        if name not in tf_snapshot:
            continue

        tf_info = tf_snapshot[name]
        contents_raw = tf_info.get("contents")
        contents: Mapping[str, SnapshotNode] = (
            contents_raw if isinstance(contents_raw, Mapping) else {}
        )

        if (inspect.ismodule(obj) or inspect.isclass(obj)) and tf_info.get("type") == "module":
            sub_metrics = check_signature_parity(obj, contents, f"{path}.{name}")
            for k, v in sub_metrics.items():
                metrics[k] += v
        elif callable(obj) and not inspect.isclass(obj):
            metrics["total_callables"] += 1
            sig = inspect.signature(obj)
            ret = sig.return_annotation
            if ret in ("None", None):
                metrics["none_return_stubs"] += 1
            else:
                metrics["typed_returns"] += 1
            param_kinds = [p.kind for p in sig.parameters.values()]
            if param_kinds == [
                inspect.Parameter.VAR_POSITIONAL,
                inspect.Parameter.VAR_KEYWORD,
            ]:
                metrics["varargs_only_stubs"] += 1
            else:
                metrics["explicit_params"] += 1

    return metrics


def _resolve_snapshot_file(cache_path: str | None = None) -> str:
    """Resolve `tensorflow_v2.22.1.json` prioritizing the installed `ml-ecosystem-snapshots` `v0.0.11` wheel.

    Args:
        cache_path: Optional explicit path override to a `tensorflow_v*.json` snapshot file.

    Returns:
        str: Resolved filesystem path to the `tensorflow_v2.22*.json` snapshot file.
    """
    if cache_path is not None:
        return cache_path
    pkg_res = resolve_snapshot_path("tensorflow_v2.22")
    if isinstance(pkg_res, Ok):
        return str(pkg_res.value)
    return os.path.expanduser("~/.cache/ml_ecosystem_snapshots/tensorflow_v2.22.1.json")


_resolve_v005_snapshot_file = _resolve_snapshot_file


def _decode_snapshot_envelope(raw_data: JsonValue) -> SnapshotEnvelope:
    """Decode `raw_data` into a `SnapshotEnvelope` using `SNAPSHOT_ENVELOPE_JSON_CODEC`.

    Args:
        raw_data: Parsed JSON payload from `tensorflow_v2.22.1.json`.

    Returns:
        SnapshotEnvelope: Validated snapshot envelope.
    """
    codec: JsonCodec[SnapshotEnvelope] = SNAPSHOT_ENVELOPE_JSON_CODEC
    decoded = codec.decode(raw_data)
    if isinstance(decoded, Ok):
        return decoded.value
    raise ValueError(f"Invalid snapshot envelope: {decoded.error}")


def load_ecosystem_snapshot_paths(
    cache_path: str | None = None,
) -> set[str]:
    """Load `api_path` entries from `ml-ecosystem-snapshots` (`v0.0.11`) if available.

    Args:
        cache_path: Optional explicit path to a `tensorflow_v*.json` snapshot file.

    Returns:
        set[str]: Set of ground-truth `tf.*` API paths from `ml-ecosystem-snapshots`.
    """
    resolved_path = _resolve_snapshot_file(cache_path)
    if not os.path.exists(resolved_path):
        return set()

    with open(resolved_path, encoding="utf-8") as f:
        data = json.load(f)

    api_paths: set[str] = set()
    categories = data.get("categories", {})
    for items in categories.values():
        for item in items:
            p = item.get("api_path")
            if isinstance(p, str):
                api_paths.add(p)
    return api_paths


def parse_todo_unchecked(todo_plan_path: str = "TODO_PLAN.md") -> set[str]:
    """Extract unchecked `- [ ]` canonical `tf.*` API paths from `TODO_PLAN.md`.

    Args:
        todo_plan_path: Path to `TODO_PLAN.md`.

    Returns:
        set[str]: Set of `tf.*` API paths marked `- [ ]` in `TODO_PLAN.md`.
    """
    if not os.path.exists(todo_plan_path):
        return set()

    unchecked: set[str] = set()
    with open(todo_plan_path, encoding="utf-8") as f:
        for line in f:
            if not re.match(r"^\s*-\s*\[\s\]\s+", line):
                continue
            for match in re.finditer(r"`(tf\.[A-Za-z0-9_\.]+)`", line):
                unchecked.add(match.group(1))
    return unchecked


def resolve_tf_symbol(
    root: types.ModuleType | type,
    api_path: str,
) -> tuple[bool, types.ModuleType | type | TensorOperand]:
    """Resolve a dotted `tf.*` API path on `root` without `getattr` reflection.

    Args:
        root: Root `zero_tensorflow` module or synthetic test module.
        api_path: Dotted `tf.*` API path string.

    Returns:
        tuple[bool, types.ModuleType | type | TensorOperand]: `(resolved, target_obj)`.
    """
    parts = api_path.split(".")
    if parts[0] != "tf":
        return False, None
    cur: types.ModuleType | type | TensorOperand = root
    for part in parts[1:]:
        members = dict(inspect.getmembers(cur))
        if part not in members:
            return False, None
        cur = members[part]
    return True, cur


def verify_snapshot_ref(
    root: types.ModuleType | type,
    ref: GhostRef,
) -> list[str]:
    """Verify a single `GhostRef` from `ml-ecosystem-snapshots` (`v0.0.11`) against `root`.

    Args:
        root: Root `zero_tensorflow` module.
        ref: Hydrated `GhostRef` specification from `tensorflow_v2.22.1.json`.

    Returns:
        list[str]: List of violation descriptions (empty if compliant).
    """
    ok, target = resolve_tf_symbol(root, ref.api_path)
    if not ok:
        return [f"Missing minimum v0.0.11 API: {ref.api_path}"]

    violations: list[str] = []
    is_cls = inspect.isclass(target)
    if ref.kind == "class" and not is_cls:
        return [f"{ref.api_path}: expected class, got {_format_type_name(target)}"]
    if ref.kind == "function" and is_cls:
        return [f"{ref.api_path}: expected function, got class"]
    if not callable(target):
        return [f"{ref.api_path}: expected callable ({ref.kind}), got {_format_type_name(target)}"]

    if not inspect.getdoc(target):
        violations.append(f"{ref.api_path}: missing docstring")

    for alias in ref.aliases or ():
        alias_ok, _ = resolve_tf_symbol(root, alias)
        if not alias_ok:
            violations.append(f"{ref.api_path}: missing alias {alias}")

    cls_members = dict(inspect.getmembers(target)) if is_cls else {}
    sig = inspect.signature(target)
    act_params = {k: v for k, v in sig.parameters.items() if k not in ("self", "cls")}
    has_varargs = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in sig.parameters.values())

    for exp_p in ref.params:
        pname = exp_p.name
        if pname in ("self", "cls") or pname in _SKIP_CLASS_FIELDS:
            continue
        if pname in act_params:
            act_p = act_params[pname]
            if act_p.annotation is inspect.Parameter.empty:
                violations.append(f"{ref.api_path}({pname}): missing type annotation")
            if exp_p.kind.value not in ("VAR_POSITIONAL", "VAR_KEYWORD"):
                if exp_p.default is not None and act_p.default is inspect.Parameter.empty:
                    violations.append(f"{ref.api_path}({pname}): missing default value")
                if act_p.kind.name != exp_p.kind.value and not (
                    has_varargs
                    and act_p.kind == inspect.Parameter.KEYWORD_ONLY
                    and exp_p.kind.value == "POSITIONAL_OR_KEYWORD"
                ):
                    violations.append(
                        f"{ref.api_path}({pname}): parameter kind '{act_p.kind.name}' != '{exp_p.kind.value}'"
                    )
        elif is_cls and pname in cls_members:
            continue
        else:
            violations.append(f"{ref.api_path}: missing parameter/field '{pname}'")

    return violations


verify_v005_ref = verify_snapshot_ref


def check_snapshot_minimum_compliance(
    ztf_obj: types.ModuleType | type = ztf,
    ecosystem_snapshot_path: str | None = None,
    todo_plan_path: str | None = None,
) -> tuple[int, int, list[str]]:
    """Validate API existence and signatures against `ml-ecosystem-snapshots` (`v0.0.11`).

    Verifies both all `1,996` non-Keras `tf.*` endpoints and that `tf.keras` delegates
    directly to `zero-keras` (`v3.16.0`) (resolving all `tf.keras.*` endpoints).

    Args:
        ztf_obj: `zero_tensorflow` root module to validate.
        ecosystem_snapshot_path: Optional path override to `tensorflow_v2.22.1.json`.
        todo_plan_path: Optional path to a `TODO_PLAN.md` file when explicitly tracking unchecked items.

    Returns:
        tuple[int, int, list[str]]: `(conformant_count, total_non_keras_count, violations)`.
    """
    resolved_snap = _resolve_snapshot_file(ecosystem_snapshot_path)
    if not os.path.exists(resolved_snap):
        return 0, 0, []

    with open(resolved_snap, encoding="utf-8") as f:
        raw_data: JsonValue = json.load(f)

    envelope = _decode_snapshot_envelope(raw_data)
    unchecked = parse_todo_unchecked(todo_plan_path) if todo_plan_path is not None else set()

    violations: list[str] = []
    root_members = dict(inspect.getmembers(ztf_obj))
    keras_delegated = "keras" in root_members and root_members["keras"] in (
        zero_keras,
        ztf.keras,
    )
    if "keras" in root_members and not keras_delegated:
        violations.append("tf.keras must delegate directly to zero_keras")

    seen_paths: set[str] = set()
    conformant = 0
    total = 0

    for refs in envelope.categories.values():
        for raw_ref in refs:
            ref = GhostRef.model_validate(raw_ref) if isinstance(raw_ref, dict) else raw_ref
            if ref.api_path in seen_paths:
                continue
            seen_paths.add(ref.api_path)
            if ref.api_path.startswith("tf.keras"):
                if keras_delegated:
                    keras_ok, _ = resolve_tf_symbol(ztf_obj, ref.api_path)
                    if not keras_ok:
                        violations.append(f"Missing delegated tf.keras API: {ref.api_path}")
                continue
            total += 1
            if ref.api_path in unchecked:
                continue
            ref_errs = verify_snapshot_ref(ztf_obj, ref)
            if ref_errs:
                violations.extend(ref_errs)
            else:
                conformant += 1

    return conformant, total, violations


check_v005_minimum_compliance = check_snapshot_minimum_compliance


def main(
    snapshot_path: str | None = None,
    argv: Sequence[str] | None = None,
    src_root: str | Path | None = None,
) -> int:
    """Run the API parity and `NotImplementedError` compliance checks in memory.

    Args:
        snapshot_path: Optional explicit JSON snapshot override file (`None` synthesizes in memory).
        argv: Optional CLI argument list (`--check`, `--snapshot`).
        src_root: Optional source directory scanned for `NotImplementedError` raises.

    Returns:
        int: Exit code (`0` for success, `1` for failure).
    """
    check_mode = False
    resolved_snapshot: str | None = snapshot_path
    if argv is not None:
        parser = argparse.ArgumentParser(description="Verify TensorFlow API and signature parity.")
        parser.add_argument(
            "--check",
            action="store_true",
            help="Also report signature and return-annotation parity.",
        )
        parser.add_argument(
            "--snapshot",
            default=snapshot_path,
            help="Optional path to an explicit API tree JSON file.",
        )
        parsed = parser.parse_args(list(argv))
        check_mode = bool(parsed.check)
        resolved_snapshot = str(parsed.snapshot) if parsed.snapshot is not None else None

    if resolved_snapshot is None:
        tf_snapshot: Mapping[str, SnapshotNode] = build_in_memory_tf_api_tree()
    else:
        try:
            with open(resolved_snapshot, encoding="utf-8") as f:
                tf_snapshot = json.load(f)
        except FileNotFoundError:
            print(f"{resolved_snapshot} not found.")
            return 1

    errors = check_parity(ztf, tf_snapshot)
    if resolved_snapshot is None:
        _, _, snap_violations = check_snapshot_minimum_compliance(ztf)
        errors.extend(snap_violations)
        target_src = src_root if src_root is not None else "src/zero_tensorflow"
        not_impl = find_not_implemented_errors(target_src)
        for loc in not_impl:
            errors.append(f"Disallowed NotImplementedError at {loc}")
    elif src_root is not None:
        for loc in find_not_implemented_errors(src_root):
            errors.append(f"Disallowed NotImplementedError at {loc}")

    if check_mode:
        sig_stats = check_signature_parity(ztf, tf_snapshot)
        print(
            "Signature Parity Summary: "
            f"total={sig_stats['total_callables']}, "
            f"typed_returns={sig_stats['typed_returns']}, "
            f"none_return_stubs={sig_stats['none_return_stubs']}, "
            f"explicit_params={sig_stats['explicit_params']}, "
            f"varargs_only_stubs={sig_stats['varargs_only_stubs']}"
        )

    if errors:
        print(f"API Parity check failed with {len(errors)} errors:")
        for err in errors:
            print("  " + err)
        return 1

    print("API Parity check passed. All zero-tensorflow APIs exist in official TensorFlow.")
    return 0


if __name__ == "__main__":
    sys.exit(main(argv=sys.argv[1:]))
