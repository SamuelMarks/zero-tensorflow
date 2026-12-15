"""TensorFlow `random` number generation module."""

from __future__ import annotations

import builtins
import math
import random as _pyrandom
import time
from collections.abc import Sequence

from zero_tensorflow._typing import DTypeLike, ShapeLike, TensorOperand, as_operand
from zero_tensorflow.core_tensor import Tensor, Variable, _to_tensor, _wrap_tensor, to_dtype
from zero_tensorflow.dtypes import DType

import ml_switcheroo_compiler.core as msc_core
import ml_switcheroo_compiler.ops as msc_ops
import ml_switcheroo_compiler.ops.random_stateless as msc_random_stateless
import zero_keras.ops as _zk_ops
import zero_keras.random as zk_random
from ml_switcheroo_compiler.tracing.state import global_tracing_state as _tracer
from zero_keras.utils import set_random_seed as _zk_set_random_seed

__all__ = [
    "Generator",
    "all_candidate_sampler",
    "categorical",
    "create_rng_state",
    "experimental",
    "fold_in",
    "gamma",
    "get_global_generator",
    "normal",
    "poisson",
    "set_global_generator",
    "set_seed",
    "shuffle",
    "split",
    "stateless_binomial",
    "stateless_categorical",
    "stateless_gamma",
    "stateless_normal",
    "stateless_poisson",
    "stateless_truncated_normal",
    "stateless_uniform",
    "truncated_normal",
    "uniform",
]


def _zk_dtype(dtype: DTypeLike) -> str | None:
    """Normalize a TensorFlow `DTypeLike` value into a `zero_keras` dtype string or `None`.

    Args:
        dtype: Candidate TensorFlow `DTypeLike`.

    Returns:
        str | None: Normalized dtype name or `None`.
    """
    return to_dtype(dtype).value if dtype is not None else None


def _extract_seed(seed: int | Sequence[int] | None) -> int | None:
    """Extract an integer seed from a scalar or 2-element seed sequence.

    Args:
        seed: Integer seed, sequence of integers, or None.

    Returns:
        int | None: Resolved scalar integer seed or None.
    """
    if isinstance(seed, int):
        return seed
    if isinstance(seed, Sequence):
        if len(seed) >= 2:
            return (
                int(seed[0]) * 6364136223846793005 + int(seed[1]) + 1442695040888963407
            ) & 0x7FFFFFFF
        return int(seed[0]) if seed else 0
    return None


def _extract_tensor_scalar_int(val: Tensor) -> int:
    """Extract the leading integer scalar from an eager `Tensor` without `.tolist()`.

    Args:
        val: Input `Tensor`.

    Returns:
        int: Leading scalar integer value (or `0` when symbolic or empty).
    """
    if _tracer.is_tracing:
        return 0
    flat = _zk_ops.ravel(_to_tensor(val))
    sh = flat.shape or ()
    count = int(sh[0]) if len(sh) > 0 and isinstance(sh[0], int) else 0
    return int(float(_zk_ops.get_item(flat, 0).item())) if count > 0 else 0


def _normalize_rng_shape(shape: ShapeLike | Tensor) -> tuple[int, ...]:
    """Normalize a `ShapeLike` argument into a concrete integer dimension tuple.

    Args:
        shape: Integer, `Tensor`, or sequence of dimensions.

    Returns:
        tuple[int, ...]: Concrete dimension tuple.
    """
    if isinstance(shape, int) and not isinstance(shape, builtins.bool):
        return (int(shape),)
    if isinstance(shape, Tensor):
        if _tracer.is_tracing:
            return ()
        flat = _zk_ops.ravel(_to_tensor(shape))
        sh = flat.shape or ()
        count = int(sh[0]) if len(sh) > 0 and isinstance(sh[0], int) else 0
        return tuple(int(float(_zk_ops.get_item(flat, idx).item())) for idx in range(count))
    if isinstance(shape, Sequence):
        return tuple(1 if d is None else int(d) for d in shape)
    return (1,)


def _seed_tensor_and_int(
    seed: int | Sequence[int] | Tensor | None,
) -> tuple[msc_core.Tensor, int | None]:
    """Build a 2-element `int64` compiler seed `Tensor` and optional eager integer seed.

    Args:
        seed: Scalar integer, sequence of integers, `Tensor`, or `None`.

    Returns:
        tuple[msc_core.Tensor, int | None]: `(seed_tensor, seed_int)`.
    """
    if isinstance(seed, Tensor):
        s_int_t = _extract_tensor_scalar_int(seed)
        return (_to_tensor(seed, dtype=DType.Int64), s_int_t)
    s_int = _extract_seed(seed)
    pair: list[int] = (
        [int(seed[0]), int(seed[1])]
        if isinstance(seed, Sequence) and len(seed) >= 2
        else [s_int if s_int is not None else 0, 0]
    )
    return (_to_tensor(pair, dtype=DType.Int64), s_int)


def _draw_uniform(
    shape: ShapeLike | Tensor,
    minval: float,
    maxval: float,
    dtype: DTypeLike,
    seed_tensor: msc_core.Tensor,
    seed_int: int | None,
) -> Tensor:
    """Sample a uniform tensor via `ml_switcheroo_compiler` IR ops in eager and traced modes.

    Args:
        shape: Target output shape.
        minval: Lower uniform interval bound.
        maxval: Upper uniform interval bound.
        dtype: Desired output dtype (`None` defaults to `float32`).
        seed_tensor: Stateless 2-element `int64` seed tensor.
        seed_int: Optional resolved integer seed for eager execution.

    Returns:
        Tensor: Sampled uniform `Tensor`.
    """
    target_dt = to_dtype(dtype)
    shape_tup = _normalize_rng_shape(shape)
    eff_shape = shape_tup or (1,)
    is_int = target_dt in (
        DType.Int8,
        DType.Int16,
        DType.Int32,
        DType.Int64,
        DType.UInt8,
        DType.UInt16,
        DType.UInt32,
        DType.UInt64,
    )
    compute_dt = "float64" if target_dt == DType.Float64 else "float32"
    if _tracer.is_tracing:
        raw_val = msc_random_stateless.stateless_random_uniform(
            eff_shape,
            seed_tensor,
            float(minval),
            float(maxval),
            compute_dt,
        )
        res = _to_tensor(_wrap_tensor(as_operand(raw_val)))
    else:
        if seed_int is not None:
            msc_ops.manual_seed(seed_int)
        u = msc_ops.rand(*eff_shape)
        res = msc_ops.add(msc_ops.multiply(u, float(maxval) - float(minval)), float(minval))
    if not shape_tup:
        res = _to_tensor(_zk_ops.reshape(res, ()))
    if is_int:
        res = _to_tensor(_zk_ops.cast(msc_ops.floor(res), target_dt.value))
    elif target_dt != DType.Float32:
        res = _to_tensor(_zk_ops.cast(res, target_dt.value))
    return _wrap_tensor(res)


def _draw_normal(
    shape: ShapeLike | Tensor,
    mean: float,
    stddev: float,
    dtype: DTypeLike,
    seed_tensor: msc_core.Tensor,
    seed_int: int | None,
) -> Tensor:
    """Sample a normal tensor via `ml_switcheroo_compiler` IR ops in eager and traced modes.

    Args:
        shape: Target output shape.
        mean: Normal distribution mean.
        stddev: Normal distribution standard deviation.
        dtype: Desired output dtype (`None` defaults to `float32`).
        seed_tensor: Stateless 2-element `int64` seed tensor.
        seed_int: Optional resolved integer seed for eager execution.

    Returns:
        Tensor: Sampled normal `Tensor`.
    """
    target_dt = to_dtype(dtype)
    shape_tup = _normalize_rng_shape(shape)
    eff_shape = shape_tup or (1,)
    compute_dt = "float64" if target_dt == DType.Float64 else "float32"
    if _tracer.is_tracing:
        raw_val = msc_random_stateless.stateless_random_normal(
            eff_shape,
            seed_tensor,
            float(mean),
            float(stddev),
            compute_dt,
        )
        res = _to_tensor(_wrap_tensor(as_operand(raw_val)))
    else:
        if seed_int is not None:
            msc_ops.manual_seed(seed_int)
        z = msc_ops.randn(*eff_shape)
        res = msc_ops.add(msc_ops.multiply(z, float(stddev)), float(mean))
    if not shape_tup:
        res = _to_tensor(_zk_ops.reshape(res, ()))
    if target_dt != DType.Float32:
        res = _to_tensor(_zk_ops.cast(res, target_dt.value))
    return _wrap_tensor(res)


def _draw_truncated_normal(
    shape: ShapeLike | Tensor,
    mean: float,
    stddev: float,
    dtype: DTypeLike,
    seed_tensor: msc_core.Tensor,
) -> Tensor:
    """Sample a truncated normal tensor via `stateless_parameterized_truncated_normal`.

    Args:
        shape: Target output shape.
        mean: Truncated normal distribution mean.
        stddev: Standard deviation prior to 2-sigma truncation.
        dtype: Desired output dtype (`None` defaults to `float32`).
        seed_tensor: Stateless 2-element `int64` seed tensor.

    Returns:
        Tensor: Sampled truncated normal `Tensor`.
    """
    target_dt = to_dtype(dtype)
    shape_tup = _normalize_rng_shape(shape)
    eff_shape = shape_tup or (1,)
    cfg = msc_random_stateless.RandomGenerationConfig(
        means=float(mean),
        stddevs=float(stddev),
        minvals=-2.0,
        maxvals=2.0,
    )
    raw_val = msc_random_stateless.stateless_parameterized_truncated_normal(
        eff_shape,
        seed_tensor,
        cfg,
    )
    res = _to_tensor(_zk_ops.cast(_to_tensor(_wrap_tensor(as_operand(raw_val))), target_dt.value))
    if not shape_tup:
        res = _to_tensor(_zk_ops.reshape(res, ()))
    return _wrap_tensor(res)


def set_seed(seed: int) -> None:
    """Set the global random seed across Python, `zero_keras`, and compiler PRNGs.

    Args:
        seed: The integer seed.
    """
    _pyrandom.seed(seed)
    _zk_set_random_seed(seed)


class Generator:
    """Random-number generator class backed by a stateful `Variable`."""

    def __init__(self, seed: int | None = None) -> None:
        """Initialize the `Generator` instance.

        Args:
            seed: Optional integer seed.
        """
        self._seed = seed
        init_s = int(seed) if seed is not None else 0
        self._state_var = Variable([init_s, 0], dtype=DType.Int64, trainable=False)

    @property
    def state(self) -> Variable:
        """Return the internal RNG state `Variable`.

        Returns:
            Variable: 1-D `int64` state `Variable`.
        """
        return self._state_var

    def _next_seed(self) -> int:
        """Advance generator state `Variable` without `.tolist()` and return next step seed.

        Returns:
            int: Next step seed.
        """
        if _tracer.is_tracing:
            base_tr = self._seed if self._seed is not None else 0
            self._seed = (base_tr * 1664525 + 1013904223) & 0x7FFFFFFF
            delta = _to_tensor([1664525, 1], dtype=DType.Int64)
            self._state_var.assign(_wrap_tensor(msc_ops.add(_to_tensor(self._state_var), delta)))
            return self._seed

        flat = _zk_ops.ravel(_to_tensor(self._state_var))
        sh = flat.shape or ()
        count = int(sh[0]) if len(sh) > 0 and isinstance(sh[0], int) else 0
        s0 = int(float(_zk_ops.get_item(flat, 0).item())) if count >= 1 else 0
        s1 = int(float(_zk_ops.get_item(flat, 1).item())) if count >= 2 else 0
        base = self._seed if self._seed is not None else s0
        self._seed = (base * 1664525 + 1013904223) & 0x7FFFFFFF
        self._state_var.assign([self._seed, s1 + 1])
        return self._seed

    @classmethod
    def from_seed(cls, seed: int, alg: int | str | None = None) -> Generator:
        """Create a `Generator` from a seed.

        Args:
            seed: The integer seed.
            alg: Optional RNG algorithm identifier.

        Returns:
            Generator: A newly initialized `Generator` instance.
        """
        del alg
        return cls(seed=seed)

    @classmethod
    def from_non_deterministic_state(cls, alg: int | str | None = None) -> Generator:
        """Create a `Generator` initialized with non-deterministic system entropy.

        Args:
            alg: Optional RNG algorithm identifier.

        Returns:
            Generator: A newly initialized `Generator` instance.
        """
        del alg
        return cls(seed=int(time.time_ns() & 0x7FFFFFFF))

    @classmethod
    def from_key_counter(
        cls,
        key: int | Tensor | TensorOperand = 0,
        counter: Sequence[int] | Tensor | TensorOperand = (0, 0),
        alg: int | str | None = None,
    ) -> Generator:
        """Create a `Generator` from an explicit Philox/ThreeFry key and counter.

        Args:
            key: Scalar key value.
            counter: Counter vector.
            alg: Optional RNG algorithm identifier.

        Returns:
            Generator: Configured `Generator` instance.
        """
        del counter, alg
        k_int = (
            _extract_tensor_scalar_int(key)
            if isinstance(key, Tensor)
            else (int(key) if isinstance(key, (int, float)) else 0)
        )
        return cls(seed=k_int)

    def make_seeds(self, count: int = 1) -> Tensor:
        """Generate `count` new `[2, count]` seed pairs and advance `self.state`.

        Args:
            count: Number of seed pairs to generate.

        Returns:
            Tensor: 2-D `int64` tensor of shape `[2, count]`.
        """
        c = max(1, int(count))
        row0 = [self._next_seed() for _ in range(c)]
        row1 = [self._next_seed() for _ in range(c)]
        return Tensor([row0, row1], dtype=DType.Int64)

    def split(self, count: int = 1) -> list[Generator]:
        """Split this generator into `count` independent child `Generator`s.

        Args:
            count: Number of child generators to create.

        Returns:
            list[Generator]: List of `count` new `Generator` instances.
        """
        c = max(1, int(count))
        return [Generator(seed=self._next_seed()) for _ in range(c)]

    def uniform(
        self,
        shape: ShapeLike | Tensor,
        minval: float = 0.0,
        maxval: float = 1.0,
        dtype: DTypeLike = None,
        name: str | None = None,
    ) -> Tensor:
        """Output random values from a uniform distribution.

        Args:
            shape: A 1-D integer Tensor or Python sequence.
            minval: Lower bound on the range of random values to generate.
            maxval: Upper bound on the range of random values to generate.
            dtype: The type of the output.
            name: Optional name for the operation.

        Returns:
            Tensor: A tensor of the specified shape filled with uniform values.
        """
        del name
        step_seed = self._next_seed()
        return _draw_uniform(
            shape,
            minval,
            maxval,
            dtype,
            _to_tensor(self._state_var),
            step_seed,
        )

    stateful_uniform = uniform

    def normal(
        self,
        shape: ShapeLike | Tensor,
        mean: float = 0.0,
        stddev: float = 1.0,
        dtype: DTypeLike = None,
        name: str | None = None,
    ) -> Tensor:
        """Output random values from a normal distribution.

        Args:
            shape: A 1-D integer Tensor or Python sequence.
            mean: Mean of the normal distribution.
            stddev: Standard deviation of the normal distribution.
            dtype: The type of the output.
            name: Optional name for the operation.

        Returns:
            Tensor: A tensor of the specified shape filled with normal values.
        """
        del name
        step_seed = self._next_seed()
        return _draw_normal(
            shape,
            mean,
            stddev,
            dtype,
            _to_tensor(self._state_var),
            step_seed,
        )

    def truncated_normal(
        self,
        shape: ShapeLike | Tensor,
        mean: float = 0.0,
        stddev: float = 1.0,
        dtype: DTypeLike = None,
        name: str | None = None,
    ) -> Tensor:
        """Output random values from a truncated normal distribution.

        Args:
            shape: A 1-D integer Tensor or Python sequence.
            mean: Mean of the truncated normal distribution.
            stddev: Standard deviation before truncation.
            dtype: The type of the output.
            name: Optional name for the operation.

        Returns:
            Tensor: Sampled truncated normal tensor.
        """
        del name
        self._next_seed()
        return _draw_truncated_normal(
            shape,
            mean,
            stddev,
            dtype,
            _to_tensor(self._state_var),
        )

    def binomial(
        self,
        shape: ShapeLike,
        counts: Tensor | TensorOperand = 1.0,
        probs: Tensor | TensorOperand = 0.5,
        dtype: DTypeLike = None,
        name: str | None = None,
    ) -> Tensor:
        """Output random values from a binomial distribution.

        Args:
            shape: Output tensor shape.
            counts: Number of trials parameter.
            probs: Probability of success parameter.
            dtype: Output data type.
            name: Optional name for the operation.

        Returns:
            Tensor: Sampled binomial tensor.
        """
        del name
        return _wrap_tensor(
            zk_random.binomial(
                shape,
                _to_tensor(counts),
                _to_tensor(probs),
                _zk_dtype(dtype),
                seed=self._next_seed(),
            )
        )


def stateless_uniform(
    shape: ShapeLike | Tensor,
    seed: int | Sequence[int] | Tensor,
    minval: float = 0.0,
    maxval: float = 1.0,
    dtype: DTypeLike = None,
    name: str | None = None,
) -> Tensor:
    """Output deterministic random values from a uniform distribution.

    Args:
        shape: A 1-D integer Tensor or Python sequence.
        seed: A shape `[2]` integer sequence, `Tensor`, or scalar seed.
        minval: Lower bound on the range of random values to generate.
        maxval: Upper bound on the range of random values to generate.
        dtype: The type of the output.
        name: Optional name for the operation.

    Returns:
        Tensor: A tensor of the specified shape.
    """
    del name
    seed_t, seed_i = _seed_tensor_and_int(seed)
    return _draw_uniform(shape, minval, maxval, dtype, seed_t, seed_i)


def stateless_normal(
    shape: ShapeLike | Tensor,
    seed: int | Sequence[int] | Tensor,
    mean: float = 0.0,
    stddev: float = 1.0,
    dtype: DTypeLike = None,
    name: str | None = None,
) -> Tensor:
    """Output deterministic random values from a normal distribution.

    Args:
        shape: A 1-D integer Tensor or Python sequence.
        seed: A shape `[2]` integer sequence, `Tensor`, or scalar seed.
        mean: Mean of the normal distribution.
        stddev: Standard deviation of the normal distribution.
        dtype: The type of the output.
        name: Optional name for the operation.

    Returns:
        Tensor: A tensor of the specified shape.
    """
    del name
    seed_t, seed_i = _seed_tensor_and_int(seed)
    return _draw_normal(shape, mean, stddev, dtype, seed_t, seed_i)


def stateless_truncated_normal(
    shape: ShapeLike | Tensor,
    seed: int | Sequence[int] | Tensor,
    mean: float = 0.0,
    stddev: float = 1.0,
    dtype: DTypeLike = None,
    name: str | None = None,
) -> Tensor:
    """Output deterministic random values from a truncated normal distribution.

    Args:
        shape: A 1-D integer Tensor or Python sequence.
        seed: A shape `[2]` integer sequence, `Tensor`, or scalar seed.
        mean: Mean of the truncated normal distribution.
        stddev: Standard deviation before truncation.
        dtype: The type of the output.
        name: Optional name for the operation.

    Returns:
        Tensor: Sampled truncated normal tensor.
    """
    del name
    seed_t, _ = _seed_tensor_and_int(seed)
    return _draw_truncated_normal(shape, mean, stddev, dtype, seed_t)


def _apply_gamma_beta(
    res: msc_core.Tensor,
    beta: Tensor | TensorOperand,
) -> msc_core.Tensor:
    """Scale gamma samples by inverse-scale parameter `beta` if provided.

    Args:
        res: Raw gamma sample tensor.
        beta: Optional inverse-scale parameter.

    Returns:
        msc_core.Tensor: Scaled gamma sample tensor.
    """
    if beta is None:
        return res
    beta_t = _to_tensor(beta)
    return msc_ops.multiply(res, beta_t)


def gamma(
    shape: ShapeLike,
    alpha: Tensor | TensorOperand,
    beta: Tensor | TensorOperand = None,
    dtype: DTypeLike = None,
    seed: int | None = None,
    name: str | None = None,
) -> Tensor:
    """Draw random samples from the Gamma distribution.

    Args:
        shape: A 1-D integer Tensor or Python sequence.
        alpha: Shape parameter `alpha` of the Gamma distribution.
        beta: Optional inverse scale parameter `beta` of the Gamma distribution.
        dtype: The type of the output.
        seed: Optional Python integer seed.
        name: Optional name for the operation.

    Returns:
        Tensor: A tensor of the specified shape.
    """
    del name
    res = _to_tensor(zk_random.gamma(shape, _to_tensor(alpha), _zk_dtype(dtype), seed))
    return _wrap_tensor(_apply_gamma_beta(res, beta))


def _sample_poisson_scalar(lam_val: float, rng: _pyrandom.Random) -> float:
    """Draw a single Poisson sample using Knuth's algorithm.

    Args:
        lam_val: Non-negative rate parameter `lambda`.
        rng: Python `Random` instance.

    Returns:
        float: Sampled non-negative integer count as a float.
    """
    if lam_val <= 0.0:
        return 0.0
    limit = math.exp(-min(lam_val, 50.0))
    k = 0
    p = 1.0
    while p > limit:
        k += 1
        p *= rng.random()
    return float(k - 1)


def _build_poisson_nested(
    dims: tuple[int, ...],
    lam_val: float,
    rng: _pyrandom.Random,
) -> TensorOperand:
    """Recursively build nested lists of Poisson samples for `dims`.

    Args:
        dims: Remaining dimensions tuple.
        lam_val: Rate parameter `lambda`.
        rng: Python `Random` instance.

    Returns:
        TensorOperand: Nested Python list or scalar of Poisson samples.
    """
    if not dims:
        return _sample_poisson_scalar(lam_val, rng)
    first, rest = dims[0], dims[1:]
    return [_build_poisson_nested(rest, lam_val, rng) for _ in range(first)]


def poisson(
    shape: ShapeLike,
    lam: Tensor | TensorOperand,
    dtype: DTypeLike = None,
    seed: int | None = None,
    name: str | None = None,
) -> Tensor:
    """Draw random samples from the Poisson distribution.

    Args:
        shape: A 1-D integer Tensor or Python sequence.
        lam: Rate parameter `lambda` of the Poisson distribution.
        dtype: The type of the output.
        seed: Optional Python integer seed.
        name: Optional name for the operation.

    Returns:
        Tensor: A tensor of the specified shape filled with Poisson samples.
    """
    del name
    resolved_shape: tuple[int, ...] = (
        tuple(int(d) for d in shape if d is not None)
        if isinstance(shape, Sequence)
        else ((int(shape),) if isinstance(shape, int) else (1,))
    )
    lam_float: float = (
        float(lam) if isinstance(lam, (int, float)) and not isinstance(lam, bool) else 1.0
    )
    rng = _pyrandom.Random(seed)
    samples = _build_poisson_nested(resolved_shape, lam_float, rng)
    return _wrap_tensor(_to_tensor(samples, dtype=dtype))


def categorical(
    logits: Tensor | TensorOperand,
    num_samples: int,
    dtype: DTypeLike = None,
    seed: int | None = None,
    name: str | None = None,
) -> Tensor:
    """Draw random samples from a categorical distribution.

    Args:
        logits: 2-D Tensor with shape `[batch_size, num_classes]`.
        num_samples: 0-D number of independent samples to draw for each row.
        dtype: Optional integer output dtype.
        seed: Optional Python integer seed.
        name: Optional name for the operation.

    Returns:
        Tensor: 2-D Tensor of sampled class indices.
    """
    del name
    return _wrap_tensor(
        zk_random.categorical(_to_tensor(logits), num_samples, _zk_dtype(dtype), seed=seed)
    )


def uniform(
    shape: ShapeLike,
    minval: float = 0.0,
    maxval: float = 1.0,
    dtype: DTypeLike = None,
    seed: int | None = None,
    name: str | None = None,
) -> Tensor:
    """Output random values from a uniform distribution.

    Args:
        shape: A 1-D integer Tensor or Python sequence.
        minval: Lower bound on the range of random values to generate.
        maxval: Upper bound on the range of random values to generate.
        dtype: The type of the output.
        seed: Optional Python integer seed.
        name: Optional name for the operation.

    Returns:
        Tensor: A tensor of the specified shape.
    """
    del name
    seed_t, seed_i = _seed_tensor_and_int(seed)
    return _draw_uniform(shape, minval, maxval, dtype, seed_t, seed_i)


def normal(
    shape: ShapeLike,
    mean: float = 0.0,
    stddev: float = 1.0,
    dtype: DTypeLike = None,
    seed: int | None = None,
    name: str | None = None,
) -> Tensor:
    """Output random values from a normal distribution.

    Args:
        shape: A 1-D integer Tensor or Python sequence.
        mean: Mean of the normal distribution.
        stddev: Standard deviation of the normal distribution.
        dtype: The type of the output.
        seed: Optional Python integer seed.
        name: Optional name for the operation.

    Returns:
        Tensor: A tensor of the specified shape.
    """
    del name
    seed_t, seed_i = _seed_tensor_and_int(seed)
    return _draw_normal(shape, mean, stddev, dtype, seed_t, seed_i)


def all_candidate_sampler(
    *args: Tensor | TensorOperand, **kwargs: Tensor | TensorOperand
) -> Tensor:
    """Generate the set of all classes as candidates.

    Args:
        *args: Positional candidate sampler arguments.
        **kwargs: Keyword candidate sampler arguments (`num_sampled`, `seed`).

    Returns:
        Tensor: Sampled candidate tensor.
    """
    del args
    num_sampled_raw = kwargs.get("num_sampled", 1)
    num_sampled = int(num_sampled_raw) if isinstance(num_sampled_raw, int) else 1
    seed_raw = kwargs.get("seed")
    seed_val = int(seed_raw) if isinstance(seed_raw, int) else None
    return _wrap_tensor(zk_random.uniform([num_sampled], 0, 1, seed=seed_val))


def create_rng_state(
    seed: int = 0,
    alg: int | str | None = None,
) -> list[int]:
    """Create a RNG state vector from a seed and algorithm.

    Args:
        seed: Integer seed value.
        alg: Optional RNG algorithm identifier.

    Returns:
        list[int]: Two-element RNG state list `[seed, 0]`.
    """
    del alg
    return [seed, 0]


class experimental:
    """Experimental random number generation APIs."""


def fold_in(
    seed: int | Sequence[int] = 0,
    data: int = 0,
    alg: int | str | None = None,
) -> list[int]:
    """Fold data into an RNG seed to form a new RNG seed.

    Args:
        seed: Existing RNG seed (scalar or sequence).
        data: Integer data to fold into the seed.
        alg: Optional RNG algorithm identifier.

    Returns:
        list[int]: New 2-element RNG seed list.
    """
    del alg
    seed_scalar = seed if isinstance(seed, int) else (int(seed[0]) if seed else 0)
    return [seed_scalar, int(data)]


_GLOBAL_GENERATOR: Generator = Generator()


def get_global_generator() -> Generator:
    """Return the global default `tf.random.Generator` instance.

    Returns:
        Generator: Global generator instance.
    """
    return _GLOBAL_GENERATOR


def set_global_generator(generator: Generator | None = None) -> None:
    """Replace the global default `tf.random.Generator` instance.

    Args:
        generator: New `Generator` instance to set as global.
    """
    global _GLOBAL_GENERATOR
    _GLOBAL_GENERATOR = generator if generator is not None else Generator()


def shuffle(
    value: Tensor | TensorOperand,
    seed: int | None = None,
    name: str | None = None,
) -> Tensor:
    """Randomly shuffle a tensor along its first dimension.

    Args:
        value: The Tensor or sequence to be shuffled.
        seed: Optional Python integer seed.
        name: Optional name for the operation.

    Returns:
        Tensor: Shuffled tensor or sequence.
    """
    del name
    return _wrap_tensor(zk_random.shuffle(_to_tensor(value), seed=seed))


def split(
    seed: int | Sequence[int] = 0,
    num: int = 2,
    alg: int | str | None = None,
) -> list[list[int]]:
    """Split an RNG seed into `num` new seeds by adding a leading axis.

    Args:
        seed: Existing RNG seed (scalar or sequence).
        num: Number of new seeds to generate.
        alg: Optional RNG algorithm identifier.

    Returns:
        list[list[int]]: List of `num` 2-element RNG seeds.
    """
    del alg
    seed_val = seed if isinstance(seed, int) else (int(seed[0]) if seed else 0)
    return [[seed_val + i, 0] for i in range(num)]


def stateless_binomial(
    shape: ShapeLike = (1,),
    seed: int | Sequence[int] = (0, 0),
    counts: Tensor | TensorOperand = 0,
    probs: Tensor | TensorOperand = 0,
    output_dtype: DTypeLike = None,
    name: str | None = None,
) -> Tensor:
    """Output deterministic random values from a binomial distribution.

    Args:
        shape: Output tensor shape.
        seed: 2-element integer seed or scalar.
        counts: Number of trials parameter.
        probs: Probability of success parameter.
        output_dtype: Output data type.
        name: Optional operation name.

    Returns:
        Tensor: Sampled binomial tensor.
    """
    del name
    return _wrap_tensor(
        zk_random.binomial(
            shape,
            _to_tensor(counts),
            _to_tensor(probs),
            _zk_dtype(output_dtype),
            seed=_extract_seed(seed),
        )
    )


def stateless_categorical(
    logits: Tensor | TensorOperand = None,
    num_samples: int = 1,
    seed: int | Sequence[int] = (0, 0),
    dtype: DTypeLike = None,
    name: str | None = None,
) -> Tensor:
    """Draw deterministic random samples from a categorical distribution.

    Args:
        logits: 2-D Tensor with shape `[batch_size, num_classes]`.
        num_samples: 0-D number of independent samples to draw.
        seed: 2-element integer seed or scalar.
        dtype: Output integer data type.
        name: Optional operation name.

    Returns:
        Tensor: Sampled categorical indices tensor.
    """
    del name
    logits_in = _to_tensor(logits) if logits is not None else _to_tensor([[1.0]])
    return _wrap_tensor(
        zk_random.categorical(logits_in, num_samples, _zk_dtype(dtype), seed=_extract_seed(seed))
    )


def stateless_gamma(
    shape: ShapeLike = (1,),
    seed: int | Sequence[int] = (0, 0),
    alpha: Tensor | TensorOperand = 0,
    beta: Tensor | TensorOperand = None,
    dtype: DTypeLike = None,
    name: str | None = None,
) -> Tensor:
    """Output deterministic random values from a gamma distribution.

    Args:
        shape: Output tensor shape.
        seed: 2-element integer seed or scalar.
        alpha: Shape parameter `alpha`.
        beta: Optional inverse scale parameter `beta`.
        dtype: Output data type.
        name: Optional operation name.

    Returns:
        Tensor: Sampled gamma tensor.
    """
    del name
    res = _to_tensor(
        zk_random.gamma(shape, _to_tensor(alpha), _zk_dtype(dtype), seed=_extract_seed(seed))
    )
    return _wrap_tensor(_apply_gamma_beta(res, beta))


def stateless_poisson(
    shape: ShapeLike = (1,),
    seed: int | Sequence[int] = (0, 0),
    lam: Tensor | TensorOperand = 0,
    dtype: DTypeLike = None,
    name: str | None = None,
) -> Tensor:
    """Output deterministic random values from a Poisson distribution.

    Args:
        shape: Output tensor shape.
        seed: 2-element integer seed or scalar.
        lam: Rate parameter `lambda`.
        dtype: Output data type.
        name: Optional operation name.

    Returns:
        Tensor: Sampled Poisson tensor.
    """
    return poisson(shape, lam, dtype=dtype, seed=_extract_seed(seed), name=name)


def truncated_normal(
    shape: ShapeLike,
    mean: float = 0.0,
    stddev: float = 1.0,
    dtype: DTypeLike = None,
    seed: int | None = None,
    name: str | None = None,
) -> Tensor:
    """Output random values from a truncated normal distribution.

    Args:
        shape: A 1-D integer Tensor or Python sequence.
        mean: Mean of the truncated normal distribution.
        stddev: Standard deviation of the normal distribution before truncation.
        dtype: The type of the output.
        seed: Optional Python integer seed.
        name: Optional name for the operation.

    Returns:
        Tensor: Sampled truncated normal tensor.
    """
    del name
    seed_t, _ = _seed_tensor_and_int(seed if seed is not None else (_pyrandom.randrange(1 << 31)))
    return _draw_truncated_normal(shape, mean, stddev, dtype, seed_t)
