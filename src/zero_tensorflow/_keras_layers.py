"""`TfTensor`-preserving `ztf.keras.layers` namespace bridging `zero_keras.layers` to `zero_tensorflow.Tensor`."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Literal, overload

from zero_tensorflow._typing import (
    TensorOperand,
    as_operand,
    ensure_tensor_compatible,
)
from zero_tensorflow.array_ops import convert_to_tensor
from zero_tensorflow.core_tensor import Tensor, _to_tensor

from ml_switcheroo_compiler.core.tensor import Tensor as CompilerTensor
from zero_keras import activations as _zk_activations
from zero_keras import ops as ops
from zero_keras.core_layers import (
    DTypePolicy,
    Input,
    Layer,
    Wrapper,
)
from zero_keras.core_layers import (
    NestedTensorLike as _ZkNestedTensorLike,
)
from zero_keras.layers import activations as _zk_layer_activations
from zero_keras.layers import attention as _zk_layer_attention
from zero_keras.layers import convolution as _zk_layer_convolution
from zero_keras.layers import core as _zk_layer_core
from zero_keras.layers import misc as _zk_layer_misc
from zero_keras.layers import normalization as _zk_layer_normalization
from zero_keras.layers.activations import (
    ELU,
    LeakyReLU,
    PReLU,
    Softmax,
    ThresholdedReLU,
)
from zero_keras.layers.attention import (
    AdditiveAttention,
    Attention,
)
from zero_keras.layers.convolution import (
    Conv1D,
    Conv1DTranspose,
    Conv2DTranspose,
    Conv3D,
    Conv3DTranspose,
    Cropping1D,
    Cropping2D,
    Cropping3D,
    DepthwiseConv1D,
    DepthwiseConv2D,
    SeparableConv1D,
    SeparableConv2D,
    UpSampling1D,
    UpSampling2D,
    UpSampling3D,
    ZeroPadding1D,
    ZeroPadding2D,
    ZeroPadding3D,
)
from zero_keras.layers.core import (
    Dropout,
    Identity,
    InputLayer,
    InputSpec,
    Lambda,
    Masking,
    Permute,
    RepeatVector,
    Reshape,
)
from zero_keras.layers.merging import (
    Add,
    Average,
    Concatenate,
    Dot,
    Maximum,
    Minimum,
    Multiply,
    Subtract,
    add,
    average,
    concatenate,
    dot,
    maximum,
    minimum,
    multiply,
    subtract,
)
from zero_keras.layers.misc import (
    EinsumDense,
    FlaxLayer,
    JaxLayer,
    Pipeline,
    ReversibleEmbedding,
    TFSMLayer,
    TimeDistributed,
    TorchModuleWrapper,
    deserialize,
    serialize,
)
from zero_keras.layers.normalization import (
    GroupNormalization,
    SpectralNormalization,
    UnitNormalization,
)
from zero_keras.layers.pooling import (
    AdaptiveAveragePooling1D,
    AdaptiveAveragePooling2D,
    AdaptiveAveragePooling3D,
    AdaptiveMaxPooling1D,
    AdaptiveMaxPooling2D,
    AdaptiveMaxPooling3D,
    AveragePooling1D,
    AveragePooling2D,
    AveragePooling3D,
    GlobalAveragePooling1D,
    GlobalAveragePooling2D,
    GlobalAveragePooling3D,
    GlobalMaxPooling1D,
    GlobalMaxPooling2D,
    GlobalMaxPooling3D,
    MaxPooling1D,
    MaxPooling2D,
    MaxPooling3D,
)
from zero_keras.layers.preprocessing import (
    AugMix,
    AutoContrast,
    CategoryEncoding,
    CenterCrop,
    ContrastLimitedAdaptiveHistogramEqualization,
    CutMix,
    Discretization,
    Equalization,
    HashedCrossing,
    Hashing,
    IntegerLookup,
    MaxNumBoundingBoxes,
    MelSpectrogram,
    MixUp,
    Mosaic,
    Normalization,
    RandAugment,
    RandomBrightness,
    RandomColorDegeneration,
    RandomColorJitter,
    RandomContrast,
    RandomCrop,
    RandomElasticTransform,
    RandomErasing,
    RandomFlip,
    RandomGaussianBlur,
    RandomGrayscale,
    RandomHeight,
    RandomHue,
    RandomInvert,
    RandomPerspective,
    RandomPosterization,
    RandomRotation,
    RandomSaturation,
    RandomSharpness,
    RandomShear,
    RandomTranslation,
    RandomWidth,
    RandomZoom,
    Rescaling,
    Resizing,
    Solarization,
    STFTSpectrogram,
    StringLookup,
    TextVectorization,
)
from zero_keras.layers.regularization import (
    ActivityRegularization,
    AlphaDropout,
    GaussianDropout,
    GaussianNoise,
    SpatialDropout1D,
    SpatialDropout2D,
    SpatialDropout3D,
)
from zero_keras.layers.rnn import (
    GRU,
    LSTM,
    RNN,
    Bidirectional,
    ConvLSTM1D,
    ConvLSTM2D,
    ConvLSTM3D,
    ConvLSTMCell,
    GRUCell,
    LSTMCell,
    SimpleRNN,
    SimpleRNNCell,
    StackedRNNCells,
)
from zero_keras.saving.registry import register_classes
from zero_keras.tensors import KerasTensor
from zero_keras.tensors import Variable as KerasVariable
from zero_keras.types import (
    ConfigDict,
)
from zero_keras.types import (
    ConfigValue as _ZkConfigValue,
)
from zero_keras.types import (
    SupportsCall as _ZkSupportsCall,
)
from zero_keras.types import (
    SupportsShapeAndDType as _ZkSupportsShapeAndDType,
)
from zero_keras.types import (
    SymbolicTensorProtocol as _ZkSymbolicTensorProtocol,
)
from zero_keras.types import (
    TensorLike as _ZkTensorLike,
)
from zero_keras.types import (
    VariableCarrierProtocol as _ZkVariableCarrierProtocol,
)


def _unwrap_pos_for_keras(
    val: Tensor | TensorOperand | _ZkConfigValue | _ZkTensorLike,
) -> _ZkTensorLike:
    """Unwrap a positional `zero_tensorflow.Tensor` or operand into a `zero_keras` `TensorLike`.

    Args:
        val: Input `Tensor`, `Variable`, sequence, or scalar operand.

    Returns:
        _ZkTensorLike: Unwrapped compiler or Keras tensor value.
    """
    if isinstance(val, Tensor):
        return _to_tensor(val)
    if isinstance(
        val,
        (
            CompilerTensor,
            KerasTensor,
            KerasVariable,
            _ZkSymbolicTensorProtocol,
            _ZkVariableCarrierProtocol,
            _ZkSupportsShapeAndDType,
            int,
            float,
            bool,
            complex,
            bytes,
        ),
    ):
        return val
    if isinstance(val, Sequence) and not isinstance(val, (str, bytes)):
        return [_unwrap_pos_for_keras(item) for item in val]
    if val is None or isinstance(val, (str, dict, _ZkSupportsCall)):
        return 0.0
    return _to_tensor(val)


def _unwrap_nested_for_keras(
    val: Tensor | TensorOperand | _ZkNestedTensorLike,
) -> _ZkNestedTensorLike:
    """Unwrap a primary layer input (`Tensor`, sequence, mapping, or `None`) for `zero_keras`.

    Args:
        val: Primary input tensor or nested structure passed to a layer `__call__`.

    Returns:
        _ZkNestedTensorLike: Unwrapped nested tensor input accepted by `zero_keras.Layer.__call__`.
    """
    if val is None:
        return None
    if isinstance(val, Mapping):
        return {str(k): _unwrap_pos_for_keras(v) for k, v in val.items()}
    if isinstance(val, tuple):
        return tuple(_unwrap_pos_for_keras(item) for item in val)
    if isinstance(val, list):
        return [_unwrap_pos_for_keras(item) for item in val]
    return _unwrap_pos_for_keras(val)


def _unwrap_kw_for_keras(
    val: Tensor | TensorOperand | _ZkConfigValue | _ZkTensorLike,
) -> _ZkConfigValue | _ZkTensorLike:
    """Unwrap `zero_tensorflow.Tensor` keyword arguments while preserving scalar/config options.

    Args:
        val: Keyword argument value supplied to a layer `__call__`.

    Returns:
        _ZkConfigValue | _ZkTensorLike: Unwrapped keyword argument value.
    """
    if isinstance(val, Tensor):
        return _to_tensor(val)
    if val is None or isinstance(
        val,
        (
            str,
            int,
            float,
            bool,
            complex,
            bytes,
            dict,
            CompilerTensor,
            KerasTensor,
            KerasVariable,
            _ZkSymbolicTensorProtocol,
            _ZkVariableCarrierProtocol,
            _ZkSupportsShapeAndDType,
            _ZkSupportsCall,
        ),
    ):
        return val
    if isinstance(val, Sequence):
        return [_unwrap_pos_for_keras(item) for item in val]
    return _to_tensor(val)


def _wrap_keras_tensor_output(raw: _ZkTensorLike) -> Tensor:
    """Wrap an `EvaluatedTensor` or `zero_keras` `TensorLike` output into a `zero_tensorflow.Tensor`.

    Args:
        raw: Output tensor value returned by `zero_keras.Layer.__call__`.

    Returns:
        Tensor: Wrapped `zero_tensorflow.Tensor` via `convert_to_tensor`.
    """
    if isinstance(raw, CompilerTensor):
        return convert_to_tensor(raw)
    return convert_to_tensor(ensure_tensor_compatible(as_operand(raw)))


class _TfTensorLayerMixin(Layer):
    """Mixin adapting single-tensor `zero_keras` layers to accept and return `zero_tensorflow.Tensor`."""

    def __call__(
        self,
        inputs: Tensor | TensorOperand | _ZkNestedTensorLike,
        *args: Tensor | TensorOperand | _ZkTensorLike,
        **kwargs: Tensor | TensorOperand | _ZkConfigValue | _ZkTensorLike,
    ) -> Tensor:
        """Execute the underlying `zero_keras` layer and wrap its output into `zero_tensorflow.Tensor`.

        Args:
            inputs: Input `zero_tensorflow.Tensor` or nested tensor operand.
            *args: Additional positional tensor or scalar arguments.
            **kwargs: Additional keyword arguments (e.g., `training`, `mask`, `start_index`).

        Returns:
            Tensor: Resulting `zero_tensorflow.Tensor`.
        """
        k_inputs = _unwrap_nested_for_keras(inputs)
        k_args = tuple(_unwrap_pos_for_keras(a) for a in args)
        k_kwargs = {k: _unwrap_kw_for_keras(v) for k, v in kwargs.items()}
        raw_out = super().__call__(k_inputs, *k_args, **k_kwargs)
        return _wrap_keras_tensor_output(raw_out)


class _TfAttentionLayerMixin(Layer):
    """Mixin adapting multi-head / grouped-query attention layers to return `zero_tensorflow.Tensor`."""

    @overload
    def __call__(
        self,
        inputs: Tensor | TensorOperand | _ZkNestedTensorLike,
        value: Tensor | TensorOperand | _ZkConfigValue | _ZkTensorLike = None,
        key: Tensor | TensorOperand | _ZkConfigValue | _ZkTensorLike = None,
        *,
        attention_mask: Tensor | TensorOperand | _ZkConfigValue | _ZkTensorLike = None,
        return_attention_scores: Literal[False] = False,
        training: bool | Tensor | TensorOperand | _ZkConfigValue | _ZkTensorLike | None = None,
        use_causal_mask: bool | Tensor | TensorOperand | _ZkConfigValue | _ZkTensorLike = False,
        **kwargs: Tensor | TensorOperand | _ZkConfigValue | _ZkTensorLike,
    ) -> Tensor:
        """Execute attention returning only the primary `Tensor` output.

        Args:
            inputs: Query tensor `(B, T, D)`.
            value: Optional value tensor `(B, S, D)`; defaults to `inputs`.
            key: Optional key tensor `(B, S, D)`; defaults to `value`.
            attention_mask: Optional attention mask tensor.
            return_attention_scores: `False` to return only `attention_output`.
            training: Optional boolean training mode flag.
            use_causal_mask: Whether to apply a causal lower-triangular mask.
            **kwargs: Additional keyword arguments.

        Returns:
            Tensor: Attention output `Tensor` `(B, T, E)`.
        """

    @overload
    def __call__(
        self,
        inputs: Tensor | TensorOperand | _ZkNestedTensorLike,
        value: Tensor | TensorOperand | _ZkConfigValue | _ZkTensorLike = None,
        key: Tensor | TensorOperand | _ZkConfigValue | _ZkTensorLike = None,
        *,
        attention_mask: Tensor | TensorOperand | _ZkConfigValue | _ZkTensorLike = None,
        return_attention_scores: Literal[True],
        training: bool | Tensor | TensorOperand | _ZkConfigValue | _ZkTensorLike | None = None,
        use_causal_mask: bool | Tensor | TensorOperand | _ZkConfigValue | _ZkTensorLike = False,
        **kwargs: Tensor | TensorOperand | _ZkConfigValue | _ZkTensorLike,
    ) -> tuple[Tensor, Tensor]:
        """Execute attention returning `(attention_output, attention_scores)` `Tensor` pair.

        Args:
            inputs: Query tensor `(B, T, D)`.
            value: Optional value tensor `(B, S, D)`; defaults to `inputs`.
            key: Optional key tensor `(B, S, D)`; defaults to `value`.
            attention_mask: Optional attention mask tensor.
            return_attention_scores: `True` to return `(attention_output, attention_scores)`.
            training: Optional boolean training mode flag.
            use_causal_mask: Whether to apply a causal lower-triangular mask.
            **kwargs: Additional keyword arguments.

        Returns:
            tuple[Tensor, Tensor]: `(attention_output, attention_scores)` `Tensor` tuple.
        """

    @overload
    def __call__(
        self,
        inputs: Tensor | TensorOperand | _ZkNestedTensorLike,
        *args: Tensor | TensorOperand | _ZkConfigValue | _ZkTensorLike,
        **kwargs: Tensor | TensorOperand | _ZkConfigValue | _ZkTensorLike,
    ) -> Tensor | tuple[Tensor, Tensor]:
        """Execute attention with general positional and keyword arguments.

        Args:
            inputs: Query tensor `(B, T, D)`.
            *args: Optional positional `(value, key, ...)` arguments.
            **kwargs: Optional keyword arguments.

        Returns:
            Tensor | tuple[Tensor, Tensor]: Attention output `Tensor` or `(output, scores)` tuple.
        """

    def __call__(
        self,
        inputs: Tensor | TensorOperand | _ZkNestedTensorLike,
        *args: Tensor | TensorOperand | _ZkConfigValue | _ZkTensorLike,
        **kwargs: Tensor | TensorOperand | _ZkConfigValue | _ZkTensorLike,
    ) -> Tensor | tuple[Tensor, Tensor]:
        """Execute the underlying attention layer and wrap output tensor(s) as `Tensor`.

        Args:
            inputs: Query `Tensor` `(B, T, D)`.
            *args: Optional positional `(value, key, ...)` arguments.
            **kwargs: Optional keyword arguments (`value`, `key`, `attention_mask`, `training`,
                `use_causal_mask`, `return_attention_scores`).

        Returns:
            Tensor | tuple[Tensor, Tensor]: Wrapped output `Tensor`, or `(output, scores)` tuple
                when `return_attention_scores=True`.
        """
        k_inputs = _unwrap_nested_for_keras(inputs)
        k_args = tuple(_unwrap_pos_for_keras(a) for a in args)
        k_kwargs = {k: _unwrap_kw_for_keras(v) for k, v in kwargs.items()}
        raw_out = super().__call__(k_inputs, *k_args, **k_kwargs)
        if isinstance(raw_out, tuple) and len(raw_out) == 2:
            return (
                _wrap_keras_tensor_output(raw_out[0]),
                _wrap_keras_tensor_output(raw_out[1]),
            )
        return _wrap_keras_tensor_output(raw_out)


class Dense(_TfTensorLayerMixin, _zk_layer_core.Dense):
    """`TfTensor`-returning densely-connected neural network layer (`ztf.keras.layers.Dense`)."""


class TernaryDense(_TfTensorLayerMixin, _zk_layer_core.TernaryDense):
    """`TfTensor`-returning BitNet b1.58 ternary dense layer (`ztf.keras.layers.TernaryDense`)."""


class Conv2D(_TfTensorLayerMixin, _zk_layer_convolution.Conv2D):
    """`TfTensor`-returning 2-D spatial convolution layer (`ztf.keras.layers.Conv2D`)."""


class Embedding(_TfTensorLayerMixin, _zk_layer_misc.Embedding):
    """`TfTensor`-returning token embedding lookup layer (`ztf.keras.layers.Embedding`)."""


class BatchNormalization(_TfTensorLayerMixin, _zk_layer_normalization.BatchNormalization):
    """`TfTensor`-returning batch normalization layer (`ztf.keras.layers.BatchNormalization`)."""


class LayerNormalization(_TfTensorLayerMixin, _zk_layer_normalization.LayerNormalization):
    """`TfTensor`-returning layer normalization layer (`ztf.keras.layers.LayerNormalization`)."""


class RMSNormalization(_TfTensorLayerMixin, _zk_layer_normalization.RMSNormalization):
    """`TfTensor`-returning root-mean-square normalization layer (`ztf.keras.layers.RMSNormalization`)."""


class MultiHeadAttention(_TfAttentionLayerMixin, _zk_layer_attention.MultiHeadAttention):
    """`TfTensor`-returning multi-head scaled dot-product attention layer."""


class GroupQueryAttention(_TfAttentionLayerMixin, _zk_layer_attention.GroupQueryAttention):
    """`TfTensor`-returning grouped-query attention layer with QK-RMSNorm, RoPE, and causal buffer support."""


GroupedQueryAttention = GroupQueryAttention


class RotaryEmbedding(_TfTensorLayerMixin, _zk_layer_attention.RotaryEmbedding):
    """`TfTensor`-returning rotary positional embedding (RoPE) layer with buffer-backed trig caches."""


class Flatten(_TfTensorLayerMixin, _zk_layer_core.Flatten):
    """`TfTensor`-returning spatial flattening layer (`ztf.keras.layers.Flatten`)."""


class ReLU(_TfTensorLayerMixin, _zk_layer_activations.ReLU):
    """`TfTensor`-returning Rectified Linear Unit activation layer (`ztf.keras.layers.ReLU`)."""


class Activation(_TfTensorLayerMixin, _zk_layer_activations.Activation):
    """`TfTensor`-returning generic activation wrapper layer (`ztf.keras.layers.Activation`)."""


class GELU(_TfTensorLayerMixin, Layer):
    """`TfTensor`-returning Gaussian Error Linear Unit activation layer (`ztf.keras.layers.GELU`)."""

    def __init__(
        self,
        approximate: bool = False,
        **kwargs: _ZkConfigValue | _ZkTensorLike | DTypePolicy,
    ) -> None:
        """Initialize the `GELU` activation layer.

        Args:
            approximate: Whether to use the `tanh`-based GELU approximation. Defaults to `False`.
            **kwargs: Base layer keyword arguments (`name`, `dtype`, `trainable`).
        """
        super().__init__(**kwargs)
        self.approximate: bool = bool(approximate)

    def get_config(self) -> ConfigDict:
        """Return the serializable configuration dictionary for `GELU`.

        Returns:
            ConfigDict: Layer configuration dictionary including `approximate`.
        """
        config = super().get_config()
        config["approximate"] = self.approximate
        return config

    def call(
        self,
        inputs: _ZkNestedTensorLike,
        *args: _ZkTensorLike,
        **kwargs: _ZkConfigValue | _ZkTensorLike,
    ) -> _ZkTensorLike:
        """Apply Gaussian Error Linear Unit activation to `inputs`.

        Args:
            inputs: Input tensor.
            *args: Additional positional arguments.
            **kwargs: Additional keyword arguments.

        Returns:
            _ZkTensorLike: GELU-activated tensor.
        """
        del args, kwargs
        narrowed: _ZkTensorLike = 0.0 if isinstance(inputs, Mapping) or inputs is None else inputs
        return _zk_activations.gelu(narrowed, approximate=self.approximate)


Convolution1D = Conv1D
Convolution2D = Conv2D
Convolution3D = Conv3D
Convolution1DTranspose = Conv1DTranspose
Convolution2DTranspose = Conv2DTranspose
Convolution3DTranspose = Conv3DTranspose

AvgPool1D = AveragePooling1D
AvgPool2D = AveragePooling2D
AvgPool3D = AveragePooling3D
GlobalAvgPool1D = GlobalAveragePooling1D
GlobalAvgPool2D = GlobalAveragePooling2D
GlobalAvgPool3D = GlobalAveragePooling3D
GlobalMaxPool1D = GlobalMaxPooling1D
GlobalMaxPool2D = GlobalMaxPooling2D
GlobalMaxPool3D = GlobalMaxPooling3D
MaxPool1D = MaxPooling1D
MaxPool2D = MaxPooling2D
MaxPool3D = MaxPooling3D
SeparableConvolution1D = SeparableConv1D
SeparableConvolution2D = SeparableConv2D

LAYER_REGISTRY: dict[str, type[Layer]] = {
    "Activation": Activation,
    "ActivityRegularization": ActivityRegularization,
    "AdaptiveAveragePooling1D": AdaptiveAveragePooling1D,
    "AdaptiveAveragePooling2D": AdaptiveAveragePooling2D,
    "AdaptiveAveragePooling3D": AdaptiveAveragePooling3D,
    "AdaptiveMaxPooling1D": AdaptiveMaxPooling1D,
    "AdaptiveMaxPooling2D": AdaptiveMaxPooling2D,
    "AdaptiveMaxPooling3D": AdaptiveMaxPooling3D,
    "Add": Add,
    "AdditiveAttention": AdditiveAttention,
    "AlphaDropout": AlphaDropout,
    "Attention": Attention,
    "AugMix": AugMix,
    "AutoContrast": AutoContrast,
    "Average": Average,
    "AveragePooling1D": AveragePooling1D,
    "AveragePooling2D": AveragePooling2D,
    "AveragePooling3D": AveragePooling3D,
    "AvgPool1D": AvgPool1D,
    "AvgPool2D": AvgPool2D,
    "AvgPool3D": AvgPool3D,
    "BatchNormalization": BatchNormalization,
    "Bidirectional": Bidirectional,
    "CategoryEncoding": CategoryEncoding,
    "CenterCrop": CenterCrop,
    "Concatenate": Concatenate,
    "ContrastLimitedAdaptiveHistogramEqualization": ContrastLimitedAdaptiveHistogramEqualization,
    "Conv1D": Conv1D,
    "Conv1DTranspose": Conv1DTranspose,
    "Conv2D": Conv2D,
    "Conv2DTranspose": Conv2DTranspose,
    "Conv3D": Conv3D,
    "Conv3DTranspose": Conv3DTranspose,
    "ConvLSTM1D": ConvLSTM1D,
    "ConvLSTM2D": ConvLSTM2D,
    "ConvLSTM3D": ConvLSTM3D,
    "ConvLSTMCell": ConvLSTMCell,
    "Convolution1D": Convolution1D,
    "Convolution1DTranspose": Convolution1DTranspose,
    "Convolution2D": Convolution2D,
    "Convolution2DTranspose": Convolution2DTranspose,
    "Convolution3D": Convolution3D,
    "Convolution3DTranspose": Convolution3DTranspose,
    "Cropping1D": Cropping1D,
    "Cropping2D": Cropping2D,
    "Cropping3D": Cropping3D,
    "CutMix": CutMix,
    "Dense": Dense,
    "DepthwiseConv1D": DepthwiseConv1D,
    "DepthwiseConv2D": DepthwiseConv2D,
    "Discretization": Discretization,
    "Dot": Dot,
    "Dropout": Dropout,
    "ELU": ELU,
    "EinsumDense": EinsumDense,
    "Embedding": Embedding,
    "Equalization": Equalization,
    "Flatten": Flatten,
    "FlaxLayer": FlaxLayer,
    "GELU": GELU,
    "GRU": GRU,
    "GRUCell": GRUCell,
    "GaussianDropout": GaussianDropout,
    "GaussianNoise": GaussianNoise,
    "GlobalAveragePooling1D": GlobalAveragePooling1D,
    "GlobalAveragePooling2D": GlobalAveragePooling2D,
    "GlobalAveragePooling3D": GlobalAveragePooling3D,
    "GlobalAvgPool1D": GlobalAvgPool1D,
    "GlobalAvgPool2D": GlobalAvgPool2D,
    "GlobalAvgPool3D": GlobalAvgPool3D,
    "GlobalMaxPool1D": GlobalMaxPool1D,
    "GlobalMaxPool2D": GlobalMaxPool2D,
    "GlobalMaxPool3D": GlobalMaxPool3D,
    "GlobalMaxPooling1D": GlobalMaxPooling1D,
    "GlobalMaxPooling2D": GlobalMaxPooling2D,
    "GlobalMaxPooling3D": GlobalMaxPooling3D,
    "GroupNormalization": GroupNormalization,
    "GroupQueryAttention": GroupQueryAttention,
    "GroupedQueryAttention": GroupedQueryAttention,
    "HashedCrossing": HashedCrossing,
    "Hashing": Hashing,
    "Identity": Identity,
    "InputLayer": InputLayer,
    "IntegerLookup": IntegerLookup,
    "JaxLayer": JaxLayer,
    "LSTM": LSTM,
    "LSTMCell": LSTMCell,
    "Lambda": Lambda,
    "Layer": Layer,
    "LayerNormalization": LayerNormalization,
    "LeakyReLU": LeakyReLU,
    "Masking": Masking,
    "MaxNumBoundingBoxes": MaxNumBoundingBoxes,
    "MaxPool1D": MaxPool1D,
    "MaxPool2D": MaxPool2D,
    "MaxPool3D": MaxPool3D,
    "MaxPooling1D": MaxPooling1D,
    "MaxPooling2D": MaxPooling2D,
    "MaxPooling3D": MaxPooling3D,
    "Maximum": Maximum,
    "MelSpectrogram": MelSpectrogram,
    "Minimum": Minimum,
    "MixUp": MixUp,
    "Mosaic": Mosaic,
    "MultiHeadAttention": MultiHeadAttention,
    "Multiply": Multiply,
    "Normalization": Normalization,
    "PReLU": PReLU,
    "Permute": Permute,
    "Pipeline": Pipeline,
    "RMSNormalization": RMSNormalization,
    "RNN": RNN,
    "RandAugment": RandAugment,
    "RandomBrightness": RandomBrightness,
    "RandomColorDegeneration": RandomColorDegeneration,
    "RandomColorJitter": RandomColorJitter,
    "RandomContrast": RandomContrast,
    "RandomCrop": RandomCrop,
    "RandomElasticTransform": RandomElasticTransform,
    "RandomErasing": RandomErasing,
    "RandomFlip": RandomFlip,
    "RandomGaussianBlur": RandomGaussianBlur,
    "RandomGrayscale": RandomGrayscale,
    "RandomHeight": RandomHeight,
    "RandomHue": RandomHue,
    "RandomInvert": RandomInvert,
    "RandomPerspective": RandomPerspective,
    "RandomPosterization": RandomPosterization,
    "RandomRotation": RandomRotation,
    "RandomSaturation": RandomSaturation,
    "RandomSharpness": RandomSharpness,
    "RandomShear": RandomShear,
    "RandomTranslation": RandomTranslation,
    "RandomWidth": RandomWidth,
    "RandomZoom": RandomZoom,
    "ReLU": ReLU,
    "RepeatVector": RepeatVector,
    "Rescaling": Rescaling,
    "Reshape": Reshape,
    "Resizing": Resizing,
    "ReversibleEmbedding": ReversibleEmbedding,
    "RotaryEmbedding": RotaryEmbedding,
    "STFTSpectrogram": STFTSpectrogram,
    "SeparableConv1D": SeparableConv1D,
    "SeparableConv2D": SeparableConv2D,
    "SeparableConvolution1D": SeparableConvolution1D,
    "SeparableConvolution2D": SeparableConvolution2D,
    "SimpleRNN": SimpleRNN,
    "SimpleRNNCell": SimpleRNNCell,
    "Softmax": Softmax,
    "Solarization": Solarization,
    "SpatialDropout1D": SpatialDropout1D,
    "SpatialDropout2D": SpatialDropout2D,
    "SpatialDropout3D": SpatialDropout3D,
    "SpectralNormalization": SpectralNormalization,
    "StackedRNNCells": StackedRNNCells,
    "StringLookup": StringLookup,
    "Subtract": Subtract,
    "TFSMLayer": TFSMLayer,
    "TernaryDense": TernaryDense,
    "TextVectorization": TextVectorization,
    "ThresholdedReLU": ThresholdedReLU,
    "TimeDistributed": TimeDistributed,
    "TorchModuleWrapper": TorchModuleWrapper,
    "UnitNormalization": UnitNormalization,
    "UpSampling1D": UpSampling1D,
    "UpSampling2D": UpSampling2D,
    "UpSampling3D": UpSampling3D,
    "Wrapper": Wrapper,
    "ZeroPadding1D": ZeroPadding1D,
    "ZeroPadding2D": ZeroPadding2D,
    "ZeroPadding3D": ZeroPadding3D,
}


def _construct_gelu(*args: _ZkTensorLike, **kwargs: _ZkConfigValue) -> Layer:
    """Construct a `GELU` layer from serialized configuration keyword arguments.

    Args:
        *args: Unused positional arguments.
        **kwargs: Serialized configuration dictionary entries.

    Returns:
        Layer: Reconstructed `GELU` layer instance.
    """
    del args
    return GELU.from_config(dict(kwargs))


register_classes("layers", {"GELU": _construct_gelu})

__all__ = [
    "Activation",
    "ActivityRegularization",
    "AdaptiveAveragePooling1D",
    "AdaptiveAveragePooling2D",
    "AdaptiveAveragePooling3D",
    "AdaptiveMaxPooling1D",
    "AdaptiveMaxPooling2D",
    "AdaptiveMaxPooling3D",
    "Add",
    "AdditiveAttention",
    "AlphaDropout",
    "Attention",
    "AugMix",
    "AutoContrast",
    "Average",
    "AveragePooling1D",
    "AveragePooling2D",
    "AveragePooling3D",
    "AvgPool1D",
    "AvgPool2D",
    "AvgPool3D",
    "BatchNormalization",
    "Bidirectional",
    "CategoryEncoding",
    "CenterCrop",
    "Concatenate",
    "ContrastLimitedAdaptiveHistogramEqualization",
    "Conv1D",
    "Conv1DTranspose",
    "Conv2D",
    "Conv2DTranspose",
    "Conv3D",
    "Conv3DTranspose",
    "ConvLSTM1D",
    "ConvLSTM2D",
    "ConvLSTM3D",
    "ConvLSTMCell",
    "Convolution1D",
    "Convolution1DTranspose",
    "Convolution2D",
    "Convolution2DTranspose",
    "Convolution3D",
    "Convolution3DTranspose",
    "Cropping1D",
    "Cropping2D",
    "Cropping3D",
    "CutMix",
    "Dense",
    "DepthwiseConv1D",
    "DepthwiseConv2D",
    "Discretization",
    "Dot",
    "Dropout",
    "ELU",
    "EinsumDense",
    "Embedding",
    "Equalization",
    "Flatten",
    "FlaxLayer",
    "GELU",
    "GRU",
    "GRUCell",
    "GaussianDropout",
    "GaussianNoise",
    "GlobalAveragePooling1D",
    "GlobalAveragePooling2D",
    "GlobalAveragePooling3D",
    "GlobalAvgPool1D",
    "GlobalAvgPool2D",
    "GlobalAvgPool3D",
    "GlobalMaxPool1D",
    "GlobalMaxPool2D",
    "GlobalMaxPool3D",
    "GlobalMaxPooling1D",
    "GlobalMaxPooling2D",
    "GlobalMaxPooling3D",
    "GroupNormalization",
    "GroupQueryAttention",
    "GroupedQueryAttention",
    "HashedCrossing",
    "Hashing",
    "Identity",
    "Input",
    "InputLayer",
    "InputSpec",
    "IntegerLookup",
    "JaxLayer",
    "LAYER_REGISTRY",
    "LSTM",
    "LSTMCell",
    "Lambda",
    "Layer",
    "LayerNormalization",
    "LeakyReLU",
    "Masking",
    "MaxNumBoundingBoxes",
    "MaxPool1D",
    "MaxPool2D",
    "MaxPool3D",
    "MaxPooling1D",
    "MaxPooling2D",
    "MaxPooling3D",
    "Maximum",
    "MelSpectrogram",
    "Minimum",
    "MixUp",
    "Mosaic",
    "MultiHeadAttention",
    "Multiply",
    "Normalization",
    "PReLU",
    "Permute",
    "Pipeline",
    "RMSNormalization",
    "RNN",
    "RandAugment",
    "RandomBrightness",
    "RandomColorDegeneration",
    "RandomColorJitter",
    "RandomContrast",
    "RandomCrop",
    "RandomElasticTransform",
    "RandomErasing",
    "RandomFlip",
    "RandomGaussianBlur",
    "RandomGrayscale",
    "RandomHeight",
    "RandomHue",
    "RandomInvert",
    "RandomPerspective",
    "RandomPosterization",
    "RandomRotation",
    "RandomSaturation",
    "RandomSharpness",
    "RandomShear",
    "RandomTranslation",
    "RandomWidth",
    "RandomZoom",
    "ReLU",
    "RepeatVector",
    "Rescaling",
    "Reshape",
    "Resizing",
    "ReversibleEmbedding",
    "RotaryEmbedding",
    "STFTSpectrogram",
    "SeparableConv1D",
    "SeparableConv2D",
    "SeparableConvolution1D",
    "SeparableConvolution2D",
    "SimpleRNN",
    "SimpleRNNCell",
    "Softmax",
    "Solarization",
    "SpatialDropout1D",
    "SpatialDropout2D",
    "SpatialDropout3D",
    "SpectralNormalization",
    "StackedRNNCells",
    "StringLookup",
    "Subtract",
    "TFSMLayer",
    "TernaryDense",
    "TextVectorization",
    "ThresholdedReLU",
    "TimeDistributed",
    "TorchModuleWrapper",
    "UnitNormalization",
    "UpSampling1D",
    "UpSampling2D",
    "UpSampling3D",
    "Wrapper",
    "ZeroPadding1D",
    "ZeroPadding2D",
    "ZeroPadding3D",
    "add",
    "average",
    "concatenate",
    "deserialize",
    "dot",
    "maximum",
    "minimum",
    "multiply",
    "ops",
    "serialize",
    "subtract",
]
