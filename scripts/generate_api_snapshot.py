"""Synthesize the official TensorFlow namespace hierarchy in-memory from `ml-ecosystem-snapshots` `v0.0.11`."""

from __future__ import annotations

import inspect
import json
import os
import types
from collections.abc import Mapping
from typing import TypeAlias

from zero_tensorflow._typing import TensorOperand

from ml_ecosystem_snapshots.cli.resolver import resolve_snapshot_path
from ml_switcheroo_types import Ok

ApiTree: TypeAlias = "dict[str, str | dict[str, ApiTree]]"

_SUPPLEMENTAL_OFFICIAL_TF_SYMBOLS: tuple[tuple[str, str], ...] = (
    ("tf.AggregationMethod", "class"),
    ("tf.CriticalSection", "class"),
    ("tf.DType", "class"),
    ("tf.DeviceSpec", "class"),
    ("tf.GradientTape", "class"),
    ("tf.Graph", "class"),
    ("tf.IndexedSlices", "class"),
    ("tf.IndexedSlicesSpec", "class"),
    ("tf.Module", "class"),
    ("tf.Operation", "class"),
    ("tf.OptionalSpec", "class"),
    ("tf.RaggedTensor", "class"),
    ("tf.RaggedTensorSpec", "class"),
    ("tf.RegisterGradient", "class"),
    ("tf.SparseTensor", "class"),
    ("tf.SparseTensorSpec", "class"),
    ("tf.TensorArray", "class"),
    ("tf.TensorArraySpec", "class"),
    ("tf.TensorShape", "class"),
    ("tf.TensorSpec", "class"),
    ("tf.TypeSpec", "class"),
    ("tf.UnconnectedGradients", "class"),
    ("tf.VariableAggregation", "class"),
    ("tf.VariableSynchronization", "class"),
    ("tf.audio", "module"),
    ("tf.audio.decode_wav", "function"),
    ("tf.audio.encode_wav", "function"),
    ("tf.autograph", "module"),
    ("tf.autograph.experimental", "module"),
    ("tf.autograph.experimental.Feature", "class"),
    ("tf.autograph.experimental.do_not_convert", "function"),
    ("tf.autograph.experimental.set_loop_options", "function"),
    ("tf.autograph.set_verbosity", "function"),
    ("tf.autograph.to_code", "function"),
    ("tf.autograph.to_graph", "function"),
    ("tf.autograph.trace", "function"),
    ("tf.bfloat16", "value"),
    ("tf.bitwise", "module"),
    ("tf.bitwise.bitwise_and", "function"),
    ("tf.bitwise.bitwise_or", "function"),
    ("tf.bitwise.bitwise_xor", "function"),
    ("tf.bitwise.invert", "function"),
    ("tf.bitwise.left_shift", "function"),
    ("tf.bitwise.right_shift", "function"),
    ("tf.bool", "value"),
    ("tf.compat", "module"),
    ("tf.compat.as_bytes", "function"),
    ("tf.compat.as_str", "function"),
    ("tf.compat.as_str_any", "function"),
    ("tf.compat.as_text", "function"),
    ("tf.compat.bytes_or_text_types", "value"),
    ("tf.compat.complex_types", "value"),
    ("tf.compat.dimension_at_index", "function"),
    ("tf.compat.dimension_value", "function"),
    ("tf.compat.forward_compatibility_horizon", "function"),
    ("tf.compat.forward_compatible", "function"),
    ("tf.compat.integral_types", "value"),
    ("tf.compat.path_to_str", "function"),
    ("tf.compat.real_types", "value"),
    ("tf.compat.v1", "module"),
    ("tf.compat.v2", "module"),
    ("tf.complex128", "value"),
    ("tf.complex64", "value"),
    ("tf.config", "module"),
    ("tf.config.LogicalDevice", "class"),
    ("tf.config.LogicalDeviceConfiguration", "class"),
    ("tf.config.PhysicalDevice", "class"),
    ("tf.config.experimental", "module"),
    ("tf.config.experimental.ClusterDeviceFilters", "class"),
    ("tf.config.experimental.VirtualDeviceConfiguration", "class"),
    ("tf.config.experimental.disable_mlir_bridge", "function"),
    ("tf.config.experimental.enable_mlir_bridge", "function"),
    ("tf.config.experimental.enable_op_determinism", "function"),
    ("tf.config.experimental.enable_tensor_float_32_execution", "function"),
    ("tf.config.experimental.get_device_details", "function"),
    ("tf.config.experimental.get_device_policy", "function"),
    ("tf.config.experimental.get_memory_growth", "function"),
    ("tf.config.experimental.get_memory_info", "function"),
    ("tf.config.experimental.get_memory_usage", "function"),
    ("tf.config.experimental.get_synchronous_execution", "function"),
    ("tf.config.experimental.get_virtual_device_configuration", "function"),
    ("tf.config.experimental.get_visible_devices", "function"),
    ("tf.config.experimental.list_logical_devices", "function"),
    ("tf.config.experimental.list_physical_devices", "function"),
    ("tf.config.experimental.reset_memory_stats", "function"),
    ("tf.config.experimental.set_device_policy", "function"),
    ("tf.config.experimental.set_memory_growth", "function"),
    ("tf.config.experimental.set_synchronous_execution", "function"),
    ("tf.config.experimental.set_virtual_device_configuration", "function"),
    ("tf.config.experimental.set_visible_devices", "function"),
    ("tf.config.experimental.tensor_float_32_execution_enabled", "function"),
    ("tf.config.experimental_connect_to_cluster", "function"),
    ("tf.config.experimental_connect_to_host", "function"),
    ("tf.config.experimental_functions_run_eagerly", "function"),
    ("tf.config.experimental_run_functions_eagerly", "function"),
    ("tf.config.functions_run_eagerly", "function"),
    ("tf.config.get_logical_device_configuration", "function"),
    ("tf.config.get_soft_device_placement", "function"),
    ("tf.config.get_visible_devices", "function"),
    ("tf.config.list_logical_devices", "function"),
    ("tf.config.list_physical_devices", "function"),
    ("tf.config.optimizer", "module"),
    ("tf.config.optimizer.get_experimental_options", "function"),
    ("tf.config.optimizer.get_jit", "function"),
    ("tf.config.optimizer.set_experimental_options", "function"),
    ("tf.config.optimizer.set_jit", "function"),
    ("tf.config.run_functions_eagerly", "function"),
    ("tf.config.set_logical_device_configuration", "function"),
    ("tf.config.set_soft_device_placement", "function"),
    ("tf.config.set_visible_devices", "function"),
    ("tf.constant_initializer", "class"),
    ("tf.data.AUTOTUNE", "value"),
    ("tf.data.INFINITE_CARDINALITY", "value"),
    ("tf.data.UNKNOWN_CARDINALITY", "value"),
    ("tf.data.experimental", "module"),
    ("tf.data.experimental.AUTOTUNE", "value"),
    ("tf.data.experimental.AutoShardPolicy", "class"),
    ("tf.data.experimental.AutotuneAlgorithm", "class"),
    ("tf.data.experimental.AutotuneOptions", "class"),
    ("tf.data.experimental.Counter", "function"),
    ("tf.data.experimental.CsvDataset", "class"),
    ("tf.data.experimental.DatasetInitializer", "class"),
    ("tf.data.experimental.DistributeOptions", "class"),
    ("tf.data.experimental.ExternalStatePolicy", "class"),
    ("tf.data.experimental.INFINITE_CARDINALITY", "value"),
    ("tf.data.experimental.OptimizationOptions", "class"),
    ("tf.data.experimental.Optional", "class"),
    ("tf.data.experimental.RandomDataset", "class"),
    ("tf.data.experimental.Reducer", "class"),
    ("tf.data.experimental.SHARD_HINT", "value"),
    ("tf.data.experimental.SqlDataset", "class"),
    ("tf.data.experimental.TFRecordWriter", "class"),
    ("tf.data.experimental.ThreadingOptions", "class"),
    ("tf.data.experimental.UNKNOWN_CARDINALITY", "value"),
    ("tf.data.experimental.assert_cardinality", "function"),
    ("tf.data.experimental.at", "function"),
    ("tf.data.experimental.bucket_by_sequence_length", "function"),
    ("tf.data.experimental.cardinality", "function"),
    ("tf.data.experimental.choose_from_datasets", "function"),
    ("tf.data.experimental.copy_to_device", "function"),
    ("tf.data.experimental.dense_to_ragged_batch", "function"),
    ("tf.data.experimental.dense_to_sparse_batch", "function"),
    ("tf.data.experimental.enable_debug_mode", "function"),
    ("tf.data.experimental.enumerate_dataset", "function"),
    ("tf.data.experimental.from_list", "function"),
    ("tf.data.experimental.from_variant", "function"),
    ("tf.data.experimental.get_next_as_optional", "function"),
    ("tf.data.experimental.get_single_element", "function"),
    ("tf.data.experimental.get_structure", "function"),
    ("tf.data.experimental.group_by_reducer", "function"),
    ("tf.data.experimental.group_by_window", "function"),
    ("tf.data.experimental.ignore_errors", "function"),
    ("tf.data.experimental.index_table_from_dataset", "function"),
    ("tf.data.experimental.load", "function"),
    ("tf.data.experimental.make_batched_features_dataset", "function"),
    ("tf.data.experimental.make_csv_dataset", "function"),
    ("tf.data.experimental.make_saveable_from_iterator", "function"),
    ("tf.data.experimental.map_and_batch", "function"),
    ("tf.data.experimental.pad_to_cardinality", "function"),
    ("tf.data.experimental.parallel_interleave", "function"),
    ("tf.data.experimental.parse_example_dataset", "function"),
    ("tf.data.experimental.prefetch_to_device", "function"),
    ("tf.data.experimental.rejection_resample", "function"),
    ("tf.data.experimental.sample_from_datasets", "function"),
    ("tf.data.experimental.save", "function"),
    ("tf.data.experimental.scan", "function"),
    ("tf.data.experimental.service", "module"),
    ("tf.data.experimental.shuffle_and_repeat", "function"),
    ("tf.data.experimental.snapshot", "function"),
    ("tf.data.experimental.table_from_dataset", "function"),
    ("tf.data.experimental.take_while", "function"),
    ("tf.data.experimental.to_variant", "function"),
    ("tf.data.experimental.unbatch", "function"),
    ("tf.data.experimental.unique", "function"),
    ("tf.debugging", "module"),
    ("tf.debugging.assert_equal", "function"),
    ("tf.debugging.assert_greater", "function"),
    ("tf.debugging.assert_less", "function"),
    ("tf.debugging.assert_near", "function"),
    ("tf.debugging.assert_non_negative", "function"),
    ("tf.debugging.assert_positive", "function"),
    ("tf.debugging.assert_proper_iterable", "function"),
    ("tf.debugging.assert_rank", "function"),
    ("tf.debugging.assert_shapes", "function"),
    ("tf.debugging.assert_type", "function"),
    ("tf.debugging.check_numerics", "function"),
    ("tf.debugging.experimental", "module"),
    ("tf.debugging.experimental.disable_dump_debug_info", "function"),
    ("tf.debugging.experimental.enable_dump_debug_info", "function"),
    ("tf.debugging.is_numeric_tensor", "function"),
    ("tf.distribute", "module"),
    ("tf.distribute.CrossDeviceOps", "class"),
    ("tf.distribute.DistributedDataset", "class"),
    ("tf.distribute.DistributedIterator", "class"),
    ("tf.distribute.DistributedValues", "class"),
    ("tf.distribute.HierarchicalCopyAllReduce", "class"),
    ("tf.distribute.InputContext", "class"),
    ("tf.distribute.InputOptions", "class"),
    ("tf.distribute.InputReplicationMode", "class"),
    ("tf.distribute.MirroredStrategy", "class"),
    ("tf.distribute.MultiWorkerMirroredStrategy", "class"),
    ("tf.distribute.NcclAllReduce", "class"),
    ("tf.distribute.OneDeviceStrategy", "class"),
    ("tf.distribute.ParameterServerStrategy", "class"),
    ("tf.distribute.ReduceOp", "class"),
    ("tf.distribute.ReductionToOneDevice", "class"),
    ("tf.distribute.ReplicaContext", "class"),
    ("tf.distribute.RunOptions", "class"),
    ("tf.distribute.Server", "class"),
    ("tf.distribute.Strategy", "class"),
    ("tf.distribute.StrategyExtended", "class"),
    ("tf.distribute.TPUStrategy", "class"),
    ("tf.distribute.cluster_resolver", "module"),
    ("tf.distribute.cluster_resolver.ClusterResolver", "class"),
    ("tf.distribute.cluster_resolver.GCEClusterResolver", "class"),
    ("tf.distribute.cluster_resolver.KubernetesClusterResolver", "class"),
    ("tf.distribute.cluster_resolver.SimpleClusterResolver", "class"),
    ("tf.distribute.cluster_resolver.SlurmClusterResolver", "class"),
    ("tf.distribute.cluster_resolver.TFConfigClusterResolver", "class"),
    ("tf.distribute.cluster_resolver.TPUClusterResolver", "class"),
    ("tf.distribute.cluster_resolver.UnionResolver", "class"),
    ("tf.distribute.coordinator", "module"),
    ("tf.distribute.coordinator.ClusterCoordinator", "class"),
    ("tf.distribute.coordinator.PerWorkerValue", "class"),
    ("tf.distribute.coordinator.RemoteValue", "class"),
    ("tf.distribute.coordinator.experimental_get_current_worker_index", "function"),
    ("tf.distribute.experimental", "module"),
    ("tf.distribute.experimental.CentralStorageStrategy", "class"),
    ("tf.distribute.experimental.CollectiveCommunication", "class"),
    ("tf.distribute.experimental.CollectiveHints", "class"),
    ("tf.distribute.experimental.CommunicationImplementation", "class"),
    ("tf.distribute.experimental.CommunicationOptions", "class"),
    ("tf.distribute.experimental.MultiWorkerMirroredStrategy", "class"),
    ("tf.distribute.experimental.ParameterServerStrategy", "class"),
    ("tf.distribute.experimental.PreemptionCheckpointHandler", "class"),
    ("tf.distribute.experimental.PreemptionWatcher", "class"),
    ("tf.distribute.experimental.TPUStrategy", "class"),
    ("tf.distribute.experimental.TerminationConfig", "class"),
    ("tf.distribute.experimental.ValueContext", "class"),
    ("tf.distribute.experimental.coordinator", "module"),
    ("tf.distribute.experimental.partitioners", "module"),
    ("tf.distribute.experimental.rpc", "module"),
    ("tf.distribute.experimental_set_strategy", "function"),
    ("tf.distribute.get_replica_context", "function"),
    ("tf.distribute.get_strategy", "function"),
    ("tf.distribute.has_strategy", "function"),
    ("tf.distribute.in_cross_replica_context", "function"),
    ("tf.double", "value"),
    ("tf.dtensor", "module"),
    ("tf.dtensor.proto", "module"),
    ("tf.dtensor.python", "module"),
    ("tf.dtypes", "module"),
    ("tf.dtypes.DType", "class"),
    ("tf.dtypes.QUANTIZED_DTYPES", "value"),
    ("tf.dtypes.as_dtype", "function"),
    ("tf.dtypes.bfloat16", "value"),
    ("tf.dtypes.bool", "value"),
    ("tf.dtypes.cast", "function"),
    ("tf.dtypes.complex", "function"),
    ("tf.dtypes.complex128", "value"),
    ("tf.dtypes.complex64", "value"),
    ("tf.dtypes.double", "value"),
    ("tf.dtypes.experimental", "module"),
    ("tf.dtypes.experimental.float8_e4m3fn", "value"),
    ("tf.dtypes.experimental.float8_e5m2", "value"),
    ("tf.dtypes.experimental.int4", "value"),
    ("tf.dtypes.experimental.uint4", "value"),
    ("tf.dtypes.float16", "value"),
    ("tf.dtypes.float32", "value"),
    ("tf.dtypes.float64", "value"),
    ("tf.dtypes.half", "value"),
    ("tf.dtypes.int16", "value"),
    ("tf.dtypes.int32", "value"),
    ("tf.dtypes.int64", "value"),
    ("tf.dtypes.int8", "value"),
    ("tf.dtypes.qint16", "value"),
    ("tf.dtypes.qint32", "value"),
    ("tf.dtypes.qint8", "value"),
    ("tf.dtypes.quint16", "value"),
    ("tf.dtypes.quint8", "value"),
    ("tf.dtypes.resource", "value"),
    ("tf.dtypes.saturate_cast", "function"),
    ("tf.dtypes.string", "value"),
    ("tf.dtypes.uint16", "value"),
    ("tf.dtypes.uint32", "value"),
    ("tf.dtypes.uint64", "value"),
    ("tf.dtypes.uint8", "value"),
    ("tf.dtypes.variant", "value"),
    ("tf.errors", "module"),
    ("tf.errors.ABORTED", "value"),
    ("tf.errors.ALREADY_EXISTS", "value"),
    ("tf.errors.AbortedError", "class"),
    ("tf.errors.AlreadyExistsError", "class"),
    ("tf.errors.CANCELLED", "value"),
    ("tf.errors.CancelledError", "class"),
    ("tf.errors.DATA_LOSS", "value"),
    ("tf.errors.DEADLINE_EXCEEDED", "value"),
    ("tf.errors.DataLossError", "class"),
    ("tf.errors.DeadlineExceededError", "class"),
    ("tf.errors.FAILED_PRECONDITION", "value"),
    ("tf.errors.FailedPreconditionError", "class"),
    ("tf.errors.INTERNAL", "value"),
    ("tf.errors.INVALID_ARGUMENT", "value"),
    ("tf.errors.InternalError", "class"),
    ("tf.errors.InvalidArgumentError", "class"),
    ("tf.errors.NOT_FOUND", "value"),
    ("tf.errors.NotFoundError", "class"),
    ("tf.errors.OK", "value"),
    ("tf.errors.OUT_OF_RANGE", "value"),
    ("tf.errors.OpError", "class"),
    ("tf.errors.OperatorNotAllowedInGraphError", "class"),
    ("tf.errors.OutOfRangeError", "class"),
    ("tf.errors.PERMISSION_DENIED", "value"),
    ("tf.errors.PermissionDeniedError", "class"),
    ("tf.errors.RESOURCE_EXHAUSTED", "value"),
    ("tf.errors.ResourceExhaustedError", "class"),
    ("tf.errors.UNAUTHENTICATED", "value"),
    ("tf.errors.UNAVAILABLE", "value"),
    ("tf.errors.UNIMPLEMENTED", "value"),
    ("tf.errors.UNKNOWN", "value"),
    ("tf.errors.UnauthenticatedError", "class"),
    ("tf.errors.UnavailableError", "class"),
    ("tf.errors.UnimplementedError", "class"),
    ("tf.errors.UnknownError", "class"),
    ("tf.experimental", "module"),
    ("tf.experimental.BatchableExtensionType", "class"),
    ("tf.experimental.DynamicRaggedShape", "class"),
    ("tf.experimental.ExtensionType", "class"),
    ("tf.experimental.ExtensionTypeBatchEncoder", "class"),
    ("tf.experimental.Optional", "class"),
    ("tf.experimental.RowPartition", "class"),
    ("tf.experimental.StructuredTensor", "class"),
    ("tf.experimental.async_clear_error", "function"),
    ("tf.experimental.async_scope", "function"),
    ("tf.experimental.dispatch_for_api", "function"),
    ("tf.experimental.dispatch_for_binary_elementwise_apis", "function"),
    ("tf.experimental.dispatch_for_binary_elementwise_assert_apis", "function"),
    ("tf.experimental.dispatch_for_unary_elementwise_apis", "function"),
    ("tf.experimental.dlpack", "module"),
    ("tf.experimental.dtensor", "module"),
    ("tf.experimental.function_executor_type", "function"),
    ("tf.experimental.numpy", "module"),
    ("tf.experimental.register_filesystem_plugin", "function"),
    ("tf.experimental.tensorrt", "module"),
    ("tf.experimental.unregister_dispatch_for", "function"),
    ("tf.feature_column", "module"),
    ("tf.feature_column.bucketized_column", "function"),
    ("tf.feature_column.categorical_column_with_hash_bucket", "function"),
    ("tf.feature_column.categorical_column_with_identity", "function"),
    ("tf.feature_column.categorical_column_with_vocabulary_file", "function"),
    ("tf.feature_column.categorical_column_with_vocabulary_list", "function"),
    ("tf.feature_column.crossed_column", "function"),
    ("tf.feature_column.embedding_column", "function"),
    ("tf.feature_column.indicator_column", "function"),
    ("tf.feature_column.make_parse_example_spec", "function"),
    ("tf.feature_column.numeric_column", "function"),
    ("tf.feature_column.sequence_categorical_column_with_hash_bucket", "function"),
    ("tf.feature_column.sequence_categorical_column_with_identity", "function"),
    ("tf.feature_column.sequence_categorical_column_with_vocabulary_file", "function"),
    ("tf.feature_column.sequence_categorical_column_with_vocabulary_list", "function"),
    ("tf.feature_column.sequence_numeric_column", "function"),
    ("tf.feature_column.shared_embeddings", "function"),
    ("tf.feature_column.weighted_categorical_column", "function"),
    ("tf.float16", "value"),
    ("tf.float32", "value"),
    ("tf.float64", "value"),
    ("tf.graph_util", "module"),
    ("tf.graph_util.import_graph_def", "function"),
    ("tf.half", "value"),
    ("tf.int16", "value"),
    ("tf.int32", "value"),
    ("tf.int64", "value"),
    ("tf.int8", "value"),
    ("tf.io", "module"),
    ("tf.io.FixedLenFeature", "class"),
    ("tf.io.FixedLenSequenceFeature", "class"),
    ("tf.io.RaggedFeature", "class"),
    ("tf.io.SparseFeature", "class"),
    ("tf.io.TFRecordOptions", "class"),
    ("tf.io.TFRecordWriter", "class"),
    ("tf.io.VarLenFeature", "class"),
    ("tf.io.decode_and_crop_jpeg", "function"),
    ("tf.io.decode_base64", "function"),
    ("tf.io.decode_bmp", "function"),
    ("tf.io.decode_compressed", "function"),
    ("tf.io.decode_csv", "function"),
    ("tf.io.decode_gif", "function"),
    ("tf.io.decode_image", "function"),
    ("tf.io.decode_jpeg", "function"),
    ("tf.io.decode_json_example", "function"),
    ("tf.io.decode_png", "function"),
    ("tf.io.decode_proto", "function"),
    ("tf.io.decode_raw", "function"),
    ("tf.io.deserialize_many_sparse", "function"),
    ("tf.io.encode_base64", "function"),
    ("tf.io.encode_jpeg", "function"),
    ("tf.io.encode_png", "function"),
    ("tf.io.encode_proto", "function"),
    ("tf.io.extract_jpeg_shape", "function"),
    ("tf.io.gfile", "module"),
    ("tf.io.gfile.GFile", "class"),
    ("tf.io.gfile.copy", "function"),
    ("tf.io.gfile.exists", "function"),
    ("tf.io.gfile.get_registered_schemes", "function"),
    ("tf.io.gfile.glob", "function"),
    ("tf.io.gfile.isdir", "function"),
    ("tf.io.gfile.join", "function"),
    ("tf.io.gfile.listdir", "function"),
    ("tf.io.gfile.makedirs", "function"),
    ("tf.io.gfile.mkdir", "function"),
    ("tf.io.gfile.remove", "function"),
    ("tf.io.gfile.rename", "function"),
    ("tf.io.gfile.rmtree", "function"),
    ("tf.io.gfile.stat", "function"),
    ("tf.io.gfile.walk", "function"),
    ("tf.io.is_jpeg", "function"),
    ("tf.io.match_filenames_once", "function"),
    ("tf.io.matching_files", "function"),
    ("tf.io.parse_example", "function"),
    ("tf.io.parse_sequence_example", "function"),
    ("tf.io.parse_single_example", "function"),
    ("tf.io.parse_single_sequence_example", "function"),
    ("tf.io.parse_tensor", "function"),
    ("tf.io.read_file", "function"),
    ("tf.io.serialize_many_sparse", "function"),
    ("tf.io.serialize_sparse", "function"),
    ("tf.io.serialize_tensor", "function"),
    ("tf.io.write_file", "function"),
    ("tf.io.write_graph", "function"),
    ("tf.lite", "module"),
    ("tf.lite.Interpreter", "class"),
    ("tf.lite.OpsSet", "class"),
    ("tf.lite.Optimize", "class"),
    ("tf.lite.RepresentativeDataset", "class"),
    ("tf.lite.TFLiteConverter", "class"),
    ("tf.lite.TargetSpec", "class"),
    ("tf.lite.experimental", "module"),
    ("tf.lookup.experimental", "module"),
    ("tf.lookup.experimental.DenseHashTable", "class"),
    ("tf.lookup.experimental.MutableHashTable", "class"),
    ("tf.mlir", "module"),
    ("tf.mlir.experimental", "module"),
    ("tf.mlir.experimental.convert_function", "function"),
    ("tf.mlir.experimental.convert_graph_def", "function"),
    ("tf.name_scope", "class"),
    ("tf.nest", "module"),
    ("tf.nest.assert_same_structure", "function"),
    ("tf.nest.flatten", "function"),
    ("tf.nest.is_nested", "function"),
    ("tf.nest.map_structure", "function"),
    ("tf.nest.pack_sequence_as", "function"),
    ("tf.newaxis", "value"),
    ("tf.ones_initializer", "class"),
    ("tf.profiler", "module"),
    ("tf.profiler.experimental", "module"),
    ("tf.qint16", "value"),
    ("tf.qint32", "value"),
    ("tf.qint8", "value"),
    ("tf.quantization", "module"),
    ("tf.quantization.experimental", "module"),
    ("tf.quantization.experimental.QuantizationComponentSpec", "class"),
    ("tf.quantization.experimental.QuantizationMethod", "class"),
    ("tf.quantization.experimental.QuantizationOptions", "class"),
    ("tf.quantization.experimental.TfRecordRepresentativeDatasetSaver", "class"),
    ("tf.quantization.experimental.UnitWiseQuantizationSpec", "class"),
    ("tf.quantization.experimental.quantize_saved_model", "function"),
    ("tf.quint16", "value"),
    ("tf.quint8", "value"),
    ("tf.ragged", "module"),
    ("tf.ragged.boolean_mask", "function"),
    ("tf.ragged.constant", "function"),
    ("tf.ragged.cross", "function"),
    ("tf.ragged.cross_hashed", "function"),
    ("tf.ragged.map_flat_values", "function"),
    ("tf.ragged.range", "function"),
    ("tf.ragged.row_splits_to_segment_ids", "function"),
    ("tf.ragged.segment_ids_to_row_splits", "function"),
    ("tf.ragged.stack", "function"),
    ("tf.ragged.stack_dynamic_partitions", "function"),
    ("tf.random", "module"),
    ("tf.random.Generator", "class"),
    ("tf.random.all_candidate_sampler", "function"),
    ("tf.random.categorical", "function"),
    ("tf.random.create_rng_state", "function"),
    ("tf.random.experimental", "module"),
    ("tf.random.fold_in", "function"),
    ("tf.random.gamma", "function"),
    ("tf.random.get_global_generator", "function"),
    ("tf.random.normal", "function"),
    ("tf.random.poisson", "function"),
    ("tf.random.set_global_generator", "function"),
    ("tf.random.set_seed", "function"),
    ("tf.random.shuffle", "function"),
    ("tf.random.split", "function"),
    ("tf.random.stateless_binomial", "function"),
    ("tf.random.stateless_categorical", "function"),
    ("tf.random.stateless_gamma", "function"),
    ("tf.random.stateless_normal", "function"),
    ("tf.random.stateless_poisson", "function"),
    ("tf.random.stateless_truncated_normal", "function"),
    ("tf.random.stateless_uniform", "function"),
    ("tf.random.truncated_normal", "function"),
    ("tf.random.uniform", "function"),
    ("tf.random_normal_initializer", "class"),
    ("tf.random_uniform_initializer", "class"),
    ("tf.resource", "value"),
    ("tf.saved_model", "module"),
    ("tf.saved_model.ASSETS_DIRECTORY", "value"),
    ("tf.saved_model.ASSETS_KEY", "value"),
    ("tf.saved_model.Asset", "class"),
    ("tf.saved_model.CLASSIFY_INPUTS", "value"),
    ("tf.saved_model.CLASSIFY_METHOD_NAME", "value"),
    ("tf.saved_model.CLASSIFY_OUTPUT_CLASSES", "value"),
    ("tf.saved_model.CLASSIFY_OUTPUT_SCORES", "value"),
    ("tf.saved_model.DEBUG_DIRECTORY", "value"),
    ("tf.saved_model.DEBUG_INFO_FILENAME_PB", "value"),
    ("tf.saved_model.DEFAULT_SERVING_SIGNATURE_DEF_KEY", "value"),
    ("tf.saved_model.GPU", "value"),
    ("tf.saved_model.LoadOptions", "class"),
    ("tf.saved_model.PREDICT_INPUTS", "value"),
    ("tf.saved_model.PREDICT_METHOD_NAME", "value"),
    ("tf.saved_model.PREDICT_OUTPUTS", "value"),
    ("tf.saved_model.REGRESS_INPUTS", "value"),
    ("tf.saved_model.REGRESS_METHOD_NAME", "value"),
    ("tf.saved_model.REGRESS_OUTPUTS", "value"),
    ("tf.saved_model.SAVED_MODEL_FILENAME_PB", "value"),
    ("tf.saved_model.SAVED_MODEL_FILENAME_PBTXT", "value"),
    ("tf.saved_model.SAVED_MODEL_SCHEMA_VERSION", "value"),
    ("tf.saved_model.SERVING", "value"),
    ("tf.saved_model.SaveOptions", "class"),
    ("tf.saved_model.TPU", "value"),
    ("tf.saved_model.TRAINING", "value"),
    ("tf.saved_model.VARIABLES_DIRECTORY", "value"),
    ("tf.saved_model.VARIABLES_FILENAME", "value"),
    ("tf.saved_model.contains_saved_model", "function"),
    ("tf.saved_model.experimental", "module"),
    ("tf.saved_model.experimental.Fingerprint", "class"),
    ("tf.saved_model.experimental.TrackableResource", "class"),
    ("tf.saved_model.experimental.VariablePolicy", "class"),
    ("tf.saved_model.experimental.read_fingerprint", "function"),
    ("tf.saved_model.load", "function"),
    ("tf.saved_model.save", "function"),
    ("tf.sets", "module"),
    ("tf.sets.difference", "function"),
    ("tf.sets.intersection", "function"),
    ("tf.sets.size", "function"),
    ("tf.sets.union", "function"),
    ("tf.signal", "module"),
    ("tf.signal.dct", "function"),
    ("tf.signal.fft", "function"),
    ("tf.signal.fft2d", "function"),
    ("tf.signal.fft3d", "function"),
    ("tf.signal.frame", "function"),
    ("tf.signal.hamming_window", "function"),
    ("tf.signal.hann_window", "function"),
    ("tf.signal.idct", "function"),
    ("tf.signal.ifft", "function"),
    ("tf.signal.ifft2d", "function"),
    ("tf.signal.ifft3d", "function"),
    ("tf.signal.inverse_mdct", "function"),
    ("tf.signal.inverse_stft", "function"),
    ("tf.signal.irfft", "function"),
    ("tf.signal.irfft2d", "function"),
    ("tf.signal.irfft3d", "function"),
    ("tf.signal.mdct", "function"),
    ("tf.signal.mfccs_from_log_mel_spectrograms", "function"),
    ("tf.signal.rfft", "function"),
    ("tf.signal.rfft2d", "function"),
    ("tf.signal.rfft3d", "function"),
    ("tf.signal.stft", "function"),
    ("tf.sparse", "module"),
    ("tf.sparse.SparseTensor", "class"),
    ("tf.sparse.add", "function"),
    ("tf.sparse.bincount", "function"),
    ("tf.sparse.concat", "function"),
    ("tf.sparse.cross", "function"),
    ("tf.sparse.cross_hashed", "function"),
    ("tf.sparse.expand_dims", "function"),
    ("tf.sparse.eye", "function"),
    ("tf.sparse.fill_empty_rows", "function"),
    ("tf.sparse.from_dense", "function"),
    ("tf.sparse.map_values", "function"),
    ("tf.sparse.mask", "function"),
    ("tf.sparse.maximum", "function"),
    ("tf.sparse.minimum", "function"),
    ("tf.sparse.reduce_max", "function"),
    ("tf.sparse.reduce_sum", "function"),
    ("tf.sparse.reorder", "function"),
    ("tf.sparse.reset_shape", "function"),
    ("tf.sparse.reshape", "function"),
    ("tf.sparse.retain", "function"),
    ("tf.sparse.segment_mean", "function"),
    ("tf.sparse.segment_sqrt_n", "function"),
    ("tf.sparse.segment_sum", "function"),
    ("tf.sparse.slice", "function"),
    ("tf.sparse.softmax", "function"),
    ("tf.sparse.sparse_dense_matmul", "function"),
    ("tf.sparse.split", "function"),
    ("tf.sparse.to_dense", "function"),
    ("tf.sparse.to_indicator", "function"),
    ("tf.sparse.transpose", "function"),
    ("tf.string", "value"),
    ("tf.strings", "module"),
    ("tf.strings.bytes_split", "function"),
    ("tf.strings.format", "function"),
    ("tf.strings.join", "function"),
    ("tf.strings.length", "function"),
    ("tf.strings.lower", "function"),
    ("tf.strings.ngrams", "function"),
    ("tf.strings.reduce_join", "function"),
    ("tf.strings.regex_full_match", "function"),
    ("tf.strings.regex_replace", "function"),
    ("tf.strings.split", "function"),
    ("tf.strings.strip", "function"),
    ("tf.strings.substr", "function"),
    ("tf.strings.to_hash_bucket", "function"),
    ("tf.strings.to_hash_bucket_fast", "function"),
    ("tf.strings.to_hash_bucket_strong", "function"),
    ("tf.strings.to_number", "function"),
    ("tf.strings.unicode_decode", "function"),
    ("tf.strings.unicode_decode_with_offsets", "function"),
    ("tf.strings.unicode_encode", "function"),
    ("tf.strings.unicode_script", "function"),
    ("tf.strings.unicode_split", "function"),
    ("tf.strings.unicode_split_with_offsets", "function"),
    ("tf.strings.unicode_transcode", "function"),
    ("tf.strings.unsorted_segment_join", "function"),
    ("tf.strings.upper", "function"),
    ("tf.summary", "module"),
    ("tf.summary.SummaryWriter", "class"),
    ("tf.summary.audio", "function"),
    ("tf.summary.create_file_writer", "function"),
    ("tf.summary.create_noop_writer", "function"),
    ("tf.summary.experimental", "module"),
    ("tf.summary.experimental.get_step", "function"),
    ("tf.summary.experimental.set_step", "function"),
    ("tf.summary.experimental.summary_scope", "function"),
    ("tf.summary.experimental.write_raw_pb", "function"),
    ("tf.summary.flush", "function"),
    ("tf.summary.histogram", "function"),
    ("tf.summary.image", "function"),
    ("tf.summary.record_if", "function"),
    ("tf.summary.scalar", "function"),
    ("tf.summary.should_record_summaries", "function"),
    ("tf.summary.text", "function"),
    ("tf.summary.trace_export", "function"),
    ("tf.summary.trace_off", "function"),
    ("tf.summary.trace_on", "function"),
    ("tf.summary.write", "function"),
    ("tf.sysconfig", "module"),
    ("tf.sysconfig.CXX11_ABI_FLAG", "value"),
    ("tf.sysconfig.CXX_VERSION", "value"),
    ("tf.sysconfig.MONOLITHIC_BUILD", "value"),
    ("tf.sysconfig.get_build_info", "function"),
    ("tf.sysconfig.get_compile_flags", "function"),
    ("tf.sysconfig.get_include", "function"),
    ("tf.sysconfig.get_lib", "function"),
    ("tf.sysconfig.get_link_flags", "function"),
    ("tf.test", "module"),
    ("tf.test.TestCase", "class"),
    ("tf.test.experimental", "module"),
    ("tf.test.experimental.sync_devices", "function"),
    ("tf.test.gpu_device_name", "function"),
    ("tf.test.is_built_with_cuda", "function"),
    ("tf.test.is_built_with_gpu_support", "function"),
    ("tf.test.is_built_with_rocm", "function"),
    ("tf.test.is_built_with_xla", "function"),
    ("tf.test.main", "function"),
    ("tf.tools", "module"),
    ("tf.tools.compatibility", "module"),
    ("tf.tools.docs", "module"),
    ("tf.tpu", "module"),
    ("tf.tpu.XLAOptions", "class"),
    ("tf.tpu.experimental", "module"),
    ("tf.train", "module"),
    ("tf.train.BytesList", "class"),
    ("tf.train.Checkpoint", "class"),
    ("tf.train.CheckpointManager", "class"),
    ("tf.train.CheckpointOptions", "class"),
    ("tf.train.CheckpointView", "class"),
    ("tf.train.ClusterDef", "class"),
    ("tf.train.ClusterSpec", "class"),
    ("tf.train.Coordinator", "class"),
    ("tf.train.Example", "class"),
    ("tf.train.ExponentialMovingAverage", "class"),
    ("tf.train.Feature", "class"),
    ("tf.train.FeatureList", "class"),
    ("tf.train.FeatureLists", "class"),
    ("tf.train.Features", "class"),
    ("tf.train.FloatList", "class"),
    ("tf.train.Int64List", "class"),
    ("tf.train.JobDef", "class"),
    ("tf.train.SequenceExample", "class"),
    ("tf.train.ServerDef", "class"),
    ("tf.train.TrackableView", "class"),
    ("tf.train.checkpoints_iterator", "function"),
    ("tf.train.experimental", "module"),
    ("tf.train.experimental.MaxShardSizePolicy", "class"),
    ("tf.train.experimental.PythonState", "class"),
    ("tf.train.experimental.ShardByTaskPolicy", "class"),
    ("tf.train.experimental.ShardableTensor", "class"),
    ("tf.train.experimental.ShardingCallback", "class"),
    ("tf.train.get_checkpoint_state", "function"),
    ("tf.train.latest_checkpoint", "function"),
    ("tf.train.list_variables", "function"),
    ("tf.train.load_checkpoint", "function"),
    ("tf.train.load_variable", "function"),
    ("tf.types", "module"),
    ("tf.types.experimental", "module"),
    ("tf.types.experimental.AtomicFunction", "class"),
    ("tf.types.experimental.ConcreteFunction", "class"),
    ("tf.types.experimental.FunctionType", "class"),
    ("tf.types.experimental.GenericFunction", "class"),
    ("tf.types.experimental.PolymorphicFunction", "class"),
    ("tf.types.experimental.SupportsTracingProtocol", "class"),
    ("tf.types.experimental.TraceType", "class"),
    ("tf.types.experimental.distributed", "module"),
    ("tf.uint16", "value"),
    ("tf.uint32", "value"),
    ("tf.uint64", "value"),
    ("tf.uint8", "value"),
    ("tf.variant", "value"),
    ("tf.version", "module"),
    ("tf.version.COMPILER_VERSION", "value"),
    ("tf.version.GIT_VERSION", "value"),
    ("tf.version.GRAPH_DEF_VERSION", "value"),
    ("tf.version.GRAPH_DEF_VERSION_MIN_CONSUMER", "value"),
    ("tf.version.GRAPH_DEF_VERSION_MIN_PRODUCER", "value"),
    ("tf.version.VERSION", "value"),
    ("tf.xla", "module"),
    ("tf.xla.experimental", "module"),
    ("tf.zeros_initializer", "class"),
)


def safe_name(obj: types.ModuleType | type | TensorOperand) -> str:
    """Return the module or type name of `obj` if present, else an empty string.

    Args:
        obj: Candidate module, class, or object.

    Returns:
        str: Module or type name string.
    """
    if isinstance(obj, types.ModuleType):
        raw_mod = str(obj)
        return raw_mod.split("'", 2)[1]
    if isinstance(obj, type):
        raw_tp = str(obj)
        return raw_tp.rsplit("'", 2)[-2].rsplit(".", 1)[-1]
    return ""


def get_public_api(
    module: types.ModuleType,
    prefix: str = "tf",
    depth: int = 0,
) -> dict[str, ApiTree]:
    """Recursively introspect a module into a nested API dictionary.

    Args:
        module: Module to introspect.
        prefix: Current dotted API path prefix.
        depth: Current recursion depth (capped at `2`).

    Returns:
        dict[str, ApiTree]: Nested dictionary of public symbols and their types.
    """
    if depth > 2:
        return {}
    api: dict[str, ApiTree] = {}
    for name, obj in inspect.getmembers(module):
        if name.startswith("_"):
            continue
        if inspect.ismodule(obj):
            mod_name = safe_name(obj)
            if mod_name.startswith("zero_tensorflow") or mod_name.startswith("zero_keras"):
                api[name] = {
                    "type": "module",
                    "contents": get_public_api(obj, f"{prefix}.{name}", depth + 1),
                }
        elif inspect.isclass(obj):
            api[name] = {"type": "class"}
        elif callable(obj):
            api[name] = {"type": "function"}
        else:
            api[name] = {"type": "value"}
    return api


def _insert_api_path(root: dict[str, ApiTree], api_path: str, kind: str) -> None:
    """Insert a single `tf.*` or `keras.*` API path and kind into `root` in place.

    Args:
        root: Target nested namespace tree dictionary.
        api_path: Dotted API path (`tf.*` or `keras.*`).
        kind: Symbol kind (`class`, `function`, `method`, `module`, or `value`).
    """
    normalized_path = f"tf.{api_path}" if api_path.startswith("keras.") else api_path
    if not normalized_path.startswith("tf."):
        return
    parts = normalized_path.split(".")[1:]
    if kind == "method":
        if len(parts) < 2:
            return
        parts = parts[:-1]
        kind = "class"
    if kind == "module":
        curr_mod = root
        for part in parts:
            sub_dict: dict[str, ApiTree] = {}
            node = curr_mod.setdefault(part, {"type": "module", "contents": sub_dict})
            node["type"] = "module"
            existing_mod = node.get("contents")
            if isinstance(existing_mod, dict):
                curr_mod = existing_mod
            else:
                node["contents"] = sub_dict
                curr_mod = sub_dict
        return

    curr = root
    for part in parts[:-1]:
        node_opt = curr.get(part)
        if node_opt is None:
            sub_contents: dict[str, ApiTree] = {}
            curr[part] = {"type": "module", "contents": sub_contents}
            curr = sub_contents
        else:
            existing = node_opt.get("contents")
            if not isinstance(existing, dict):
                existing = {}
                node_opt["contents"] = existing
            if node_opt.get("type") != "class":
                node_opt["type"] = "module"
            curr = existing

    leaf = parts[-1]
    leaf_type = kind if kind in ("class", "function") else "value"
    if leaf in curr and curr[leaf].get("type") == "module" and leaf_type != "class":
        return
    if leaf in curr and "contents" in curr[leaf]:
        curr[leaf]["type"] = leaf_type
    else:
        curr[leaf] = {"type": leaf_type}


def build_api_from_ecosystem_snapshot(
    snapshot_file: str,
) -> dict[str, ApiTree]:
    """Build a nested TensorFlow API tree in memory from an `ml-ecosystem-snapshots` `v0.0.11` file.

    Args:
        snapshot_file: Path to `tensorflow_v*.json` (or `keras_v*.json`) from `ml-ecosystem-snapshots`.

    Returns:
        dict[str, ApiTree]: Nested API tree constructed from GhostRef `api_path` and `aliases` entries.
    """
    with open(snapshot_file, encoding="utf-8") as f:
        data = json.load(f)

    root: dict[str, ApiTree] = {}
    categories = data.get("categories", {})
    if not isinstance(categories, Mapping):
        return root

    for items in categories.values():
        for item in items:
            api_path = item.get("api_path")
            kind = str(item.get("kind", "function"))
            if isinstance(api_path, str):
                _insert_api_path(root, api_path, kind)
            for alias in item.get("aliases") or ():
                if isinstance(alias, str):
                    _insert_api_path(root, alias, kind)

    return root


def _resolve_default_ecosystem_snapshot() -> str:
    """Resolve `tensorflow_v2.22.0.json` prioritizing the installed `ml-ecosystem-snapshots` `v0.0.11` wheel.

    Returns:
        str: Resolved filesystem path to `tensorflow_v2.22.0.json` (or cache fallback path).
    """
    pkg_res = resolve_snapshot_path("tensorflow_v2.22.0.json")
    if isinstance(pkg_res, Ok):
        return str(pkg_res.value)
    return os.path.expanduser("~/.cache/ml_ecosystem_snapshots/tensorflow_v2.22.0.json")


def _resolve_default_keras_snapshot() -> str:
    """Resolve `keras_v3.16.0.json` prioritizing the installed `ml-ecosystem-snapshots` `v0.0.11` wheel.

    Returns:
        str: Resolved filesystem path to `keras_v3.16.0.json` (or cache fallback path).
    """
    pkg_res = resolve_snapshot_path("keras_v3.16.0.json")
    if isinstance(pkg_res, Ok):
        return str(pkg_res.value)
    return os.path.expanduser("~/.cache/ml_ecosystem_snapshots/keras_v3.16.0.json")


def build_in_memory_tf_api_tree(
    ecosystem_snapshot_path: str | None = None,
    keras_snapshot_path: str | None = None,
) -> dict[str, ApiTree]:
    """Synthesize the complete TensorFlow + delegated Keras namespace tree purely in memory.

    Args:
        ecosystem_snapshot_path: Optional override path to `tensorflow_v2.22.0.json`.
        keras_snapshot_path: Optional override path to `keras_v3.16.0.json`.

    Returns:
        dict[str, ApiTree]: Complete in-memory TensorFlow namespace tree (`0` local JSON files).
    """
    tf_path = (
        ecosystem_snapshot_path
        if ecosystem_snapshot_path is not None
        else _resolve_default_ecosystem_snapshot()
    )
    root = build_api_from_ecosystem_snapshot(tf_path) if os.path.exists(tf_path) else {}
    if ecosystem_snapshot_path is None:
        k_path = (
            keras_snapshot_path
            if keras_snapshot_path is not None
            else _resolve_default_keras_snapshot()
        )
        if os.path.exists(k_path):
            with open(k_path, encoding="utf-8") as kf:
                k_data = json.load(kf)
            k_cats = k_data.get("categories", {})
            if isinstance(k_cats, Mapping):
                for items in k_cats.values():
                    for item in items:
                        k_api = item.get("api_path")
                        k_kind = str(item.get("kind", "function"))
                        if isinstance(k_api, str):
                            _insert_api_path(root, k_api, k_kind)
                        for k_alias in item.get("aliases") or ():
                            if isinstance(k_alias, str):
                                _insert_api_path(root, k_alias, k_kind)
        for supp_path, supp_kind in _SUPPLEMENTAL_OFFICIAL_TF_SYMBOLS:
            _insert_api_path(root, supp_path, supp_kind)
    return root


def generate_snapshot(
    output_path: str | None = None,
    ecosystem_snapshot_path: str | None = None,
) -> dict[str, ApiTree]:
    """Synthesize the TensorFlow API tree in memory and optionally write to `output_path`.

    Args:
        output_path: Optional destination JSON file path (when `None`, no file is written).
        ecosystem_snapshot_path: Optional path to an `ml-ecosystem-snapshots` JSON file.

    Returns:
        dict[str, ApiTree]: Generated in-memory API dictionary.
    """
    api = build_in_memory_tf_api_tree(ecosystem_snapshot_path=ecosystem_snapshot_path)
    if output_path is not None:
        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(api, f, indent=2)
    return api


if __name__ == "__main__":
    generate_snapshot()
