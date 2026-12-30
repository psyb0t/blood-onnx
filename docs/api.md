---
title: API and tensor format
description: Blood inference APIs, model metadata, tensor encoding, and error behavior.
---

## Blood interface

Provide `blood_onnx.Runtime` at the application boundary and call `blood_onnx.inspect(path, options)` to read model inputs and outputs or `blood_onnx.run(path, inputs, options)` to execute a batch. Both calls open and close a native session. The model determines whether you can combine rows in one call.

`Spec` contains a port name, an ONNX element type ID, and a vector of integer dimensions. `Tensor` pairs a `Spec` with its raw bytes. `Model` contains separate input and output specs. Inspection uses `-1` for a dynamic dimension. Inference returns concrete output dimensions in model order.

`Options.device` defaults to `CPU_DEVICE` (-1). Pass a nonnegative CUDA device ID to select the CUDA provider. `Options.cuda_only` defaults to false. Set it to true when a graph must run with CPU fallback disabled. `Options.threads` controls intra-operator parallelism and defaults to `DEFAULT_THREADS` (1). Set it to zero to use ONNX Runtime's default.

## JSON input and output

An input file contains a JSON array with one object per named tensor. This example represents a `float32` input named `features` with shape `[1, 2]` and values `[1.0, 2.0]`:

```json
[
  {
    "name": "features",
    "element_type": 1,
    "shape": [1, 2],
    "data_base64": "AACAPwAAAEA="
  }
]
```

Use the schema returned by `inspect` to choose names, types and dimensions. `element_type` is the [ONNX TensorProto data type ID](https://github.com/onnx/onnx/blob/v1.23.2/onnx/onnx.proto). Payloads are base64-encoded bytes in little-endian, row-major order. This preserves exact integers and non-finite floats. Use concrete nonnegative dimensions in a request. An empty shape represents a scalar, and a zero dimension represents an empty tensor.

The response uses the same format, with an entry for each output in model order. The runner supports dense tensors of boolean, 8/16/32/64-bit integers, float16, bfloat16, float32 and float64. String tensors, packed low-bit types, maps, sequences and sparse tensors are outside this interface.

## Errors

In Blood, `Error.Native` carries a diagnostic from the runtime or native boundary. `Error.InvalidText` indicates a tensor name that cannot be represented as UTF-8. Match these variants at the application boundary and keep private paths out of public logs.

The CLI exits with 0 for success, 1 for a file, JSON, tensor or runtime error, and 2 for invalid usage. It writes results to stdout and errors to stderr. Unknown or duplicate names, missing inputs, invalid shapes, and payloads that do not match the requested tensor size fail the request.
