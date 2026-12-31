---
title: Author a model
description: Build an ONNX graph in Blood and write it to a model file.
---

Use `blood_onnx.model` to define tensor ports, create float32 weights, and add operators. The runnable example builds a model with a matrix multiplication followed by a bias addition.

```sh
make model-example
make inspect MODEL=.build/matmul-add.onnx
```

The example accepts a float32 tensor named `x` with three columns and any batch size. It returns a float32 tensor named `y` with two columns. An input row of `[1, 2, 3]` gives `[22.5, 27]`.

<!-- EXAMPLE: author.blood -->

[View the example source](https://github.com/psyb0t/blood-onnx/blob/main/examples/author/main.blood).

## Build your own graph

Create a `blood_onnx.wire.GraphProto` with inputs, outputs, nodes, and initializers. Use `blood_onnx.model.value` for tensor ports, `float32_initializer` for row-major weights, and `node` for operators in the default ONNX domain. Set attributes and custom domains on the generated protobuf types. Use `Dimension.Fixed` for concrete sizes, `Dimension.Symbolic` for named dimensions, and `Dimension.Unknown` when you have no size or name.

Wrap the graph with `blood_onnx.model.create`. It defaults to ONNX IR 9 and opset 17, and accepts overrides. Call `encode()` to serialize the model or `blood_onnx.model.decode` to read model bytes. Encoding the graph takes place entirely in Blood.

The generated `blood_onnx.wire` types expose the [ONNX model schema](https://github.com/onnx/onnx/blob/v1.23.2/onnx/onnx-ml.proto), including attributes, subgraphs, and external tensor data references. The authoring API checks its input shapes and initializer lengths. Use the ONNX checker for operator rules and graph validation.
