---
title: Get started
description: Build the runner, inspect a local model, or install the Blood package from a GitHub release.
---

## Run the CLI from a checkout

Install Docker and Make, then open the [repository](https://github.com/psyb0t/blood-onnx). The development image includes the CPU build of ONNX Runtime. The executable is written to `.build/onnx-runner`.

```sh
make build
make inspect MODEL=/path/to/model.onnx
make -s run MODEL=/path/to/model.onnx INPUTS=/path/to/inputs.json
```

Use the inspect output to supply the model's exact port names. Convert your inputs to the [tensor format](./api.md#json-input-and-output). If the model stores weights separately, keep them beside the model at the relative paths declared in the ONNX file.

## Use the library from Blood

Install [Blood 0.0.28](https://github.com/anomalyco/blood/releases/tag/v0.0.28), Clang and [ONNX Runtime 1.32.0](https://github.com/microsoft/onnxruntime/releases/tag/v1.32.0). On Linux, place the SDK headers under a compiler system include directory in a subdirectory named `onnxruntime/`. For a Git-fetched Blood package, headers must resolve to a trusted system include directory, such as `/usr/local/include/onnxruntime`. The linker and dynamic loader must both find `libonnxruntime`.

Create a Blood app or use the directory containing an existing app's package manifest. Review the dependency before granting native access:

```sh
blood new demo
cd demo
blood pkg add github:psyb0t/blood-onnx@v0.1.0 --path blood_onnx --allow-ffi
```

Add `caps: [Env, Stdio]` to the demo's `package.blood` fields. Replace the generated `main.blood` with the [inspect example](https://github.com/psyb0t/blood-onnx/blob/main/examples/inspect.blood):

<!-- EXAMPLE: inspect.blood -->

```sh
blood check
blood build demo.main -o ./inspect-model
./inspect-model /path/to/model.onnx
```

## Choose a CUDA device

Build the CLI against the CUDA edition of ONNX Runtime and make its libraries and the matching NVIDIA runtime available to the loader. Device numbers start at zero.

```sh
./onnx-runner run model.onnx inputs.json --cuda 0
./onnx-runner run model.onnx inputs.json --cuda-only 0
```

`--cuda` permits ONNX Runtime to place unsupported operators on the CPU. `--cuda-only` refuses a graph that requires CPU fallback. A missing CUDA library fails session creation.
