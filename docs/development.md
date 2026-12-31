---
title: Development
description: Build the native CLI, run parity checks, and publish the docs and package.
---

The [workspace](https://github.com/psyb0t/blood-onnx/blob/main/workspace.blood) separates the [library](https://github.com/psyb0t/blood-onnx/tree/main/blood_onnx) from the [CLI](https://github.com/psyb0t/blood-onnx/tree/main/cli). The C shim owns the ONNX Runtime session and values. Blood owns the application inputs and copied outputs.

## Checks

Build, lint, test, and scan the checkout:

```sh
make build lint test sec
make docs-build
```

The [test suite](https://github.com/psyb0t/blood-onnx/tree/main/tests) compares the native CLI with Python ONNX Runtime for dynamic and empty batches, multiple named inputs and outputs, scalar tensors, exact 64-bit integers, and external weights. It also checks malformed payloads and runtime failures. The project tests Linux x86-64.

```sh
make build lint test sec
make test-forecaster FORECASTER_DIR=/path/to/forecaster/export
```

The forecaster directory should contain `model.json`, `io_examples.json`, and the corresponding ONNX file. The check compares both saved examples and seeded input variations to Python ONNX Runtime, and compares the saved examples to their recorded outputs. It checks inference parity. Feature extraction and forecasting accuracy belong to the model project.

On a host with NVIDIA Container Toolkit, run the GPU parity check with an unpacked [ONNX Runtime 1.32.0 CUDA 12 release archive](https://github.com/microsoft/onnxruntime/releases/tag/v1.32.0):

```sh
make test-cuda ORT_CUDA_DIR=/path/to/onnxruntime-linux-x64-gpu_cuda12-1.32.0
```

This runs a matrix multiplication with CPU fallback disabled and compares its result with Python ONNX Runtime on CPU.

## Regenerate the model bindings

Run `make generate` after updating the vendored ONNX schema. The generator keeps explicit field presence, which allows attributes to distinguish values such as zero from an unset field. The schema and its Apache 2.0 license are in [blood_onnx/schema](https://github.com/psyb0t/blood-onnx/tree/main/blood_onnx/schema). Run `make blood-lock` after changing Blood dependencies.

## Site dependency audit

Run `make docs-audit` to audit the locked Docusaurus packages. Docusaurus 3.10.2 includes `html-minifier-terser` 8.0.0, which is covered by [GHSA-8hjf-fpv2-qp3w](https://github.com/advisories/GHSA-8hjf-fpv2-qp3w) and [GHSA-fqqw-8w82-9whr](https://github.com/advisories/GHSA-fqqw-8w82-9whr). The site builds from versioned Markdown and selects the SWC HTML minimizer. The audit exceptions cover those two advisories until the dependency can be removed or replaced.

## Releases

The package version lives in `blood_onnx/package.blood`. The branch workflow runs the code checks. A version tag waits for that exact commit to pass those checks before publishing the GitHub release and ClawHub skill. The [documentation workflow](https://github.com/psyb0t/blood-onnx/blob/main/.github/workflows/docs.yml) publishes the Docusaurus site from the default branch.
