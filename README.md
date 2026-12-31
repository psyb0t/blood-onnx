# blood-onnx

[![CI](https://github.com/psyb0t/blood-onnx/actions/workflows/pipeline.yml/badge.svg?branch=main)](https://github.com/psyb0t/blood-onnx/actions/workflows/pipeline.yml)
[![Version](https://raw.githubusercontent.com/psyb0t/blood-onnx/badges/version.svg)](https://github.com/psyb0t/blood-onnx/releases)
[![License](https://raw.githubusercontent.com/psyb0t/blood-onnx/badges/license.svg)](LICENSE)

Create ONNX models in Blood and run them with Microsoft ONNX Runtime. Inspect a model's inputs and outputs with the CLI, or call the Blood library to run a batch of named tensors. The CLI runs without Python.

[Documentation](https://psyb0t.github.io/blood-onnx/) · [Agent index](https://psyb0t.github.io/blood-onnx/llms.txt) · [Full agent docs](https://psyb0t.github.io/blood-onnx/llms-full.txt) · [Buy me a coffee](https://buymeacoffee.com/psyb0t)

## Contents

- [Build and run](#build-and-run)
- [Author a model](#author-a-model)
- [Install in a Blood project](#install-in-a-blood-project)
- [Verification](#verification)
- [Agent skill](#agent-skill)
- [Security and license](#security-and-license)

## Build and run

The Docker development image pins Blood 0.0.28 and ONNX Runtime 1.32.0 for Linux x86-64. Model directories and input files are mounted read-only. The runner executes without network access.

```sh
make build
make inspect MODEL=/path/to/model.onnx
make -s run MODEL=/path/to/model.onnx INPUTS=/path/to/inputs.json
```

Use [the quick start](https://psyb0t.github.io/blood-onnx/getting-started/) for native builds and CUDA. The [tensor format](https://psyb0t.github.io/blood-onnx/api/#json-input-and-output) describes the JSON fields needed to run a model.

## Author a model

From a checkout, build the Blood example and inspect its output:

```sh
make model-example
make inspect MODEL=.build/matmul-add.onnx
```

The example writes a model that multiplies a batch by a weight matrix and adds a bias to each row. See the [authoring guide](https://psyb0t.github.io/blood-onnx/authoring/) for the graph API and the [example source](examples/author/main.blood) for the full program.

## Install in a Blood project

Install the ONNX Runtime development headers and shared library, then add the dependency from your project directory:

```sh
blood pkg add github:psyb0t/blood-onnx@v0.1.1 --path blood_onnx --allow-ffi
```

Provide `blood_onnx.Runtime` at the application boundary. Call `blood_onnx.inspect` for metadata and `blood_onnx.run` for inference. See the [API guide](https://psyb0t.github.io/blood-onnx/api/).

## Verification

```sh
make build lint test sec
```

The suite compares real native inference with Python ONNX Runtime. The [development guide](https://psyb0t.github.io/blood-onnx/development/) also shows how to verify market range forecaster exports and test CUDA with CPU fallback disabled.

## Agent skill

Use the [blood-onnx skill](.agents/skills/blood-onnx/SKILL.md) when integrating a model into a Blood application or checking its output against a reference implementation.

## Security and license

Use [private vulnerability reporting](https://github.com/psyb0t/blood-onnx/security/advisories/new) for security issues. The code is available under the [MIT license](LICENSE). The vendored ONNX schema is distributed under the [Apache 2.0 license](blood_onnx/schema/LICENSE).
