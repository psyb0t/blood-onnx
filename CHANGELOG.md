# Changelog

## [0.1.1] - 2026-12-31

- Create and serialize ONNX models in Blood using graph, tensor, and operator types from the ONNX schema.
- Run the matrix multiplication and bias example with `make model-example`. The test suite checks the resulting file with the ONNX checker and compares its output with Python inference.
- Publish Markdown copies of the guides, including the authoring example, through the documentation site's `llms.txt` index.

## [0.1.0] - 2026-12-30

- Run local ONNX models from Blood using Microsoft ONNX Runtime.
- Inspect and run models from the CLI with named dense tensors and JSON input and output.
- Select CPU or CUDA inference, with an option to reject CPU fallback.
- Verify model outputs against Python ONNX Runtime, including the market range forecaster exports.

[0.1.1]: https://github.com/psyb0t/blood-onnx/releases/tag/v0.1.1
[0.1.0]: https://github.com/psyb0t/blood-onnx/releases/tag/v0.1.0
