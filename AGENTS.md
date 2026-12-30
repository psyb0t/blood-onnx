# blood-onnx

A Blood library and CLI for running dense tensors through Microsoft's ONNX Runtime. Run `make help` for operations. Use `make build lint test sec` before changing the native boundary or CLI, and `make test-forecaster FORECASTER_DIR=/path/to/export` to verify an existing forecaster model against Python.

The library lives in `blood_onnx/`, the executable in `cli/`, and cross-runtime tests in `tests/`. Shape, data type, tensor name and byte layout are part of the CLI contract. Keep ONNX Runtime resource ownership in the C shim and keep the JSON format independent of model-specific feature engineering. Keep local models and generated test data out of source control.
