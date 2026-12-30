# Security policy

Report vulnerabilities through [GitHub private vulnerability reporting](https://github.com/psyb0t/blood-onnx/security/advisories/new). Include the Blood and ONNX Runtime versions, your platform, and a minimal example. Share model or tensor data only if it can be disclosed.

The library calls ONNX Runtime inside the application process. Keep that runtime current. Only load models and external weight files from sources you trust. When you need to run an untrusted model, isolate it in a process with no network access, read-only model files, and resource limits.

See the [security guide](https://psyb0t.github.io/blood-onnx/security/) for the files and privileges involved in inference.
