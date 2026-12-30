---
title: Security
description: Native execution, model files, and isolation when running ONNX inference.
---

The library runs Microsoft's ONNX Runtime in the caller's process. The Blood native grant permits this integration. Review the package and install the runtime from a trusted source.

The CLI reads the model, any external model weights, and the input file. It writes outputs to stdout and runtime diagnostics to stderr. It does not publish your files. For local checks, the Make targets disable container networking and mount the model and inputs read-only. Restrict filesystem access and set resource limits if you need to process untrusted files.

Report issues through [GitHub private vulnerability reporting](https://github.com/psyb0t/blood-onnx/security/advisories/new). Include a minimal reproduction that can be shared.
