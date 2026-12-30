import base64
import json
import subprocess
from collections.abc import Mapping
from pathlib import Path
from typing import Any, TypedDict

import numpy as np
import onnx
import onnxruntime as ort  # type: ignore[import-untyped]
from numpy.typing import NDArray

TIMEOUT_SECONDS = 30
CPU_PROVIDER = "CPUExecutionProvider"


class Payload(TypedDict):
    name: str
    element_type: int
    shape: list[int]
    data_base64: str


def pack(name: str, values: NDArray[Any]) -> Payload:
    return {
        "name": name,
        "element_type": int(onnx.helper.np_dtype_to_tensor_dtype(values.dtype)),
        "shape": list(values.shape),
        "data_base64": base64.b64encode(values.tobytes(order="C")).decode("ascii"),
    }


def unpack(payload: Payload) -> NDArray[Any]:
    dtype = onnx.helper.tensor_dtype_to_np_dtype(payload["element_type"])
    raw = base64.b64decode(payload["data_base64"], validate=True)
    return np.frombuffer(raw, dtype=dtype).reshape(payload["shape"])


def invoke(runner: Path, *args: Path | str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [runner, *args],
        capture_output=True,
        text=True,
        timeout=TIMEOUT_SECONDS,
        check=False,
    )


def infer(
    runner: Path,
    model: Path,
    inputs: Mapping[str, NDArray[Any]],
    temporary: Path,
) -> list[Payload]:
    source = temporary / "inputs.json"
    source.write_text(
        json.dumps([pack(name, values) for name, values in inputs.items()])
    )
    result = invoke(runner, "run", model, source)
    assert result.returncode == 0, result.stderr
    payloads: list[Payload] = json.loads(result.stdout)
    return payloads


def python_session(model: Path) -> ort.InferenceSession:
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    return ort.InferenceSession(
        str(model), sess_options=options, providers=[CPU_PROVIDER]
    )
