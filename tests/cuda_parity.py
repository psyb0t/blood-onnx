"""Generate and verify a GPU fixture using the pinned Python CPU runtime."""

import argparse
import json
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper
from support import Payload, pack, python_session, unpack

MODEL_NAME = "matmul.onnx"
INPUTS_NAME = "inputs.json"
REFERENCE_NAME = "expected.json"
OUTPUTS_NAME = "output.json"
PRODUCT = "product"


def prepare(directory: Path) -> None:
    a = np.arange(6, dtype=np.float32).reshape(2, 3)
    b = np.arange(6, dtype=np.float32).reshape(3, 2)
    feeds = {"a": a, "b": b}
    ports = [
        helper.make_tensor_value_info(name, TensorProto.FLOAT, arr.shape)
        for name, arr in feeds.items()
    ]
    output = helper.make_tensor_value_info(PRODUCT, TensorProto.FLOAT, [2, 2])
    graph = helper.make_graph(
        [helper.make_node("MatMul", list(feeds), [PRODUCT])],
        "CudaParity",
        ports,
        [output],
    )
    model = helper.make_model(
        graph, ir_version=9, opset_imports=[helper.make_opsetid("", 17)]
    )
    onnx.checker.check_model(model)
    model_path = directory / MODEL_NAME
    onnx.save(model, model_path)
    (directory / INPUTS_NAME).write_text(
        json.dumps([pack(name, arr) for name, arr in feeds.items()])
    )
    reference = python_session(model_path).run([PRODUCT], feeds)[0]
    assert isinstance(reference, np.ndarray)
    (directory / REFERENCE_NAME).write_text(json.dumps(reference.tolist()))


def verify(directory: Path) -> None:
    expected = np.array(json.loads((directory / REFERENCE_NAME).read_text()))
    outputs: list[Payload] = json.loads((directory / OUTPUTS_NAME).read_text())
    assert [output["name"] for output in outputs] == [PRODUCT]
    actual = unpack(outputs[0])
    np.testing.assert_array_equal(actual, expected)
    print(f"CUDA-only MatMul matches Python ONNX Runtime CPU: {actual.tolist()}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["prepare", "verify"])
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    action = prepare if args.command == "prepare" else verify
    action(args.directory)


if __name__ == "__main__":
    main()
