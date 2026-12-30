import base64
import json
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import pytest
from numpy.typing import NDArray
from onnx import TensorProto, helper
from support import infer, invoke, pack, python_session, unpack

FLOAT = TensorProto.FLOAT
INT64 = TensorProto.INT64
BOOL = TensorProto.BOOL
MODEL_OPSET = 17
MODEL_IR = 9
CLI_USAGE_ERROR = 2
CLI_RUN_ERROR = 1
MAX_I64 = 2**63 - 1
EXACT_LARGE_INTEGER = 2**53 + 1


def write_model(path: Path, graph: onnx.GraphProto) -> Path:
    model = helper.make_model(
        graph, ir_version=MODEL_IR, opset_imports=[helper.make_opsetid("", MODEL_OPSET)]
    )
    onnx.checker.check_model(model)
    onnx.save(model, path)
    return path


@pytest.fixture
def multi_model(tmp_path: Path) -> Path:
    features = helper.make_tensor_value_info("features", FLOAT, ["batch", 2])
    ids = helper.make_tensor_value_info("ids", INT64, ["batch"])
    value = helper.make_tensor_value_info("value", FLOAT, ["batch", 2])
    echoed = helper.make_tensor_value_info("echoed", INT64, ["batch"])
    bias = helper.make_tensor("bias", FLOAT, [2], [1, -2])
    graph = helper.make_graph(
        [
            helper.make_node("Add", ["features", "bias"], ["value"]),
            helper.make_node("Identity", ["ids"], ["echoed"]),
        ],
        "MultiInput",
        [features, ids],
        [value, echoed],
        [bias],
    )
    return write_model(tmp_path / "multi.onnx", graph)


@pytest.mark.parametrize("batch", [0, 1, 7])
def test_dynamic_named_inputs(
    runner: Path, multi_model: Path, tmp_path: Path, batch: int
) -> None:
    feeds: dict[str, NDArray[Any]] = {
        "ids": np.arange(batch, dtype=np.int64) + EXACT_LARGE_INTEGER,
        "features": np.arange(batch * 2, dtype=np.float32).reshape(batch, 2),
    }
    reference = python_session(multi_model).run(None, feeds)
    result = infer(runner, multi_model, feeds, tmp_path)
    assert [item["name"] for item in result] == ["value", "echoed"]
    assert [item["element_type"] for item in result] == [FLOAT, INT64]
    assert [item["shape"] for item in result] == [[batch, 2], [batch]]
    for item, expected in zip(result, reference, strict=True):
        np.testing.assert_array_equal(unpack(item), expected)


def test_inspect(runner: Path, multi_model: Path) -> None:
    result = invoke(runner, "inspect", multi_model)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == {
        "inputs": [
            {"name": "features", "element_type": FLOAT, "shape": [-1, 2]},
            {"name": "ids", "element_type": INT64, "shape": [-1]},
        ],
        "outputs": [
            {"name": "value", "element_type": FLOAT, "shape": [-1, 2]},
            {"name": "echoed", "element_type": INT64, "shape": [-1]},
        ],
    }


def test_scalar_and_unicode_name(runner: Path, tmp_path: Path) -> None:
    input_name = "válue"
    graph = helper.make_graph(
        [helper.make_node("Not", [input_name], ["negated"])],
        "Scalar",
        [helper.make_tensor_value_info(input_name, BOOL, [])],
        [helper.make_tensor_value_info("negated", BOOL, [])],
    )
    model = write_model(tmp_path / "scalar.onnx", graph)
    feeds = {input_name: np.array(True, dtype=np.bool_)}
    result = infer(runner, model, feeds, tmp_path)
    assert len(result) == 1
    assert result[0]["shape"] == []
    np.testing.assert_array_equal(
        unpack(result[0]), python_session(model).run(None, feeds)[0]
    )


def test_external_weights(runner: Path, tmp_path: Path) -> None:
    weights = onnx.numpy_helper.from_array(np.array([2, 4], dtype=np.float32), "bias")
    graph = helper.make_graph(
        [helper.make_node("Add", ["features", "bias"], ["result"])],
        "External",
        [helper.make_tensor_value_info("features", FLOAT, [2])],
        [helper.make_tensor_value_info("result", FLOAT, [2])],
        [weights],
    )
    model = helper.make_model(
        graph, ir_version=MODEL_IR, opset_imports=[helper.make_opsetid("", MODEL_OPSET)]
    )
    path = tmp_path / "external.onnx"
    onnx.save_model(
        model,
        path,
        save_as_external_data=True,
        location="weights.bin",
        size_threshold=0,
    )
    assert (tmp_path / "weights.bin").is_file()
    feeds = {"features": np.array([3, 5], dtype=np.float32)}
    result = infer(runner, path, feeds, tmp_path)
    np.testing.assert_array_equal(
        unpack(result[0]), python_session(path).run(None, feeds)[0]
    )


@pytest.mark.parametrize(
    ("case", "diagnostic"),
    [
        ("missing", "missing required"),
        ("unknown", "unknown model input"),
        ("duplicate", "duplicate model input"),
        ("bad_bytes", "data size"),
        ("negative_shape", "data size"),
        ("overflow_shape", "data size"),
        ("wrong_dtype", "Unexpected input data type"),
        ("wrong_shape", "invalid dimensions"),
        ("bad_base64", "Base64"),
        ("bad_bool", "data size"),
        ("bad_json", "JSON"),
    ],
)
def test_invalid_inputs(
    runner: Path, multi_model: Path, tmp_path: Path, case: str, diagnostic: str
) -> None:
    features: dict[str, Any] = dict(
        pack("features", np.zeros((1, 2), dtype=np.float32))
    )
    ids = pack("ids", np.array([1], dtype=np.int64))
    tensors: list[Any] = [features, ids]
    match case:
        case "missing":
            tensors.pop()
        case "unknown":
            features["name"] = "missing"
        case "duplicate":
            tensors.append(features)
        case "bad_bytes":
            features["data_base64"] = ""
        case "negative_shape":
            features["shape"] = [-1, 2]
        case "overflow_shape":
            features["shape"] = [MAX_I64, 3]
        case "wrong_dtype":
            tensors[0] = pack("features", np.zeros((1, 2), dtype=np.float64))
        case "wrong_shape":
            tensors[0] = pack("features", np.zeros((1, 3), dtype=np.float32))
        case "bad_base64":
            features["data_base64"] = "*"
        case "bad_bool":
            features["element_type"] = BOOL
            features["shape"] = [1]
            features["data_base64"] = base64.b64encode(b"\x02").decode()
    source = tmp_path / "input.json"
    source.write_text("{" if case == "bad_json" else json.dumps(tensors))
    result = invoke(runner, "run", multi_model, source)
    assert result.returncode == CLI_RUN_ERROR, (result.stderr, result.returncode)
    assert result.stdout == ""
    assert diagnostic.casefold() in result.stderr.casefold()


def test_bad_files_and_cli_usage(
    runner: Path, tmp_path: Path, multi_model: Path
) -> None:
    not_model = tmp_path / "corrupt.onnx"
    not_model.write_bytes(b"this is not ONNX data")
    for path in (not_model, tmp_path / "missing.onnx"):
        result = invoke(runner, "inspect", path)
        assert result.returncode == CLI_RUN_ERROR
        assert result.stdout == ""
        assert "ONNX Runtime:" in result.stderr

    result = invoke(runner, "run", multi_model, tmp_path / "absent.json")
    assert result.returncode == CLI_RUN_ERROR
    assert result.stdout == ""
    assert "Could not read" in result.stderr

    result = invoke(runner, "run", multi_model, not_model, "--cuda", "-1")
    assert result.returncode == CLI_USAGE_ERROR
    assert "nonnegative" in result.stderr

    result = invoke(runner)
    assert result.returncode == CLI_USAGE_ERROR
    assert "Usage:" in result.stderr


def test_cuda_unavailable(runner: Path, multi_model: Path, tmp_path: Path) -> None:
    path = tmp_path / "inputs.json"
    path.write_text("[]")
    result = invoke(runner, "run", multi_model, path, "--cuda", "0")
    assert result.returncode == CLI_RUN_ERROR
    assert result.stdout == ""
    assert "CUDA" in result.stderr


def test_string_tensor_is_rejected(runner: Path, tmp_path: Path) -> None:
    string = TensorProto.STRING
    graph = helper.make_graph(
        [helper.make_node("Identity", ["in"], ["out"])],
        "Strings",
        [helper.make_tensor_value_info("in", string, [1])],
        [helper.make_tensor_value_info("out", string, [1])],
    )
    path = write_model(tmp_path / "strings.onnx", graph)
    result = invoke(runner, "inspect", path)
    assert result.returncode == CLI_RUN_ERROR
    assert result.stdout == ""
    assert "unsupported tensor element type" in result.stderr
