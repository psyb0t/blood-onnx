from pathlib import Path

import numpy as np
import onnx
import pytest
from onnx.reference import ReferenceEvaluator
from support import infer, invoke, python_session, unpack


@pytest.fixture
def authored_model(runner: Path, tmp_path: Path) -> Path:
    author = runner.with_name("onnx-author-example")
    path = tmp_path / "matmul-add.onnx"
    result = invoke(author, path)
    assert result.returncode == 0, result.stderr
    return path


def test_authored_graph_passes_onnx_checker(authored_model: Path) -> None:
    model = onnx.load(authored_model)
    onnx.checker.check_model(model, full_check=True)
    assert [node.op_type for node in model.graph.node] == ["MatMul", "Add"]
    assert [port.name for port in model.graph.input] == ["x"]
    assert [port.name for port in model.graph.output] == ["y"]
    assert model.graph.input[0].type.tensor_type.shape.dim[0].dim_param == "batch"


@pytest.mark.parametrize("batch_size", [1, 4])
def test_authored_graph_matches_reference(
    authored_model: Path, runner: Path, tmp_path: Path, batch_size: int
) -> None:
    x = np.arange(batch_size * 3, dtype=np.float32).reshape(batch_size, 3)
    feeds = {"x": x}
    weights = np.array([[1, 2], [3, 4], [5, 6]], dtype=np.float32)
    bias = np.array([0.5, -1.0], dtype=np.float32)
    expected = x @ weights + bias
    (payload,) = infer(runner, authored_model, feeds, tmp_path)
    assert payload["name"] == "y"
    (python_output,) = python_session(authored_model).run(None, feeds)
    (reference_output,) = ReferenceEvaluator(str(authored_model)).run(None, feeds)
    np.testing.assert_array_equal(unpack(payload), expected, strict=True)
    np.testing.assert_array_equal(python_output, expected, strict=True)
    np.testing.assert_array_equal(reference_output, expected, strict=True)
