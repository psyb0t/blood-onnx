from pathlib import Path

import pytest


@pytest.fixture
def runner() -> Path:
    return Path(__file__).resolve().parents[1] / ".build" / "onnx-runner"
