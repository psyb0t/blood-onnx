import hashlib
import json
import os
from pathlib import Path

import numpy as np
from support import infer, python_session, unpack

RTOL = 1e-6
ATOL = 1e-6
FIXTURE_RTOL = 1e-4
VARIATION_COUNT = 128
VARIATION_SEED = 783
MODEL_INPUT = "features"


def test_forecast_reference(runner: Path, tmp_path: Path) -> None:
    directory = Path(os.environ["FORECASTER_DIR"])
    manifest = json.loads((directory / "model.json").read_text())
    examples = json.loads((directory / "io_examples.json").read_text())
    columns = manifest["features"]
    model = directory / manifest["onnx"]
    saved = np.array(
        [[example["features"][column] for column in columns] for example in examples],
        dtype=np.float32,
    )
    generator = np.random.default_rng(VARIATION_SEED)
    sample_rows = generator.choice(len(saved), VARIATION_COUNT)
    variations = generator.uniform(0.95, 1.05, size=(VARIATION_COUNT, len(columns)))
    batch = np.concatenate(
        (saved, (saved[sample_rows] * variations).astype(np.float32))
    )
    session = python_session(model)
    output_name = session.get_outputs()[0].name
    expected_saved = np.array([row["outputs"][output_name] for row in examples])
    first_axis = session.get_inputs()[0].shape[0]
    if isinstance(first_axis, int):
        assert first_axis == 1
        chunks = [batch[index : index + 1] for index in range(len(batch))]
    else:
        chunks = [batch]

    actual_chunks = []
    reference_chunks = []
    for chunk in chunks:
        feeds = {MODEL_INPUT: chunk}
        outputs = infer(runner, model, feeds, tmp_path)
        assert [output["name"] for output in outputs] == [output_name]
        actual_chunks.append(unpack(outputs[0]))
        reference_chunks.append(session.run([output_name], feeds)[0])
    got = np.concatenate(actual_chunks)
    reference = np.concatenate(reference_chunks)
    np.testing.assert_allclose(got, reference, rtol=RTOL, atol=ATOL)
    fixture_error = float(
        np.max(
            np.abs(got[: len(saved)] - expected_saved)
            / np.maximum(1, abs(expected_saved))
        )
    )
    assert fixture_error <= FIXTURE_RTOL
    max_difference = float(np.max(np.abs(got - reference)))
    with model.open("rb") as model_file:
        digest = hashlib.file_digest(model_file, "sha256").hexdigest()
    print(
        f"{model.name} sha256={digest} shape={batch.shape}->{got.shape} "
        f"python_max_abs={max_difference:.9g} fixture_scaled_error={fixture_error:.9g}"
    )
