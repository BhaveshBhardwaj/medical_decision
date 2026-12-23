"""Train on a tiny synthetic dataset and run inference with the saved artefacts."""

import json
import random

import pandas as pd
import pytest

from app import TriageAI
from train import train

PROFILES = {
    "Pneumonia": ["E_66", "E_91"],
    "URTI": ["E_181", "E_97"],
    "Unstable angina": ["E_14", "E_50"],
}


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    root = tmp_path_factory.mktemp("model")
    data = root / "data"
    data.mkdir()
    rng = random.Random(0)
    for split, size in {"train": 200, "validate": 40, "test": 40}.items():
        rows = []
        for index in range(size):
            pathology = list(PROFILES)[index % len(PROFILES)]
            rows.append(
                {
                    "AGE": rng.randint(20, 80),
                    "SEX": rng.choice("MF"),
                    "PATHOLOGY": pathology,
                    "EVIDENCES": str(PROFILES[pathology]),
                }
            )
        pd.DataFrame(rows).to_csv(data / f"{split}.csv", index=False)
    (data / "release_conditions.json").write_text(json.dumps(dict.fromkeys(PROFILES, {})))
    (data / "release_evidences.json").write_text("{}")
    return root, train(data, root, rounds=30, device="cpu")


def test_model_learns(trained):
    assert trained[1]["accuracy"] == 1.0


def test_prediction_and_warnings(trained):
    ai = TriageAI.load(trained[0])
    result = ai.predict(["chest pain at rest", "sweating", "gibberish"], age=65, sex="M")
    assert result.level == "Red"
    assert result.differential[0][0] == "Unstable angina"
    assert result.unrecognised == ["gibberish"]


@pytest.mark.parametrize(
    "symptoms, age, sex",
    [
        (["gibberish"], 30, "M"),
        (["cough"], 30, "F"),
        (["sweating"], -1, "M"),
        (["sweating"], 30, "X"),
    ],
)
def test_invalid_input_is_rejected(trained, symptoms, age, sex):
    with pytest.raises(ValueError):
        TriageAI.load(trained[0]).predict(symptoms, age, sex)


def test_missing_model_has_a_helpful_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="train.py"):
        TriageAI.load(tmp_path)
