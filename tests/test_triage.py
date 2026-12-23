import joblib
import pytest

from app import ROOT
from symptoms import SymptomMapper
from triage import GREEN, PATHOLOGY_TO_LEVEL, RED, YELLOW, decide, level_for


def test_every_trained_pathology_has_an_explicit_level():
    classes = joblib.load(ROOT / "decoder_pathology.pkl").classes_
    assert set(map(str, classes)) == set(PATHOLOGY_TO_LEVEL)


def test_unknown_condition_is_never_green():
    assert level_for("something new") == YELLOW


@pytest.mark.parametrize(
    "probabilities, expected",
    [
        ({"URTI": 0.97, "Epiglottitis": 0.03}, RED),
        ({"URTI": 0.995, "Epiglottitis": 0.005}, GREEN),
        ({"URTI": 0.8, "Pneumonia": 0.2}, YELLOW),
        ({"URTI": 0.9, "Pneumonia": 0.1}, GREEN),
    ],
)
def test_decide(probabilities, expected):
    assert decide(probabilities)[0] == expected


def test_chest_pain_maps_to_codes_the_encoder_knows():
    known = joblib.load(ROOT / "encoder_symptoms.pkl").classes_
    evidences = {
        "E_55": {
            "question_en": "Do you feel pain somewhere?",
            "value_meaning": {"V_100": {"en": "upper chest"}, "V_101": {"en": "ankle"}},
        }
    }
    assert SymptomMapper(evidences, known).resolve(" Chest  Pain ") == ["E_55_@_V_100"]


def test_free_text_matches_whole_words_only():
    mapper = SymptomMapper({"E_1": {"question_en": "Do you have a headache?"}}, ["E_1"])
    assert mapper.resolve("headache") == ["E_1"]
    assert mapper.resolve("ache") == []
    assert mapper.resolve("  ") == []
