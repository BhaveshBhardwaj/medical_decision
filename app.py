"""Command-line triage assistant built on the DDXPlus differential-diagnosis model."""

import argparse
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import xgboost as xgb

from features import build_matrix
from symptoms import SymptomMapper
from triage import decide, level_for

ROOT = Path(__file__).resolve().parent
DISCLAIMER = (
    "Research prototype. Not medical advice. In an emergency call your local emergency number."
)


@dataclass
class Assessment:
    level: str
    reason: str
    differential: list[tuple[str, float, str]]
    unrecognised: list[str] = field(default_factory=list)


class TriageAI:
    def __init__(self, model, symptom_encoder, pathology_encoder, evidences):
        self.model = model
        self.symptom_encoder = symptom_encoder
        self.pathology_encoder = pathology_encoder
        self.mapper = SymptomMapper(evidences, symptom_encoder.classes_)

    @classmethod
    def load(cls, root: Path = ROOT) -> "TriageAI":
        paths = {
            "model": root / "ddx_model_robust.json",
            "symptom encoder": root / "encoder_symptoms.pkl",
            "pathology encoder": root / "decoder_pathology.pkl",
            "evidences": root / "data" / "release_evidences.json",
        }
        missing = [f"{name} ({path})" for name, path in paths.items() if not path.exists()]
        if missing:
            raise FileNotFoundError(
                "Missing: "
                + ", ".join(missing)
                + ". Download DDXPlus and run train.py (see README)."
            )
        model = xgb.Booster()
        model.load_model(paths["model"])
        return cls(
            model,
            joblib.load(paths["symptom encoder"]),
            joblib.load(paths["pathology encoder"]),
            json.loads(paths["evidences"].read_text(encoding="utf-8")),
        )

    def predict(self, symptoms: list[str], age: int, sex: str, top_k: int = 3) -> Assessment:
        codes: list[str] = []
        unrecognised: list[str] = []
        for symptom in symptoms:
            resolved = self.mapper.resolve(symptom)
            codes.extend(resolved)
            if not resolved:
                unrecognised.append(symptom)
        if not codes:
            raise ValueError(f"None of the symptoms were recognised: {symptoms}")

        features = build_matrix(self.symptom_encoder, [codes], [age], [sex])
        scores = self.model.predict(xgb.DMatrix(features))[0]
        probabilities = {
            str(name): float(score) for name, score in zip(self.pathology_encoder.classes_, scores)
        }
        level, reason = decide(probabilities)
        top = [str(self.pathology_encoder.classes_[i]) for i in np.argsort(scores)[::-1][:top_k]]
        differential = [(name, probabilities[name], level_for(name)) for name in top]
        return Assessment(level, reason, differential, unrecognised)


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, epilog=DISCLAIMER)
    parser.add_argument("symptoms", nargs="+", help='e.g. "chest pain" sweating')
    parser.add_argument("--age", type=int, required=True)
    parser.add_argument("--sex", choices=["M", "F"], required=True)
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    try:
        result = TriageAI.load().predict(args.symptoms, args.age, args.sex)
    except (FileNotFoundError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1

    print(f"Triage: {result.level.upper()} - {result.reason}")
    for name, probability, level in result.differential:
        print(f"  {probability:6.1%}  {name} [{level}]")
    if result.unrecognised:
        print(f"WARNING: not understood and NOT considered: {', '.join(result.unrecognised)}")
    print(DISCLAIMER)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
