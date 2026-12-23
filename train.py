"""Train the XGBoost differential-diagnosis model on DDXPlus."""

import argparse
import ast
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import accuracy_score, log_loss, top_k_accuracy_score
from sklearn.preprocessing import LabelEncoder, MultiLabelBinarizer

from features import build_matrix

COLUMNS = ["AGE", "SEX", "PATHOLOGY", "EVIDENCES"]


def load_split(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, usecols=COLUMNS)
    frame["EVIDENCES"] = frame["EVIDENCES"].apply(ast.literal_eval)
    return frame


def to_dmatrix(frame, symptom_encoder, pathology_encoder) -> xgb.DMatrix:
    features = build_matrix(symptom_encoder, frame["EVIDENCES"], frame["AGE"], frame["SEX"])
    return xgb.DMatrix(features, label=pathology_encoder.transform(frame["PATHOLOGY"]))


def train(data_dir: Path, output_dir: Path, rounds: int, device: str) -> dict[str, float]:
    conditions = json.loads((data_dir / "release_conditions.json").read_text(encoding="utf-8"))
    pathology_encoder = LabelEncoder().fit(list(conditions))
    train_frame = load_split(data_dir / "train.csv")
    symptom_encoder = MultiLabelBinarizer(sparse_output=True).fit(train_frame["EVIDENCES"])

    train_set = to_dmatrix(train_frame, symptom_encoder, pathology_encoder)
    validation_set = to_dmatrix(
        load_split(data_dir / "validate.csv"), symptom_encoder, pathology_encoder
    )
    class_count = len(pathology_encoder.classes_)
    model = xgb.train(
        {
            "objective": "multi:softprob",
            "num_class": class_count,
            "eta": 0.05,
            "max_depth": 8,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "lambda": 1.0,
            "alpha": 0.1,
            "device": device,
            "tree_method": "hist",
            "eval_metric": ["merror", "mlogloss"],
            "seed": 42,
        },
        train_set,
        num_boost_round=rounds,
        evals=[(train_set, "train"), (validation_set, "validate")],
        early_stopping_rounds=20,
        verbose_eval=10,
    )

    test_set = to_dmatrix(load_split(data_dir / "test.csv"), symptom_encoder, pathology_encoder)
    labels = np.arange(class_count)
    truth = test_set.get_label().astype(int)
    scores = model.predict(test_set)
    metrics = {
        "accuracy": float(accuracy_score(truth, scores.argmax(axis=1))),
        "top3_accuracy": float(top_k_accuracy_score(truth, scores, k=3, labels=labels)),
        "log_loss": float(log_loss(truth, scores, labels=labels)),
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    model.save_model(output_dir / "ddx_model_robust.json")
    joblib.dump(symptom_encoder, output_dir / "encoder_symptoms.pkl")
    joblib.dump(pathology_encoder, output_dir / "decoder_pathology.pkl")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("."))
    parser.add_argument("--rounds", type=int, default=1000)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()
    for name, value in train(args.data_dir, args.output_dir, args.rounds, args.device).items():
        print(f"test {name}: {value:.4f}")


if __name__ == "__main__":
    main()
