"""Print a quick quality report for a CSV, JSON or Parquet dataset."""

import argparse
from pathlib import Path

import pandas as pd

READERS = {".csv": pd.read_csv, ".json": pd.read_json, ".parquet": pd.read_parquet}
TARGET_HINTS = ("pathology", "diagnosis", "triage", "target")


def load(path: Path) -> pd.DataFrame:
    reader = READERS.get(path.suffix.lower())
    if reader is None:
        raise ValueError(f"Unsupported format {path.suffix!r}; use one of {', '.join(READERS)}")
    return reader(path)


def report(frame: pd.DataFrame) -> str:
    missing = frame.isna().sum()
    missing = missing[missing > 0].sort_values(ascending=False)
    lines = [
        f"rows: {len(frame)}  columns: {frame.shape[1]}",
        "\ntypes:\n" + frame.dtypes.to_string(),
        "\nmissing values:\n" + (missing.to_string() if len(missing) else "none"),
    ]
    for column in frame.columns:
        if any(hint in column.lower() for hint in TARGET_HINTS):
            shares = frame[column].value_counts(normalize=True).head(5)
            lines.append(f"\ntop classes in {column}:\n{shares.to_string()}")
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path, nargs="?", default=Path("data/train.csv"))
    print(report(load(parser.parse_args().path)))
