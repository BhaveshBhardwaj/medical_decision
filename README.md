# Medical Decision

A command-line triage prototype. It turns plain-English symptoms into a ranked differential
diagnosis across 49 conditions, then into an urgency level: Red, Yellow or Green.

> **Not a medical device.** The triage levels in `triage.py` are engineering defaults and have
> not been reviewed by a clinician. Do not use this to make health decisions.

## How it works

1. `symptoms.py` maps each phrase to the DDXPlus evidence codes the model was trained on.
   Anything it cannot map is reported, never silently ignored.
2. `features.py` builds the feature vector (evidences, sex, age), shared by training and inference.
3. An XGBoost classifier scores all 49 conditions.
4. `triage.py` picks the level. An emergency is flagged from 1% probability, and an unmapped
   condition defaults to Yellow.

## Setup

```bash
pip install -r requirements.txt
```

The trained model and dataset are too large for Git. Download the English release of
[DDXPlus](https://figshare.com/articles/dataset/DDXPlus_Dataset_English_/22687585), extract the
CSV files and place them here:

```
data/train.csv  data/validate.csv  data/test.csv
data/release_conditions.json  data/release_evidences.json
```

Then train. This writes `ddx_model_robust.json` and refreshes both encoders:

```bash
python train.py                 # add --device cuda if you have a GPU
```

## Usage

```bash
python app.py "chest pain at rest" palpitations sweating --age 65 --sex M
python check_dataset.py data/train.csv
```

## Development

```bash
pip install -r requirements-dev.txt
ruff check . && pytest
```

The tests train a small model on synthetic data, so they do not need the dataset.
