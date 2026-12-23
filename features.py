"""Feature construction shared by training and inference, so the two cannot drift apart."""

import numpy as np
from scipy.sparse import csr_matrix, hstack

SEX_TO_INT = {"F": 0, "M": 1}
MAX_AGE = 120


def build_matrix(symptom_encoder, evidence_lists, ages, sexes) -> csr_matrix:
    """Columns: one-hot evidences, sex, age / 100."""
    ages = np.asarray(ages, dtype=float)
    if np.isnan(ages).any() or (ages < 0).any() or (ages > MAX_AGE).any():
        raise ValueError(f"age must be between 0 and {MAX_AGE}")
    unknown = set(sexes) - set(SEX_TO_INT)
    if unknown:
        raise ValueError(f"sex must be 'M' or 'F', got {sorted(map(str, unknown))}")

    evidence = csr_matrix(symptom_encoder.transform(evidence_lists))
    sex_column = csr_matrix(np.array([[SEX_TO_INT[sex]] for sex in sexes], dtype=float))
    age_column = csr_matrix(ages.reshape(-1, 1) / 100.0)
    return hstack([evidence, sex_column, age_column], format="csr")
