"""Triage policy: maps every DDXPlus pathology to an urgency level.

This is the single source of truth used by training, preprocessing and inference.
The levels are engineering defaults and must be reviewed by a clinician before any
real-world use.
"""

RED = "Red"  # Emergency: hospital now
YELLOW = "Yellow"  # Urgent: see a doctor within 24 hours
GREEN = "Green"  # Routine: self-care or GP

TRIAGE_LEVELS = {
    RED: {
        "Acute COPD exacerbation / infection",
        "Acute pulmonary edema",
        "Anaphylaxis",
        "Boerhaave",
        "Bronchospasm / acute asthma exacerbation",
        "Ebola",
        "Epiglottitis",
        "Guillain-Barré syndrome",
        "Larygospasm",  # spelling follows the dataset
        "Myasthenia gravis",
        "Myocarditis",
        "PSVT",
        "Possible NSTEMI / STEMI",
        "Pulmonary embolism",
        "Spontaneous pneumothorax",
        "Unstable angina",
    },
    YELLOW: {
        "Acute dystonic reactions",
        "Acute otitis media",
        "Anemia",
        "Atrial fibrillation",
        "Bronchiectasis",
        "Bronchiolitis",
        "Bronchitis",
        "Chagas",
        "Cluster headache",
        "Croup",
        "HIV (initial infection)",
        "Influenza",
        "Localized edema",
        "Pancreatic neoplasm",
        "Panic attack",
        "Pericarditis",
        "Pneumonia",
        "Pulmonary neoplasm",
        "SLE",
        "Sarcoidosis",
        "Scombroid food poisoning",
        "Spontaneous rib fracture",
        "Stable angina",
        "Tuberculosis",
        "Whooping cough",
    },
    GREEN: {
        "Acute laryngitis",
        "Acute rhinosinusitis",
        "Allergic sinusitis",
        "Chronic rhinosinusitis",
        "GERD",
        "Inguinal hernia",
        "URTI",
        "Viral pharyngitis",
    },
}

PATHOLOGY_TO_LEVEL = {
    pathology: level for level, names in TRIAGE_LEVELS.items() for pathology in names
}

# An emergency is flagged even when it is unlikely; missing one is worse than a false alarm.
RED_THRESHOLD = 0.01
YELLOW_THRESHOLD = 0.15


def level_for(pathology: str) -> str:
    """Return the triage level. Unmapped conditions are Yellow, never silently Green."""
    return PATHOLOGY_TO_LEVEL.get(pathology, YELLOW)


def decide(probabilities: dict[str, float]) -> tuple[str, str]:
    """Combine all pathology probabilities into one (level, reason) decision."""
    if not probabilities:
        raise ValueError("probabilities must not be empty")

    ranked = sorted(probabilities.items(), key=lambda item: item[1], reverse=True)
    for name, probability in ranked:
        if level_for(name) == RED and probability >= RED_THRESHOLD:
            return RED, f"Possible {name} (emergency)"
    for name, probability in ranked:
        if level_for(name) == YELLOW and probability >= YELLOW_THRESHOLD:
            return YELLOW, f"Suspected {name}"

    top_name = ranked[0][0]
    return level_for(top_name), f"Suspected {top_name}"
