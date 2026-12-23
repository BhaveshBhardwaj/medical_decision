"""Translate free-text symptoms into the DDXPlus evidence codes the model was trained on."""

import re

# Phrase -> (evidence code, value keyword). A value keyword is needed for multi-choice
# evidences: the encoder only knows "E_55_@_V_x", so a bare "E_55" would be dropped.
KEYWORDS: dict[str, tuple[str, str | None]] = {
    "fever": ("E_91", None),
    "high fever": ("E_91", None),
    "cough": ("E_201", None),
    "chest pain": ("E_55", "chest"),
    "pain chest": ("E_55", "chest"),
    "chest pain at rest": ("E_14", None),
    "shortness of breath": ("E_66", None),
    "breathless": ("E_66", None),
    "sweating": ("E_50", None),
    "sweat": ("E_50", None),
    "palpitations": ("E_155", None),
    "heart racing": ("E_155", None),
    "runny nose": ("E_181", None),
    "congestion": ("E_181", None),
    "sore throat": ("E_97", None),
    "pain swallowing": ("E_97", None),
    "vomiting": ("E_211", None),
    "nausea": ("E_148", None),
    "diarrhea": ("E_51", None),
    "dizziness": ("E_82", None),
    "lightheaded": ("E_82", None),
    "rash": ("E_129", None),
    "skin lesion": ("E_129", None),
}


def _contains_phrase(phrase: str, text: str) -> bool:
    return re.search(rf"\b{re.escape(phrase)}\b", text.lower()) is not None


class SymptomMapper:
    def __init__(self, evidences: dict, known_codes):
        self.evidences = evidences
        self.known_codes = set(known_codes)

    def resolve(self, text: str) -> list[str]:
        """Return encoder codes for a symptom, or an empty list if it is not understood."""
        phrase = " ".join(text.lower().split())
        if not phrase:
            return []
        if phrase in KEYWORDS:
            return self._expand(*KEYWORDS[phrase])
        for code, evidence in self.evidences.items():
            if (
                _contains_phrase(phrase, evidence.get("question_en", ""))
                and code in self.known_codes
            ):
                return [code]
        return []

    def _expand(self, code: str, value_keyword: str | None) -> list[str]:
        if value_keyword is None:
            return [code] if code in self.known_codes else []
        meanings = self.evidences.get(code, {}).get("value_meaning", {})
        candidates = [
            f"{code}_@_{value}"
            for value, meaning in meanings.items()
            if _contains_phrase(value_keyword, meaning.get("en", ""))
        ]
        return [candidate for candidate in candidates if candidate in self.known_codes]
