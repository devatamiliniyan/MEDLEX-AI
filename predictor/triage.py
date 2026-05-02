"""
predictor/triage.py — Emergency triage engine for MedLex.

Runs BEFORE any NLP or ML inference. O(k) keyword scan only.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from config import EMERGENCY_KEYWORDS

EMERGENCY_CONTACTS = [
    ("Ambulance", "102 / 108"),
    ("Medical Helpline", "1800-180-1104"),
    ("Police", "100"),
    ("Disaster Management", "108"),
]


@dataclass
class TriageResult:
    is_emergency: bool = False
    matched_keywords: list[str] = field(default_factory=list)
    emergency_contacts: list[tuple[str, str]] = field(default_factory=list)


def check_emergency(text: str) -> TriageResult:
    """
    Scan text for emergency red-flag keywords.
    Returns TriageResult immediately — no ML inference involved.
    """
    if not text:
        return TriageResult()

    text_lower = text.lower()
    matched = [kw for kw in EMERGENCY_KEYWORDS if kw in text_lower]

    if matched:
        return TriageResult(
            is_emergency=True,
            matched_keywords=matched,
            emergency_contacts=EMERGENCY_CONTACTS,
        )
    return TriageResult()
