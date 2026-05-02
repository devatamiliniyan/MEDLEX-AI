"""
predictor/severity.py — Severity engine for MedLex.
"""

from __future__ import annotations
from dataclasses import dataclass
from statistics import mean


@dataclass
class SeverityResult:
    score: float = 0.0
    level: str = "Mild"
    emoji: str = "💚"
    color: str = "#2E7D32"


def compute_severity(confirmed_symptoms: list, symptom_weights: dict | None = None) -> SeverityResult:
    """
    Average severity weights of confirmed symptoms.
    Classification: Mild(<2), Moderate(2-4), High(4-6), Critical(≥6)
    """
    if not confirmed_symptoms:
        return SeverityResult()

    weights = []
    for s in confirmed_symptoms:
        if hasattr(s, "weight"):
            weights.append(s.weight)
        elif symptom_weights:
            sym = s if isinstance(s, str) else str(s)
            weights.append(symptom_weights.get(sym, 3))
        else:
            weights.append(3)

    if not weights:
        return SeverityResult()

    avg = mean(weights)

    if avg < 2:
        return SeverityResult(score=round(avg, 2), level="Mild", emoji="💚", color="#2E7D32")
    elif avg < 4:
        return SeverityResult(score=round(avg, 2), level="Moderate", emoji="💛", color="#F57F17")
    elif avg < 6:
        return SeverityResult(score=round(avg, 2), level="High", emoji="⚠️", color="#E65100")
    else:
        return SeverityResult(score=round(avg, 2), level="Critical", emoji="🚨", color="#B71C1C")
