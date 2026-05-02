"""
predictor/engine.py — Disease Predictor for MedLex (DxGPT v3).

Uses TF-IDF text features directly from patient symptom description.
Enriches results with DxGPT knowledge base (follow-ups, red flags, triage).
"""

from __future__ import annotations
import logging
from dataclasses import dataclass, field
from typing import Optional
import numpy as np
from config import HIGH_RISK_DISEASES

logger = logging.getLogger(__name__)


@dataclass
class AltResult:
    disease: str
    confidence: float
    icd10: str = ""


@dataclass
class PredictionResult:
    disease: str = "General Health Concern"
    confidence: float = 0.0
    source: str = "ML"
    icd10: str = ""
    body_system: str = ""
    triage: str = "See GP"
    followup_questions: list[str] = field(default_factory=list)
    red_flags: list[str] = field(default_factory=list)
    differentials: list[str] = field(default_factory=list)
    alternatives: list[AltResult] = field(default_factory=list)
    blocked_reason: Optional[str] = None
    overlap: int = 0


class DiseasePredictor:
    def __init__(self, knowledge_base=None, model_loader=None):
        self.kb = knowledge_base
        self.ml = model_loader

    def predict(
        self,
        confirmed_symptoms: list,
        session_text: str = "",
        tfidf_vector: Optional[np.ndarray] = None,
    ) -> PredictionResult:

        symptom_names = [
            s.symptom if hasattr(s, "symptom") else str(s)
            for s in confirmed_symptoms
        ]

        # Build prediction text — combine session text + extracted symptoms
        # This gives the TF-IDF model the richest possible input
        if session_text and session_text.strip():
            prediction_text = session_text.strip()
            # Append extracted symptom names as additional context
            if symptom_names:
                sym_text = " ".join(s.replace("_", " ") for s in symptom_names)
                prediction_text = f"{prediction_text} {sym_text}"
        elif symptom_names:
            prediction_text = " ".join(s.replace("_", " ") for s in symptom_names)
        else:
            return PredictionResult(
                disease="Please describe your symptoms",
                confidence=0.0,
                source="None",
                blocked_reason="I couldn't detect any symptoms. Please describe what you're feeling.",
            )

        # ── ML prediction from text ───────────────────────────────────────────
        ml_results: list[tuple[str, float]] = []
        if self.ml and getattr(self.ml, "MODEL_OK", False):
            try:
                ml_results = self.ml.get_top_n_from_text(prediction_text, n=10)
                logger.debug("ML top 3: %s", ml_results[:3])
            except Exception as e:
                logger.warning("ML prediction error: %s", e)

        if not ml_results:
            # Fallback: symptom overlap with old KB
            return self._overlap_fallback(symptom_names)

        # ── When only 1 symptom and low confidence — ask for more ────────────
        top_disease, top_conf = ml_results[0]
        top_conf_pct = round(top_conf * 100, 2)

        if len(symptom_names) <= 1 and top_conf_pct < 60:
            # Still return a result but with a note to add more symptoms
            # Get disease info for follow-up questions
            disease_info = {}
            if self.ml and hasattr(self.ml, "get_disease_info"):
                disease_info = self.ml.get_disease_info(top_disease)
            alternatives = [
                AltResult(disease=d, confidence=round(p * 100, 2))
                for d, p in ml_results[1:4]
            ]
            return PredictionResult(
                disease=top_disease,
                confidence=top_conf_pct,
                source="ML",
                icd10=disease_info.get("icd10", ""),
                body_system=disease_info.get("body_system", ""),
                triage="See GP",  # never escalate with just 1 symptom
                followup_questions=disease_info.get("followup_questions", []),
                red_flags=disease_info.get("red_flags", []),
                differentials=disease_info.get("differentials", []),
                alternatives=alternatives,
                blocked_reason="Please describe more symptoms for a more accurate prediction. What other symptoms do you have?",
            )

        # ── Safety gate for high-risk diseases ───────────────────────────────
        top_disease, top_conf = ml_results[0]
        top_conf_pct = round(top_conf * 100, 2)
        n_symptoms = len(symptom_names)

        top_lower = top_disease.lower()
        is_high_risk = any(
            hr.lower() in top_lower or top_lower in hr.lower()
            for hr in HIGH_RISK_DISEASES
        )

        if is_high_risk and n_symptoms < 3 and top_conf_pct < 60:
            # Demote to next non-high-risk disease
            for disease, conf in ml_results[1:]:
                d_lower = disease.lower()
                if not any(hr.lower() in d_lower or d_lower in hr.lower() for hr in HIGH_RISK_DISEASES):
                    top_disease = disease
                    top_conf_pct = round(conf * 100, 2)
                    break

        # ── Enrich with DxGPT knowledge base ─────────────────────────────────
        disease_info = {}
        if self.ml and hasattr(self.ml, "get_disease_info"):
            disease_info = self.ml.get_disease_info(top_disease)

        # ── Build alternatives ────────────────────────────────────────────────
        alternatives = []
        for disease, conf in ml_results[1:]:
            if disease == top_disease:
                continue
            d_info = self.ml.get_disease_info(disease) if self.ml else {}
            alternatives.append(AltResult(
                disease=disease,
                confidence=round(conf * 100, 2),
                icd10=d_info.get("icd10", ""),
            ))
            if len(alternatives) >= 5:
                break

        # ── Triage safety: never escalate to Call 999 with < 3 symptoms ──────
        triage = disease_info.get("triage", "See GP")
        if n_symptoms < 3 and triage in ("Call 999", "A&E"):
            triage = "See GP"

        return PredictionResult(
            disease=top_disease,
            confidence=top_conf_pct,
            source="ML",
            icd10=disease_info.get("icd10", ""),
            body_system=disease_info.get("body_system", ""),
            triage=triage,
            followup_questions=disease_info.get("followup_questions", []),
            red_flags=disease_info.get("red_flags", []),
            differentials=disease_info.get("differentials", []),
            alternatives=alternatives,
            blocked_reason=None,
        )

    def _overlap_fallback(self, symptom_names: list) -> PredictionResult:
        """Fallback when ML model not available."""
        if not self.kb or not self.kb.disease_symptoms:
            return PredictionResult(
                disease="General Viral Infection",
                confidence=30.0,
                source="Fallback",
                triage="See GP",
            )
        symptom_set = set(symptom_names)
        scores = {}
        for disease, ds_symptoms in self.kb.disease_symptoms.items():
            overlap = len(symptom_set & ds_symptoms)
            if overlap >= 1:
                scores[disease] = round((overlap / max(len(ds_symptoms), 1)) * 100, 2)

        if not scores:
            return PredictionResult(
                disease="General Health Concern",
                confidence=20.0,
                source="Fallback",
                triage="See GP",
            )

        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        top_disease, top_conf = ranked[0]
        alternatives = [
            AltResult(disease=d, confidence=c)
            for d, c in ranked[1:4]
        ]
        return PredictionResult(
            disease=top_disease,
            confidence=top_conf,
            source="Evidence",
            triage="See GP",
            alternatives=alternatives,
        )
