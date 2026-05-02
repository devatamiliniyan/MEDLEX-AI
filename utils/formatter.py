"""
utils/formatter.py — Response formatter for MedLex (DxGPT v3).
"""

from __future__ import annotations


def format_response(
    prediction=None,
    nlp_result=None,
    severity=None,
    triage=None,
    kb=None,
    session_symptom_count: int = 0,
) -> dict:

    disease    = getattr(prediction, "disease", "Unknown") or "Unknown"
    confidence = getattr(prediction, "confidence", 0.0) or 0.0
    source     = getattr(prediction, "source", "ML") or "ML"
    blocked    = getattr(prediction, "blocked_reason", None)
    icd10      = getattr(prediction, "icd10", "") or ""
    body_system= getattr(prediction, "body_system", "") or ""
    triage_rec = getattr(prediction, "triage", "See GP") or "See GP"
    followups  = getattr(prediction, "followup_questions", []) or []
    red_flags  = getattr(prediction, "red_flags", []) or []
    differentials = getattr(prediction, "differentials", []) or []
    alts_raw   = getattr(prediction, "alternatives", []) or []

    alternatives = [
        {
            "disease":    a.disease if hasattr(a, "disease") else str(a),
            "confidence": a.confidence if hasattr(a, "confidence") else 0.0,
            "icd10":      a.icd10 if hasattr(a, "icd10") else "",
        }
        for a in alts_raw[:5]
    ]

    # Severity
    severity_level = getattr(severity, "level", "Mild") or "Mild"
    severity_score = getattr(severity, "score", 0.0) or 0.0
    severity_emoji = getattr(severity, "emoji", "💚") or "💚"

    # Clinical metadata — try DxGPT KB first, then old KB
    description = ""
    precautions: list[str] = []
    skip = ("Please describe your symptoms", "General Health Concern",
            "General Viral Infection", "Unknown")

    if disease not in skip:
        # Try old KB (symptom_Description.csv)
        if kb:
            description = kb.disease_descriptions.get(disease, "")
            if not description:
                for d, desc in kb.disease_descriptions.items():
                    if d.lower() == disease.lower():
                        description = desc
                        break
            raw_prec = kb.disease_precautions.get(disease, [])
            if not raw_prec:
                for d, prec in kb.disease_precautions.items():
                    if d.lower() == disease.lower():
                        raw_prec = prec
                        break
            precautions = [p for p in raw_prec
                           if p and str(p).strip().lower() not in ("nan", "none", "")]

    # Symptoms
    confirmed_raw = getattr(nlp_result, "confirmed_symptoms", []) or []
    negated_raw   = getattr(nlp_result, "negated_symptoms", []) or []

    confirmed_symptoms = [
        {
            "symptom":    s.symptom if hasattr(s, "symptom") else str(s),
            "weight":     s.weight if hasattr(s, "weight") else 3,
            "match_type": s.match_type if hasattr(s, "match_type") else "exact",
        }
        for s in confirmed_raw
    ]
    negated_symptoms = [
        {
            "symptom":    s.symptom if hasattr(s, "symptom") else str(s),
            "weight":     s.weight if hasattr(s, "weight") else 3,
            "match_type": s.match_type if hasattr(s, "match_type") else "exact",
        }
        for s in negated_raw
    ]

    # NLP extras
    sentiment       = getattr(nlp_result, "sentiment", {}) or {}
    empathy_prefix  = getattr(nlp_result, "empathy_prefix", "") or ""
    duration_phrases= getattr(nlp_result, "duration_phrases", []) or []
    symptom_duration= duration_phrases[0] if duration_phrases else ""

    # Emergency triage
    is_emergency = getattr(triage, "is_emergency", False) or False
    emergency_contacts = []
    if is_emergency:
        raw_contacts = getattr(triage, "emergency_contacts", []) or []
        emergency_contacts = [{"label": c[0], "number": c[1]} for c in raw_contacts]

    # Triage color
    triage_colors = {
        "Call 999": "#B71C1C",
        "A&E": "#E65100",
        "See GP": "#1565C0",
        "Self-care": "#2E7D32",
        "Pharmacist": "#00838F",
    }
    triage_color = triage_colors.get(triage_rec, "#1565C0")

    return {
        "disease":              disease,
        "confidence":           round(float(confidence), 2),
        "source":               source,
        "icd10":                icd10,
        "body_system":          body_system,
        "triage_recommendation":triage_rec,
        "triage_color":         triage_color,
        "followup_questions":   followups[:3],
        "red_flags":            red_flags,
        "differentials":        differentials[:5],
        "severity_level":       severity_level,
        "severity_score":       round(float(severity_score), 2),
        "severity_emoji":       severity_emoji,
        "description":          description,
        "precautions":          precautions,
        "confirmed_symptoms":   confirmed_symptoms,
        "negated_symptoms":     negated_symptoms,
        "alternatives":         alternatives,
        "emergency":            is_emergency,
        "emergency_contacts":   emergency_contacts,
        "empathy_prefix":       empathy_prefix,
        "sentiment":            sentiment,
        "duration_phrases":     duration_phrases,
        "symptom_duration":     symptom_duration,
        "session_symptom_count":session_symptom_count,
        "blocked_reason":       blocked,
    }
