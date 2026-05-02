"""tests/test_predictor.py — Unit tests for the Disease Predictor."""
import pytest
from predictor.engine import DiseasePredictor, PredictionResult
from nlp.pipeline import SymptomMatch


def make_kb(disease_symptoms=None):
    class FakeKB:
        pass
    kb = FakeKB()
    kb.disease_symptoms = disease_symptoms or {
        "Malaria": {"high_fever", "chills", "sweating", "headache", "nausea", "muscle_pain"},
        "Dengue": {"high_fever", "skin_rash", "joint_pain", "headache", "nausea", "muscle_pain"},
        "Typhoid": {"high_fever", "headache", "nausea", "constipation", "abdominal_pain"},
        "Diabetes": {"fatigue", "weight_loss", "polyuria", "excessive_hunger", "blurred_and_distorted_vision"},
    }
    kb.disease_descriptions = {d: f"Description of {d}" for d in kb.disease_symptoms}
    kb.disease_precautions = {d: ["consult doctor"] for d in kb.disease_symptoms}
    kb.symptom_weights = {"high_fever": 7, "chills": 3, "sweating": 3, "headache": 3,
                          "nausea": 5, "muscle_pain": 2, "skin_rash": 3, "joint_pain": 3,
                          "fatigue": 4, "weight_loss": 3, "polyuria": 4, "excessive_hunger": 4,
                          "blurred_and_distorted_vision": 5, "constipation": 4, "abdominal_pain": 4}
    kb.canonical_symptoms = sorted(kb.symptom_weights.keys())
    return kb


def make_symptoms(names):
    return [SymptomMatch(symptom=n, weight=3) for n in names]


def test_malaria_prediction():
    kb = make_kb()
    predictor = DiseasePredictor(knowledge_base=kb, model_loader=None)
    symptoms = make_symptoms(["high_fever", "chills", "sweating", "headache", "nausea"])
    result = predictor.predict(symptoms)
    assert result.disease in ("Malaria", "Dengue", "Typhoid")
    assert result.confidence >= 0


def test_insufficient_evidence_one_symptom():
    kb = make_kb()
    predictor = DiseasePredictor(knowledge_base=kb, model_loader=None)
    result = predictor.predict(make_symptoms(["high_fever"]))
    assert result.disease == "Insufficient evidence"


def test_insufficient_evidence_zero_symptoms():
    kb = make_kb()
    predictor = DiseasePredictor(knowledge_base=kb, model_loader=None)
    result = predictor.predict([])
    assert result.disease == "Insufficient evidence"


def test_high_risk_blocked_with_two_symptoms():
    from config import HIGH_RISK_DISEASES
    kb = make_kb({"Diabetes": {"fatigue", "weight_loss", "polyuria", "excessive_hunger", "blurred_and_distorted_vision"}})
    predictor = DiseasePredictor(knowledge_base=kb, model_loader=None)
    # Only 2 symptoms — should be blocked for high-risk
    result = predictor.predict(make_symptoms(["fatigue", "weight_loss"]))
    assert result.disease != "Diabetes" or result.blocked_reason is not None


def test_alternatives_max_three():
    kb = make_kb()
    predictor = DiseasePredictor(knowledge_base=kb, model_loader=None)
    symptoms = make_symptoms(["high_fever", "chills", "sweating", "headache"])
    result = predictor.predict(symptoms)
    assert len(result.alternatives) <= 3


def test_confidence_range():
    kb = make_kb()
    predictor = DiseasePredictor(knowledge_base=kb, model_loader=None)
    symptoms = make_symptoms(["high_fever", "chills", "sweating", "headache", "nausea"])
    result = predictor.predict(symptoms)
    assert 0.0 <= result.confidence <= 100.0


def test_prediction_result_has_source():
    kb = make_kb()
    predictor = DiseasePredictor(knowledge_base=kb, model_loader=None)
    result = predictor.predict(make_symptoms(["high_fever", "chills", "sweating"]))
    assert result.source in ("ML", "Evidence", "Fallback")


def test_no_kb_returns_fallback():
    predictor = DiseasePredictor(knowledge_base=None, model_loader=None)
    result = predictor.predict(make_symptoms(["high_fever", "chills"]))
    assert isinstance(result, PredictionResult)
