"""
tests/test_triage.py — Unit tests for the Triage Engine.
"""
import pytest
from predictor.triage import check_emergency
from config import EMERGENCY_KEYWORDS


def test_chest_pain_triggers_emergency():
    result = check_emergency("I have chest pain and difficulty breathing")
    assert result.is_emergency is True


def test_heart_attack_triggers_emergency():
    result = check_emergency("I think I am having a heart attack")
    assert result.is_emergency is True


def test_stroke_triggers_emergency():
    result = check_emergency("I think I am having a stroke")
    assert result.is_emergency is True


def test_seizure_triggers_emergency():
    result = check_emergency("The patient had a seizure")
    assert result.is_emergency is True


def test_unconscious_triggers_emergency():
    result = check_emergency("The person is unconscious and not responding")
    assert result.is_emergency is True


def test_coma_triggers_emergency():
    result = check_emergency("Patient is in a coma")
    assert result.is_emergency is True


def test_all_keywords_trigger_emergency():
    for keyword in EMERGENCY_KEYWORDS:
        result = check_emergency(f"I have {keyword} right now")
        assert result.is_emergency is True, f"Keyword '{keyword}' did not trigger emergency"


def test_normal_symptoms_no_emergency():
    result = check_emergency("I have a mild headache and runny nose")
    assert result.is_emergency is False


def test_fever_no_emergency():
    result = check_emergency("I have high fever and chills for 3 days")
    assert result.is_emergency is False


def test_empty_input_no_emergency():
    result = check_emergency("")
    assert result.is_emergency is False


def test_none_input_no_emergency():
    result = check_emergency(None)
    assert result.is_emergency is False


def test_emergency_contacts_provided():
    result = check_emergency("I am having a heart attack")
    assert result.is_emergency is True
    assert len(result.emergency_contacts) > 0
    labels = [c[0] for c in result.emergency_contacts]
    assert "Ambulance" in labels


def test_matched_keywords_returned():
    result = check_emergency("I have chest pain and I think it is a heart attack")
    assert result.is_emergency is True
    assert len(result.matched_keywords) >= 1


def test_case_insensitive():
    result = check_emergency("CHEST PAIN is severe")
    assert result.is_emergency is True
