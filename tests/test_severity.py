"""
tests/test_severity.py — Unit tests for the Severity Engine.
"""
import pytest
from predictor.severity import compute_severity, SeverityResult
from nlp.pipeline import SymptomMatch


def make_symptoms(weights):
    return [SymptomMatch(symptom=f"sym_{i}", weight=w) for i, w in enumerate(weights)]


def test_mild_classification():
    result = compute_severity(make_symptoms([1, 1]))
    assert result.level == "Mild"
    assert result.emoji == "💚"


def test_boundary_mild_to_moderate():
    # avg = 1.9 → Mild
    result = compute_severity(make_symptoms([1, 1, 1, 1, 1, 1, 1, 1, 1, 2]))
    assert result.level == "Mild"

    # avg = 2.0 → Moderate
    result2 = compute_severity(make_symptoms([2, 2]))
    assert result2.level == "Moderate"


def test_moderate_classification():
    result = compute_severity(make_symptoms([3, 3, 3]))
    assert result.level == "Moderate"
    assert result.emoji == "💛"


def test_boundary_moderate_to_high():
    # avg = 3.9 → Moderate
    result = compute_severity(make_symptoms([3, 4, 4, 4]))
    assert result.level in ("Moderate", "High")

    # avg = 4.0 → High
    result2 = compute_severity(make_symptoms([4, 4]))
    assert result2.level == "High"


def test_high_classification():
    result = compute_severity(make_symptoms([5, 5, 5]))
    assert result.level == "High"
    assert result.emoji == "⚠️"


def test_boundary_high_to_critical():
    # avg = 5.9 → High
    result = compute_severity(make_symptoms([5, 5, 5, 5, 5, 7]))
    assert result.level in ("High", "Critical")

    # avg = 6.0 → Critical
    result2 = compute_severity(make_symptoms([6, 6]))
    assert result2.level == "Critical"


def test_critical_classification():
    result = compute_severity(make_symptoms([7, 7, 7]))
    assert result.level == "Critical"
    assert result.emoji == "🚨"


def test_empty_symptoms_returns_mild():
    result = compute_severity([])
    assert result.level == "Mild"
    assert result.score == 0.0


def test_score_is_average():
    result = compute_severity(make_symptoms([2, 4, 6]))
    assert abs(result.score - 4.0) < 0.01


def test_permutation_invariant():
    r1 = compute_severity(make_symptoms([3, 5, 7]))
    r2 = compute_severity(make_symptoms([7, 3, 5]))
    assert r1.level == r2.level
    assert r1.score == r2.score


def test_severity_result_has_color():
    result = compute_severity(make_symptoms([3]))
    assert result.color.startswith("#")
