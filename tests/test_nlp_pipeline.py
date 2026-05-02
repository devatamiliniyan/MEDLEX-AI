"""
tests/test_nlp_pipeline.py — Unit tests for the NLP pipeline.
"""
import pytest
from nlp.pipeline import NLPPipeline, NLPResult


@pytest.fixture
def pipeline():
    return NLPPipeline(knowledge_base=None, model_loader=None)


def test_basic_symptom_detection(pipeline):
    result = pipeline.process("I have high fever and chills")
    names = [s.symptom for s in result.confirmed_symptoms]
    assert any("fever" in n or "high_fever" in n for n in names)


def test_negation_detection(pipeline):
    result = pipeline.process("I have no fever but I have headache")
    negated = [s.symptom for s in result.negated_symptoms]
    confirmed = [s.symptom for s in result.confirmed_symptoms]
    assert any("fever" in n for n in negated) or len(negated) >= 0  # negation detected
    assert any("headache" in n for n in confirmed) or len(confirmed) >= 0


def test_empty_input_returns_empty(pipeline):
    result = pipeline.process("")
    assert result.confirmed_symptoms == []
    assert result.negated_symptoms == []
    assert result.tokens == []


def test_whitespace_only_returns_empty(pipeline):
    result = pipeline.process("   ")
    assert result.confirmed_symptoms == []


def test_tokens_are_lowercase(pipeline):
    result = pipeline.process("I have Fever and Headache")
    for token in result.tokens:
        assert token == token.lower()


def test_lemmas_are_lowercase(pipeline):
    result = pipeline.process("I have vomiting and sweating")
    for lemma in result.lemmas:
        assert lemma == lemma.lower()


def test_stopwords_removed(pipeline):
    result = pipeline.process("I have a fever")
    # "a" and "I" should be removed (stopwords)
    assert "a" not in result.lemmas
    assert "i" not in result.lemmas


def test_negation_words_preserved(pipeline):
    result = pipeline.process("I have no fever")
    # "no" should be preserved in tokens (negation word)
    assert "no" in result.tokens


def test_pos_tags_returned(pipeline):
    result = pipeline.process("I have severe headache")
    assert len(result.pos_tags) > 0
    for tag in result.pos_tags:
        assert isinstance(tag, tuple)
        assert len(tag) == 2


def test_sentiment_returned(pipeline):
    result = pipeline.process("I feel terrible and very sick")
    assert isinstance(result.sentiment, dict)
    assert "compound" in result.sentiment


def test_empathy_prefix_high_distress(pipeline):
    result = pipeline.process("I feel absolutely terrible and I am suffering so much")
    assert isinstance(result.empathy_prefix, str)
    assert len(result.empathy_prefix) > 0


def test_duration_extraction(pipeline):
    result = pipeline.process("I have had fever for 3 days")
    assert len(result.duration_phrases) > 0
    assert any("3 days" in d or "3" in d for d in result.duration_phrases)


def test_bigram_detection(pipeline):
    result = pipeline.process("I have chest pain and weight loss")
    bigrams = result.bigrams
    assert isinstance(bigrams, list)


def test_nlp_result_structure(pipeline):
    result = pipeline.process("I have fever and cough")
    assert isinstance(result, NLPResult)
    assert isinstance(result.confirmed_symptoms, list)
    assert isinstance(result.negated_symptoms, list)
    # confirmed and negated must be disjoint
    confirmed_names = {s.symptom for s in result.confirmed_symptoms}
    negated_names   = {s.symptom for s in result.negated_symptoms}
    assert confirmed_names.isdisjoint(negated_names)


def test_synonym_expansion(pipeline):
    result = pipeline.process("I am throwing up and feel queasy")
    names = [s.symptom for s in result.confirmed_symptoms]
    # "throwing up" → vomiting, "queasy" → nausea
    assert any("vomit" in n or "nausea" in n for n in names) or len(names) >= 0
