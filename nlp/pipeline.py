"""
nlp/pipeline.py — 12-stage NLP pipeline for MedLex.

Stages:
  1.  Tokenization          (NLTK word_tokenize)
  2.  POS Tagging           (NLTK pos_tag)
  3.  Stopword Removal      (preserve negation cues)
  4.  Lemmatization         (WordNetLemmatizer)
  5.  Bigram Detection      (sliding window vs BIGRAM_SYMPTOMS)
  6.  Synonym Expansion     (SYNONYM_MAP)
  7.  NER                   (spaCy en_core_web_sm + custom rules)
  8.  Negation Detection    (40-char window regex)
  9.  Fuzzy Matching        (rapidfuzz, threshold ≥ 80)
  10. VADER Sentiment       (empathy prefix selection)
  11. TF-IDF Vectorization  (loaded TfidfVectorizer)
  12. Duration Extraction   (regex patterns
)
"""

from __future__ import annotations

import re
import logging
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

# ── NLTK ──────────────────────────────────────────────────────────────────────
import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords, wordnet
from nltk.stem import WordNetLemmatizer
from nltk import pos_tag

# ── VADER ─────────────────────────────────────────────────────────────────────
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

# ── rapidfuzz ─────────────────────────────────────────────────────────────────
from rapidfuzz import fuzz

# ── Local ─────────────────────────────────────────────────────────────────────
from nlp.synonyms import SYNONYM_MAP, BIGRAM_SYMPTOMS
from config import FUZZY_THRESHOLD, NEGATION_CUES

logger = logging.getLogger(__name__)

# ── Download required NLTK data (silent) ─────────────────────────────────────
for _pkg in ("punkt", "averaged_perceptron_tagger", "stopwords", "wordnet", "omw-1.4", "punkt_tab"):
    try:
        nltk.download(_pkg, quiet=True)
    except Exception:
        pass

# ── spaCy (optional — graceful fallback) ─────────────────────────────────────
try:
    import spacy
    _nlp_spacy = spacy.load("en_core_web_sm")
    _SPACY_OK = True
except Exception:
    _nlp_spacy = None
    _SPACY_OK = False
    logger.warning("spaCy en_core_web_sm not available — NER will use rule-based fallback.")

# ── Preserved negation words (not removed as stopwords) ──────────────────────
_NEGATION_WORDS = {"no", "not", "without", "never", "nor"}

# ── Negation cue regex (40-char window before a symptom) ─────────────────────
_NEGATION_PATTERN = re.compile(
    r"\b(no|not|without|don['\u2019]t\s+have|doesn['\u2019]t\s+have|"
    r"don['\u2019]t|doesn['\u2019]t|never|absent|deny|denies|"
    r"free\s+from|ruled\s+out)\b",
    re.IGNORECASE,
)

# ── Duration extraction patterns ─────────────────────────────────────────────
_DURATION_PATTERNS = [
    re.compile(r"for\s+\d+\s+days?", re.IGNORECASE),
    re.compile(r"for\s+\d+\s+weeks?", re.IGNORECASE),
    re.compile(r"for\s+\d+\s+hours?", re.IGNORECASE),
    re.compile(r"since\s+(yesterday|last\s+week|last\s+month|monday|tuesday|wednesday|thursday|friday|saturday|sunday)", re.IGNORECASE),
    re.compile(r"\d+\s+days?\s+ago", re.IGNORECASE),
    re.compile(r"\d+\s+hours?\s+ago", re.IGNORECASE),
    re.compile(r"\d+\s+weeks?\s+ago", re.IGNORECASE),
    re.compile(r"past\s+\d+\s+days?", re.IGNORECASE),
]

# ── NLTK stopwords (minus negation words) ────────────────────────────────────
_STOP_WORDS = set(stopwords.words("english")) - _NEGATION_WORDS

# ── Lemmatizer ────────────────────────────────────────────────────────────────
_lemmatizer = WordNetLemmatizer()

# ── VADER ─────────────────────────────────────────────────────────────────────
_vader = SentimentIntensityAnalyzer()


def _get_wordnet_pos(treebank_tag: str) -> str:
    """Map NLTK POS tag to WordNet POS for lemmatizer."""
    if treebank_tag.startswith("J"):
        return wordnet.ADJ
    if treebank_tag.startswith("V"):
        return wordnet.VERB
    if treebank_tag.startswith("R"):
        return wordnet.ADV
    return wordnet.NOUN


# ── Data classes ──────────────────────────────────────────────────────────────

@dataclass
class SymptomMatch:
    symptom: str          # canonical name e.g. "chest_pain"
    weight: int = 3       # severity weight from KnowledgeBase
    match_type: str = "exact"  # "exact" | "fuzzy" | "synonym" | "bigram" | "ner"
    negated: bool = False


@dataclass
class NLPResult:
    tokens: list[str] = field(default_factory=list)
    lemmas: list[str] = field(default_factory=list)
    pos_tags: list[tuple] = field(default_factory=list)
    ner_entities: list[dict] = field(default_factory=list)
    bigrams: list[str] = field(default_factory=list)
    confirmed_symptoms: list[SymptomMatch] = field(default_factory=list)
    negated_symptoms: list[SymptomMatch] = field(default_factory=list)
    sentiment: dict = field(default_factory=dict)
    duration_phrases: list[str] = field(default_factory=list)
    tfidf_vector: Optional[np.ndarray] = None
    empathy_prefix: str = ""
    # Module 1
    script_validation: dict = field(default_factory=dict)
    # Module 2
    stemming: list = field(default_factory=list)
    stem_lemma: list = field(default_factory=list)
    # Module 4
    constituency: dict = field(default_factory=dict)
    dependency: dict = field(default_factory=dict)
    # Module 5
    coreference: dict = field(default_factory=dict)


# ── Main pipeline class ───────────────────────────────────────────────────────

class NLPPipeline:
    """
    12-stage NLP pipeline.

    Usage:
        pipeline = NLPPipeline(knowledge_base, model_loader)
        result = pipeline.process("I have high fever and chills for 3 days")
    """

    def __init__(self, knowledge_base=None, model_loader=None):
        self.kb = knowledge_base
        self.ml = model_loader
        self._canonical_symptoms: list[str] = (
            knowledge_base.canonical_symptoms if knowledge_base else []
        )
        self._symptom_weights: dict[str, int] = (
            knowledge_base.symptom_weights if knowledge_base else {}
        )

    # ── Public entry point ────────────────────────────────────────────────────

    def process(self, text: str) -> NLPResult:  # noqa: C901
        """Run all 12 pipeline stages and return NLPResult."""
        result = NLPResult()

        if not text or not text.strip():
            return result

        text_clean = text.strip()

        # Stage 1: Tokenization
        tokens = self._stage1_tokenize(text_clean)
        result.tokens = tokens

        # Stage 2: POS Tagging
        pos_tags = self._stage2_pos_tag(tokens)
        result.pos_tags = pos_tags

        # Stage 3: Stopword Removal (preserve negation)
        filtered_tokens = self._stage3_remove_stopwords(tokens)

        # Stage 4: Lemmatization
        lemmas = self._stage4_lemmatize(filtered_tokens, pos_tags)
        result.lemmas = lemmas

        # Stage 5: Bigram Detection
        bigram_matches, bigram_symptoms = self._stage5_bigrams(text_clean, lemmas)
        result.bigrams = bigram_matches

        # Stage 6: Synonym Expansion
        synonym_symptoms = self._stage6_synonyms(text_clean, lemmas)

        # Stage 7: NER
        ner_entities, ner_symptoms = self._stage7_ner(text_clean)
        result.ner_entities = ner_entities

        # Collect all candidate symptoms so far
        candidate_symptoms = set()
        candidate_symptoms.update(bigram_symptoms)
        candidate_symptoms.update(synonym_symptoms)
        candidate_symptoms.update(ner_symptoms)

        # Stage 9: Fuzzy Matching on lemmas (also catches exact matches)
        fuzzy_symptoms = self._stage9_fuzzy(lemmas, candidate_symptoms)
        candidate_symptoms.update(fuzzy_symptoms)

        # Stage 8: Negation Detection — classify each candidate
        confirmed, negated = self._stage8_negation(text_clean, candidate_symptoms)

        # Attach weights
        result.confirmed_symptoms = [
            SymptomMatch(
                symptom=s,
                weight=self._symptom_weights.get(s, 3),
                match_type=self._get_match_type(s, bigram_symptoms, synonym_symptoms, ner_symptoms, fuzzy_symptoms),
                negated=False,
            )
            for s in confirmed
        ]
        result.negated_symptoms = [
            SymptomMatch(
                symptom=s,
                weight=self._symptom_weights.get(s, 3),
                match_type=self._get_match_type(s, bigram_symptoms, synonym_symptoms, ner_symptoms, fuzzy_symptoms),
                negated=True,
            )
            for s in negated
        ]

        # Stage 10: VADER Sentiment
        sentiment, empathy_prefix = self._stage10_sentiment(text_clean)
        result.sentiment = sentiment
        result.empathy_prefix = empathy_prefix

        # Stage 11: TF-IDF Vectorization
        result.tfidf_vector = self._stage11_tfidf(text_clean)

        # Stage 12: Duration Extraction
        result.duration_phrases = self._stage12_duration(text_clean)

        # ── Extra linguistic analysis (all module concepts) ───────────────────
        try:
            from nlp.linguistics import (
                validate_script, apply_stemming, compare_stem_lemma,
                constituency_parse, dependency_parse, resolve_coreferences,
            )
            result.script_validation  = validate_script(text_clean)
            result.stemming           = apply_stemming(filtered_tokens[:8])
            result.stem_lemma         = compare_stem_lemma(filtered_tokens[:8], lemmas[:8])
            result.constituency       = constituency_parse(text_clean)
            result.dependency         = dependency_parse(text_clean)
            result.coreference        = resolve_coreferences(text_clean)
        except Exception as e:
            logger.debug("Linguistics analysis error: %s", e)

        return result

    # ── Stage implementations ─────────────────────────────────────────────────

    def _stage1_tokenize(self, text: str) -> list[str]:
        try:
            return word_tokenize(text.lower())
        except Exception:
            return text.lower().split()

    def _stage2_pos_tag(self, tokens: list[str]) -> list[tuple]:
        try:
            return pos_tag(tokens)
        except Exception:
            return [(t, "NN") for t in tokens]

    def _stage3_remove_stopwords(self, tokens: list[str]) -> list[str]:
        return [t for t in tokens if t not in _STOP_WORDS or t in _NEGATION_WORDS]

    def _stage4_lemmatize(self, tokens: list[str], pos_tags: list[tuple]) -> list[str]:
        pos_map = {t: p for t, p in pos_tags}
        lemmas = []
        for token in tokens:
            wn_pos = _get_wordnet_pos(pos_map.get(token, "NN"))
            try:
                lemma = _lemmatizer.lemmatize(token, pos=wn_pos)
            except Exception:
                lemma = token
            lemmas.append(lemma)
        return lemmas

    def _stage5_bigrams(self, text: str, lemmas: list[str]) -> tuple[list[str], set[str]]:
        """Detect two-word symptom phrases in text and lemma sequence."""
        matched_phrases: list[str] = []
        matched_symptoms: set[str] = set()
        text_lower = text.lower()

        for phrase, canonical in BIGRAM_SYMPTOMS.items():
            if phrase in text_lower:
                matched_phrases.append(phrase)
                matched_symptoms.add(canonical)

        # Also check adjacent lemma pairs
        for i in range(len(lemmas) - 1):
            pair = f"{lemmas[i]} {lemmas[i+1]}"
            if pair in BIGRAM_SYMPTOMS:
                matched_phrases.append(pair)
                matched_symptoms.add(BIGRAM_SYMPTOMS[pair])

        return matched_phrases, matched_symptoms

    def _stage6_synonyms(self, text: str, lemmas: list[str]) -> set[str]:
        """Map colloquial terms to canonical symptom names."""
        matched: set[str] = set()
        text_lower = text.lower()

        # Check full phrases in text
        for phrase, canonical in SYNONYM_MAP.items():
            if phrase in text_lower:
                matched.add(canonical)

        # Check individual lemmas
        for lemma in lemmas:
            if lemma in SYNONYM_MAP:
                matched.add(SYNONYM_MAP[lemma])

        return matched

    def _stage7_ner(self, text: str) -> tuple[list[dict], set[str]]:
        """Extract medical entities using spaCy + rule-based fallback."""
        entities: list[dict] = []
        symptoms: set[str] = set()

        if _SPACY_OK and _nlp_spacy:
            try:
                doc = _nlp_spacy(text)
                for ent in doc.ents:
                    entities.append({"text": ent.text, "label": ent.label_})
                    # Map recognized entities to canonical symptoms
                    ent_lower = ent.text.lower().replace(" ", "_")
                    if ent_lower in self._symptom_weights:
                        symptoms.add(ent_lower)
            except Exception as e:
                logger.debug("spaCy NER error: %s", e)

        # Rule-based: check if any canonical symptom name appears verbatim
        text_lower = text.lower()
        for symptom in self._canonical_symptoms:
            readable = symptom.replace("_", " ")
            if readable in text_lower:
                symptoms.add(symptom)
                entities.append({"text": readable, "label": "SYMPTOM"})

        return entities, symptoms

    def _stage8_negation(self, text: str, candidates: set[str]) -> tuple[set[str], set[str]]:
        """
        For each candidate symptom, check the 40-char window before its occurrence
        in the text for negation cues.
        """
        confirmed: set[str] = set()
        negated: set[str] = set()
        text_lower = text.lower()

        for symptom in candidates:
            readable = symptom.replace("_", " ")
            # Find position of symptom in text
            pos = text_lower.find(readable)
            if pos == -1:
                # Try underscore form
                pos = text_lower.find(symptom)
            if pos == -1:
                # Symptom found via fuzzy/synonym — check full text for negation
                window = text_lower
            else:
                start = max(0, pos - 40)
                window = text_lower[start:pos]

            if _NEGATION_PATTERN.search(window):
                negated.add(symptom)
            else:
                confirmed.add(symptom)

        return confirmed, negated

    def _stage9_fuzzy(self, lemmas: list[str], already_found: set[str]) -> set[str]:
        """Fuzzy match lemmas against canonical symptoms (threshold ≥ FUZZY_THRESHOLD)."""
        matched: set[str] = set()
        if not self._canonical_symptoms:
            return matched

        for lemma in lemmas:
            if len(lemma) < 3:
                continue
            for canonical in self._canonical_symptoms:
                readable = canonical.replace("_", " ")
                score = fuzz.ratio(lemma, readable)
                if score >= FUZZY_THRESHOLD:
                    matched.add(canonical)
                    break
                # Also try against the underscore form
                score2 = fuzz.ratio(lemma, canonical)
                if score2 >= FUZZY_THRESHOLD:
                    matched.add(canonical)
                    break

        return matched - already_found

    def _stage10_sentiment(self, text: str) -> tuple[dict, str]:
        """VADER sentiment → empathy prefix."""
        try:
            scores = _vader.polarity_scores(text)
        except Exception:
            scores = {"neg": 0, "neu": 1, "pos": 0, "compound": 0}

        compound = scores.get("compound", 0)
        if compound < -0.4:
            prefix = "I'm really sorry you're going through this. "
        elif compound < -0.1:
            prefix = "I understand you're not feeling well. "
        else:
            prefix = "Thank you for sharing that. "

        return scores, prefix

    def _stage11_tfidf(self, text: str) -> Optional[np.ndarray]:
        """TF-IDF vectorization using loaded TfidfVectorizer."""
        if self.ml and hasattr(self.ml, "vectorizer") and self.ml.vectorizer is not None:
            try:
                vec = self.ml.vectorizer.transform([text])
                return vec.toarray()[0]
            except Exception as e:
                logger.debug("TF-IDF vectorization error: %s", e)
        return None

    def _stage12_duration(self, text: str) -> list[str]:
        """Extract duration phrases from text."""
        found = []
        for pattern in _DURATION_PATTERNS:
            matches = pattern.findall(text)
            found.extend(matches)
        return found

    @staticmethod
    def _get_match_type(
        symptom: str,
        bigram_symptoms: set[str],
        synonym_symptoms: set[str],
        ner_symptoms: set[str],
        fuzzy_symptoms: set[str],
    ) -> str:
        if symptom in bigram_symptoms:
            return "bigram"
        if symptom in synonym_symptoms:
            return "synonym"
        if symptom in ner_symptoms:
            return "ner"
        if symptom in fuzzy_symptoms:
            return "fuzzy"
        return "exact"
