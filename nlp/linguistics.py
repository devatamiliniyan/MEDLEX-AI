"""nlp/linguistics.py — All NLP module concepts for MedLex."""
from __future__ import annotations
import re, logging
from collections import Counter
logger = logging.getLogger(__name__)
import nltk
for _p in ["punkt","averaged_perceptron_tagger","stopwords","wordnet","omw-1.4","punkt_tab"]:
    try: nltk.download(_p, quiet=True)
    except: pass
from nltk.stem import PorterStemmer
from nltk.corpus import wordnet
from nltk import pos_tag, word_tokenize, RegexpParser
from nltk.util import ngrams as nltk_ngrams
_stemmer = PorterStemmer()

# Module 1: Script Validation
def validate_script(text):
    if not text or not text.strip():
        return {"valid": False, "script": "none", "latin_ratio": 0.0}
    words = text.split()
    latin = sum(1 for w in words if re.match(r"^[a-zA-Z'\-]+$", w))
    ratio = latin / max(len(words), 1)
    if ratio >= 0.9:
        return {"valid": True, "script": "English (Latin)", "latin_ratio": round(ratio, 2)}
    elif ratio >= 0.5:
        return {"valid": True, "script": "Mixed", "latin_ratio": round(ratio, 2)}
    return {"valid": False, "script": "Non-English", "latin_ratio": round(ratio, 2)}

# Module 2: Stemming
def apply_stemming(tokens):
    return [{"word": t, "stem": _stemmer.stem(t)} for t in tokens]

def compare_stem_lemma(tokens, lemmas):
    result = []
    for i, t in enumerate(tokens):
        result.append({"original": t, "stem": _stemmer.stem(t), "lemma": lemmas[i] if i < len(lemmas) else t})
    return result

# Module 2: N-Gram Model
class NGramModel:
    def __init__(self, n=2):
        self.n = n
        self.ngram_counts = Counter()
        self.context_counts = Counter()

    def train(self, texts):
        for text in texts:
            tokens = word_tokenize(text.lower())
            for gram in nltk_ngrams(tokens, self.n):
                self.ngram_counts[gram] += 1
                self.context_counts[gram[:-1]] += 1

    def predict_next(self, context_words, top_k=3):
        context = tuple(context_words[-(self.n - 1):])
        candidates = [{"word": g[-1], "probability": round(c / max(self.context_counts.get(context, 1), 1), 4)}
                      for g, c in self.ngram_counts.items() if g[:-1] == context]
        return sorted(candidates, key=lambda x: x["probability"], reverse=True)[:top_k]

    def get_frequencies(self):
        return [{"ngram": " ".join(g), "frequency": c} for g, c in self.ngram_counts.most_common(20)]

# Module 3: WordNet Operations
def get_wordnet_info(word):
    synsets = wordnet.synsets(word)
    if not synsets:
        return {"word": word, "found": False}
    result = {"word": word, "found": True, "definition": synsets[0].definition(),
              "synonyms": [], "antonyms": [], "hypernyms": [], "hyponyms": [], "meronyms": []}
    for syn in synsets[:2]:
        for lemma in syn.lemmas():
            n = lemma.name().replace("_", " ")
            if n != word and n not in result["synonyms"]:
                result["synonyms"].append(n)
            for ant in lemma.antonyms():
                a = ant.name().replace("_", " ")
                if a not in result["antonyms"]:
                    result["antonyms"].append(a)
        for h in syn.hypernyms()[:2]:
            n = h.lemmas()[0].name().replace("_", " ")
            if n not in result["hypernyms"]:
                result["hypernyms"].append(n)
        for h in syn.hyponyms()[:2]:
            n = h.lemmas()[0].name().replace("_", " ")
            if n not in result["hyponyms"]:
                result["hyponyms"].append(n)
        for m in syn.part_meronyms()[:2]:
            n = m.lemmas()[0].name().replace("_", " ")
            if n not in result["meronyms"]:
                result["meronyms"].append(n)
    return result

def compute_word_similarity(word1, word2):
    s1, s2 = wordnet.synsets(word1), wordnet.synsets(word2)
    if not s1 or not s2:
        return {"word1": word1, "word2": word2, "similarity": 0.0, "level": "Unknown"}
    score = s1[0].wup_similarity(s2[0]) or 0.0
    level = "High" if score > 0.7 else "Medium" if score > 0.4 else "Low"
    return {"word1": word1, "word2": word2, "similarity": round(score, 3), "level": level}

# Module 4: Constituency Parsing
def constituency_parse(text):
    tokens = word_tokenize(text)
    tagged = pos_tag(tokens)
    grammar = r"NP: {<DT>?<JJ>*<NN.*>+}"
    parser = RegexpParser(grammar)
    tree = parser.parse(tagged)
    noun_phrases = []
    for subtree in tree.subtrees():
        if subtree.label() == "NP":
            phrase = " ".join(w for w, _ in subtree.leaves())
            if phrase not in noun_phrases:
                noun_phrases.append(phrase)
    return {"text": text, "pos_tags": list(tagged), "noun_phrases": noun_phrases}

# Module 4: Dependency Parsing
def dependency_parse(text):
    try:
        import spacy
        nlp_model = spacy.load("en_core_web_sm")
        doc = nlp_model(text)
        deps = []
        for t in doc:
            deps.append({"word": t.text, "pos": t.pos_, "dep": t.dep_, "head": t.head.text})
        root = next((t.text for t in doc if t.dep_ == "ROOT"), "")
        subjects = [t.text for t in doc if "subj" in t.dep_]
        objects = [t.text for t in doc if "obj" in t.dep_]
        return {"text": text, "dependencies": deps, "root": root, "subjects": subjects, "objects": objects}
    except Exception as e:
        return {"text": text, "dependencies": [], "error": str(e)}

# Module 5: Coreference Resolution
def resolve_coreferences(text):
    import re as _re
    sentences = [s.strip() for s in text.split(".") if s.strip()]
    medical_nouns = ["fever", "pain", "cough", "headache", "rash", "swelling", "nausea"]
    last_symptom = None
    last_noun = None
    resolved = []
    pronouns = ["it", "this", "that", "they", "them", "its"]
    for sent in sentences:
        tokens = word_tokenize(sent.lower())
        tagged = pos_tag(tokens)
        for w, t in tagged:
            if t.startswith("NN"):
                last_noun = w
                if w in medical_nouns:
                    last_symptom = w
        resolved_sent = sent
        for pronoun in pronouns:
            pat = _re.compile(r"\b" + pronoun + r"\b", _re.IGNORECASE)
            if pat.search(sent):
                ref = last_symptom or last_noun or "the condition"
                resolved_sent = pat.sub(pronoun + " [" + ref + "]", resolved_sent)
        resolved.append({"original": sent, "resolved": resolved_sent})
    return {"text": text, "sentences": resolved}

# Module 5: Word2Vec Embeddings
class MedicalWordEmbeddings:
    def __init__(self):
        self.model = None
        self.trained = False

    def train(self, texts, vector_size=100, window=5):
        try:
            from gensim.models import Word2Vec
            sentences = [word_tokenize(t.lower()) for t in texts if t.strip()]
            self.model = Word2Vec(sentences=sentences, vector_size=vector_size,
                                  window=window, min_count=2, workers=4, epochs=10)
            self.trained = True
        except ImportError:
            logger.warning("gensim not installed. Run: pip install gensim")
        except Exception as e:
            logger.error("Word2Vec training failed: %s", e)

    def get_similar_words(self, word, top_k=5):
        if not self.trained or not self.model:
            return []
        try:
            return [{"word": w, "similarity": round(s, 4)}
                    for w, s in self.model.wv.most_similar(word.lower(), topn=top_k)]
        except KeyError:
            return []

    def word_similarity(self, word1, word2):
        if not self.trained or not self.model:
            return 0.0
        try:
            return round(float(self.model.wv.similarity(word1.lower(), word2.lower())), 4)
        except KeyError:
            return 0.0

# Unified analysis function
def full_nlp_analysis(text, tokens=None, lemmas=None):
    if tokens is None:
        tokens = word_tokenize(text.lower())
    if lemmas is None:
        lemmas = tokens
    return {
        "script_validation":  validate_script(text),
        "stemming":           apply_stemming(tokens[:8]),
        "stem_lemma_compare": compare_stem_lemma(tokens[:8], lemmas[:8]),
        "wordnet_sample":     get_wordnet_info(tokens[0]) if tokens else {},
        "word_similarity":    compute_word_similarity("fever", "temperature"),
        "constituency_parse": constituency_parse(text),
        "dependency_parse":   dependency_parse(text),
        "coreference":        resolve_coreferences(text),
    }
