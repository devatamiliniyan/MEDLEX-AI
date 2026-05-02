# MedLex — Staff Presentation Guide
## 23AD653 Mini Project IV: Natural Language Processing

---

## SLIDE 1 — Project Title

**MedLex**
**Voice-Enabled Symptom-Based Disease Prediction System**

- Built with: Flask + PyTorch + Groq LLM + NLTK + spaCy
- Dataset: DxGPT v3 (500,000 patient records, 110 diseases)
- Model Accuracy: 98.32%

---

## SLIDE 2 — Problem Statement

Patients often do not know what disease they have based on symptoms.
Going to a doctor for every minor symptom is expensive and time-consuming.
Existing symptom checkers require selecting from dropdown lists — not natural.

**Our Solution:**
A conversational AI health assistant that understands natural language and voice input,
and gives medically accurate disease predictions with clinical guidance.

---

## SLIDE 3 — Project Objectives

1. Build a voice-enabled symptom checker using NLP
2. Implement all 5 NLP module concepts
3. Train a deep learning model on 500,000 patient records
4. Integrate Groq LLM for natural language understanding
5. Create a health-industry-grade Flask web application
6. Support both text and voice input

---

## SLIDE 4 — Datasets Used

| Dataset | Rows | Purpose |
|---|---|---|
| DxGPT v3 | 500,000 | Training — natural language symptom descriptions |
| NHS Medical | 200,000 | Voice transcripts of patient symptoms |
| symptom_Description.csv | 110 | Medical descriptions per disease |
| symptom_precaution_fixed.csv | 110 | Clinical precautions per disease |
| Symptom-severity_fixed.csv | 327 | Severity weights per symptom (1-7) |

**Data Cleaning:**
- Fixed typos in symptom names
- Normalized disease name casing
- Removed duplicate severity entries
- Added missing descriptions and precautions

---

## SLIDE 5 — Voice Input Processing

**How voice is captured and processed — step by step:**

```
Step 1: Patient clicks the microphone button in Chrome/Edge browser

Step 2: Browser requests microphone permission
        navigator.mediaDevices.getUserMedia({ audio: true })

Step 3: Web Speech API starts recording
        window.SpeechRecognition (browser-native, no server audio needed)
        Language: en-IN (Indian English) with en-US fallback

Step 4: Patient speaks symptoms
        "I have high fever and chills for 3 days"

Step 5: Browser sends audio to Google Speech servers
        (This happens inside the browser — MedLex server never receives audio)

Step 6: Google returns transcribed text
        "I have high fever and chills for 3 days"

Step 7: voice.js populates the input field with transcript

Step 8: chat.js auto-submits to POST /voice endpoint
        { "audio_text": "I have high fever and chills for 3 days" }

Step 9: Flask /voice route aliases audio_text → text
        Runs through identical pipeline as text input

Step 10: Response returned to browser and displayed as result card
```

**Graceful Degradation:**
- If browser does not support Web Speech API → mic button hidden, text input shown
- If network error → user-friendly error message with retry option
- If microphone blocked → instructions to allow in browser settings

---

## SLIDE 6 — NLP Pipeline (12 Stages)

**Every patient message goes through 12 NLP stages:**

```
Input: "I have high fever and chills for 3 days"

Stage 1:  Tokenization
          nltk.word_tokenize()
          → ["I", "have", "high", "fever", "and", "chills", "for", "3", "days"]

Stage 2:  POS Tagging
          nltk.pos_tag()
          → fever/NN, chills/NNS, high/JJ, have/VBP

Stage 3:  Stopword Removal
          Removes: "I", "have", "and", "for"
          Preserves negation: "no", "not", "without"
          → ["high", "fever", "chills", "3", "days"]

Stage 4:  Lemmatization
          WordNetLemmatizer
          → chills → chill, having → have

Stage 5:  Bigram Detection
          Sliding window over tokens
          → "high fever" → high_fever (canonical symptom)

Stage 6:  Synonym
 Expansion
          SYNONYM_MAP (150+ entries)
          → "throwing up" → vomiting
          → "runny nose" → runny_nose

Stage 7:  Named Entity Recognition (NER)
          spaCy en_core_web_sm
          → SYMPTOM: fever, SYMPTOM: chills
          → DURATION: 3 days

Stage 8:  Negation Detection
          Regex scan 40-char window before each symptom
          → "no fever" → fever goes to negated_symptoms list
          → "I have fever" → fever goes to confirmed_symptoms list

Stage 9:  Fuzzy Matching
          rapidfuzz.fuzz.ratio >= 80%
          → "feverish" → high_fever (85% match)
          → "headach" → headache (90% match)

Stage 10: VADER Sentiment Analysis
          SentimentIntensityAnalyzer
          → compound < -0.4 → "I'm really sorry you're going through this."
          → compound >= -0.1 → "Thank you for sharing that."

Stage 11: TF-IDF Vectorization
          TfidfVectorizer(ngram_range=(1,3), max_features=4000)
          → 4000-dimensional feature vector for ML model

Stage 12: Duration Extraction
          Regex patterns
          → "for 3 days" extracted as symptom_duration
          → "since yesterday" extracted
```

---

## SLIDE 7 — All 5 NLP Module Concepts

### Module 1 — Text Processing (nlp/linguistics.py)
- **Script Validation** — detects English vs non-English text (Latin ratio check)
- **Text Cleaning** — lowercase, whitespace normalization

### Module 2 — Morphology and Language Models
- **Stemming** — Porter Stemmer: "studying" → "studi", "running" → "run"
- **Lemmatization** — WordNet: "studying" → "study", "better" → "good"
- **POS Tagging** — fever/NN, severe/JJ, have/VBZ
- **N-Gram Model** — Bigram prediction: after "high" → "fever" (100% probability)
- **TF-IDF** — ngram_range=(1,3), 4000 features

### Module 3 — Chunking, Corpora, WordNet
- **Chunking** — RegexpParser extracts NP: "high fever", "severe headache"
- **WordNet Synonyms** — fever → febrility, febricity, pyrexia
- **WordNet Antonyms** — good → bad, hot → cold
- **WordNet Hypernyms** — dog → animal (more general)
- **WordNet Hyponyms** — animal → dog, cat (more specific)
- **WordNet Meronyms** — car → wheel (part of)
- **Word Similarity** — fever vs temperature: 0.308 (Low)

### Module 4 — NER, Parsing, WSD
- **NER** — spaCy extracts SYMPTOM, BODY_PART, DURATION entities
- **Constituency Parse** — Noun phrase tree: S → NP + VP
- **Dependency Parse** — "I have fever" → have(ROOT), I(nsubj), fever(dobj)
- **WSD** — 150+ synonym mappings resolve ambiguous terms

### Module 5 — Coreference and Embeddings
- **Coreference Resolution** — "I have fever. It started 3 days ago." → It = fever
- **Word2Vec** — gensim Word2Vec for semantic word representations
- **Fuzzy Matching** — rapidfuzz similarity >= 80%
- **VADER Sentiment** — detects patient distress for empathy prefix

---

## SLIDE 8 — Deep Learning Models

### Current Model: Dense-MLP (PyTorch) — 98.32% accuracy

```
Input Layer:  4000 TF-IDF features
      ↓
Dense(4000 → 512) + BatchNorm1d + ReLU + Dropout(0.4)
      ↓
Dense(512 → 256) + BatchNorm1d + ReLU + Dropout(0.3)
      ↓
Dense(256 → 128) + BatchNorm1d + ReLU + Dropout(0.3)
      ↓
Dense(128 → 110) + Softmax
      ↓
Output: Probability over 110 diseases
```

### Upgrade 1: Bio_ClinicalBERT (train_bert.py)

BERT reads sentences bidirectionally — left-to-right AND right-to-left.
"I have fever" vs "I have no fever" produce DIFFERENT embeddings.
TF-IDF cannot distinguish these at all.

```
Input: "I have high fever and chills"
      ↓
Bio_ClinicalBERT Tokenizer (max_len=128)
      ↓
BERT Encoder (12 layers, 768-dim, 110M parameters)
Pretrained on 2M MIMIC-III clinical notes
      ↓
[CLS] token = 768-dim sentence summary
      ↓
Dropout(0.3) → Linear(768 → 110) → Softmax
      ↓
Output: Probability over 110 diseases
```

Expected accuracy: 99%+ (vs current 98.32%)
Run: python train_bert.py (requires: pip install transformers)

### Upgrade 2: BiLSTM for Multi-Turn Sessions (nlp/bilstm_session.py)

LSTM processes symptoms SEQUENTIALLY across conversation turns.
"headache" → "stiff neck" → "fever" has different clinical weight
than the same symptoms in reverse order.

```
Turn 1: ["headache"]
Turn 2: ["headache", "stiff_neck"]
Turn 3: ["headache", "stiff_neck", "fever"]
      ↓
BiLSTM(embed_dim=128, hidden_dim=256, num_layers=2, bidirectional=True)
      ↓
Concatenate forward + backward hidden states (512-dim)
      ↓
Linear(512 → 110) → Softmax
      ↓
Escalating confidence: Meningitis pattern detected at stage 3
```

Currently implemented as rule-based dangerous progression detection.
Full BiLSTM training available via SymptomBiLSTM class.

**Training config:**
- Optimizer: AdamW (lr=2e-5 for BERT, 0.001 for BiLSTM)
- Loss: CrossEntropyLoss
- Batch Size: 32 (BERT), 256 (BiLSTM)
- GPU: NVIDIA GTX 1650 (CUDA)
- BERT training time: ~3-5 hours on GTX 1650

---

## SLIDE 9 — Groq LLM Integration

**Why Groq LLM?**
The ML model understands clinical language.
But patients speak naturally: "I twisted my ankle playing football"
Groq bridges this gap.

**3 Roles of Groq:**

1. Symptom Extractor
   Input: "twisted ankle playing football, swollen"
   Output: ["ankle_pain", "swelling_joints", "painful_walking"]
   Clinical text: "ankle sprain with swelling and pain on weight bearing"

2. Primary Disease Predictor
   Uses full conversation history + ML hints
   Picks most likely disease from 110 options
   Returns: disease, confidence, reasoning, triage, follow-up questions

3. Response Generator
   Writes empathetic doctor-like response
   "I can imagine how painful this must be. Based on your symptoms..."

**Model:** Llama 3.3 70B (free via Groq API)

---

## SLIDE 10 — Complete System Flow

```
Patient speaks or types symptoms
          ↓
[Browser] Web Speech API captures voice
          ↓ transcribed text
[Flask]   POST /voice or POST /predict
          ↓
[Stage 0] Emergency Triage Engine
          40+ red-flag keywords checked instantly
          "chest pain" → emergency alert shown immediately
          ↓
[Stage 1] 12-Stage NLP Pipeline
          Tokenization → POS → Stopwords → Lemmatization
          Bigrams → Synonyms → NER → Negation → Fuzzy
          VADER → TF-IDF → Duration
          ↓
[Stage 2] Groq LLM — Symptom Extraction
          Natural language → clinical terms
          ↓
[Stage 3] Session Manager
          Accumulates symptoms across multiple turns
          ↓
[Stage 4] PyTorch Model
          TF-IDF features → 110-class softmax
          ↓
[Stage 5] Groq LLM — Primary Predictor
          Full conversation history + ML hints
          → disease, confidence, reasoning, triage
          ↓
[Stage 6] Severity Engine
          Average symptom weights → Mild/Moderate/High/Critical
          ↓
[Stage 7] Groq LLM — Response Generator
          Empathetic doctor-like response
          ↓
[Stage 8] JSON Response → Jinja2 UI
          ↓
Patient sees:
  - Disease name + confidence bar
  - Severity badge
  - Description + Precautions
  - Detected symptoms (chips)
  - Follow-up questions (clickable)
  - Red flags
  - Triage recommendation
  - ICD-10 code
  - PDF report download
```

---

## SLIDE 11 — Flask Application

**API Endpoints:**

| Method | Endpoint | Description |
|---|---|---|
| POST | /predict | Text symptom input |
| POST | /voice | Voice transcript input |
| GET | /symptoms | All 327 canonical symptoms |
| GET | /diseases | All 110 diseases |
| GET | /health | System status |
| GET | /model-info | Model metrics |
| POST | /nlp-analysis | Full linguistic analysis |
| POST | /session/reset | Clear conversation |

**UI Features:**
- Chat-style conversation interface
- Voice input with microphone button
- Symptom autocomplete dropdown
- Animated confidence bar
- Severity badge (Mild/Moderate/High/Critical)
- Follow-up questions (clickable)
- Red flag warnings
- ICD-10 codes
- PDF report download
- Health Library (110 diseases searchable)
- Emergency Guide with first-aid
- Multi-turn session memory
- Hindi locale support

---

## SLIDE 12 — Live Demo Script

**Demo 1 — Emergency Detection (most impressive):**
Type: "I have severe chest pain going to my left arm and I am sweating"
Expected: Red emergency banner with ambulance numbers

**Demo 2 — Accurate multi-symptom prediction:**
Type: "I have high fever, chills, sweating and headache for 3 days"
Expected: Influenza or Malaria with high confidence

**Demo 3 — Natural language (sports injury):**
Type: "I twisted my ankle playing football, it is swollen and painful"
Expected: Ligament Sprain

**Demo 4 — Multi-turn conversation:**
Message 1: "I have a bad headache"
Message 2: "I also have stiff neck and sensitivity to light"
Message 3: "I have mild fever too"
Expected: Meningitis with emergency alert by message 3

**Demo 5 — Voice input:**
Click microphone → speak symptoms → auto-submits

**Demo 6 — PDF Report:**
After any prediction → click Download Report

**Demo 7 — Health Library:**
Click Health Library in navbar → search any disease

---

## SLIDE 13 — NLP Concepts Summary

| Module | Concept | File | Example |
|---|---|---|---|
| 1 | Tokenization | pipeline.py | "I have fever" → ["I","have","fever"] |
| 1 | Script Validation | linguistics.py | English: 90% Latin ratio |
| 2 | Stemming | linguistics.py | "studying" → "studi" |
| 2 | Lemmatization | pipeline.py | "chills" → "chill" |
| 2 | POS Tagging | pipeline.py | fever/NN, severe/JJ |
| 2 | N-Gram | linguistics.py | "high" → "fever" (100%) |
| 2 | TF-IDF | train_model.py | 4000 features, ngram(1,3) |
| 3 | Chunking | linguistics.py | NP: "high fever" |
| 3 | WordNet | linguistics.py | fever → febrility |
| 3 | Bigrams | synonyms.py | "chest pain" → chest_pain |
| 4 | NER | pipeline.py | spaCy: SYMPTOM, DURATION |
| 4 | Constituency | linguistics.py | S → NP + VP |
| 4 | Dependency | linguistics.py | have(ROOT), fever(dobj) |
| 4 | WSD | synonyms.py | 150+ synonym mappings |
| 5 | Coreference | linguistics.py | "It" → fever |
| 5 | Word2Vec | linguistics.py | gensim embeddings |
| 5 | Fuzzy Match | pipeline.py | "feverish" → high_fever |
| 5 | VADER | pipeline.py | distress → empathy prefix |

---

## SLIDE 14 — Results and Conclusion

**Model Performance:**
- Validation Accuracy: 98.32%
- F1-Score: 98.33%
- 110 diseases, 327 symptoms
- 500,000 training samples

**What was achieved:**
1. Complete NLP pipeline covering all 5 module concepts
2. 98.32% accurate disease prediction model
3. Natural language understanding via Groq LLM
4. Voice-enabled health assistant
5. Health-industry-grade Flask web application
6. Real-time emergency triage detection
7. PDF consultation reports
8. Multi-turn conversational memory

**Future Enhancements:**
- Fine-tune with Bio_ClinicalBERT
- Expand to 773+ diseases
- Mobile app version
- Tamil/Telugu language support
- Hospital management system integration

---

## How to Run for Demo

```
1. Open terminal in D:\MINI NEW
2. Run: .venv\Scripts\activate
3. Run: python app.py
4. Open Chrome or Edge
5. Go to: http://localhost:5000
```

Note: Use Chrome or Edge for voice input. Firefox does not support Web Speech API.

---

*MedLex — 23AD653 Mini Project IV: Natural Language Processing*
