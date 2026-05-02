# MedLex — Voice-Enabled Symptom-Based Disease Prediction System

## 23AD653 Mini Project IV: Natural Language Processing

---

## What is MedLex?

MedLex is a health-industry-grade conversational AI assistant that:
- Accepts patient symptoms by **voice or text** in plain English
- Processes them through a **12-stage NLP pipeline**
- Uses a **PyTorch deep learning model** (98.32% accuracy) to predict diseases
- Uses **Groq LLM** (Llama 3.3 70B) for natural language understanding
- Returns disease prediction with description, precautions, severity, triage, and follow-up questions
- Generates a **PDF consultation report**

---

## Technology Stack

| Component | Technology |
|---|---|
| Web Framework | Flask 3.x (Python) |
| Deep Learning | PyTorch (Dense-MLP, CUDA GPU) |
| NLP Libraries | NLTK, spaCy, rapidfuzz, VADER |
| LLM | Groq API — Llama 3.3 70B (free) |
| Feature Extraction | scikit-learn TF-IDF |
| Word Embeddings | gensim Word2Vec |
| Frontend | HTML5, CSS3, Vanilla JS, Jinja2 |
| Voice Input | Web Speech API (browser-native, no server audio) |
| PDF Reports | jsPDF (client-side JavaScript) |
| Session Storage | Flask-Session (filesystem) |
| Training Dataset | DxGPT v3 — 500,000 rows, 110 diseases |

---

## How Voice Input Works (Step by Step)

```
Step 1: Patient clicks the microphone button in Chrome/Edge browser

Step 2: JavaScript calls window.SpeechRecognition (Web Speech API)
        - Language set to en-IN (Indian English) with en-US fallback
        - Browser shows "Listening..." indicator
        - Microphone permission popup appears on first use

Step 3: Browser captures audio from microphone
        - Audio is sent to Google's Speech-to-Text servers (browser handles this)
        - No audio data ever reaches our Flask server
        - This is 100% browser-native — no server-side audio processing

Step 4: Browser returns transcribed text
        - Example: "I have high fever and chills for 3 days"
        - Text is placed in the symptom input field

Step 5: JavaScript auto-submits to POST /voice endpoint
        - Sends JSON: {"audio_text": "I have high fever and chills for 3 days"}

Step 6: Flask /voice route receives the text
        - Aliases audio_text → text
        - Passes to the same pipeline as /predict

Step 7: Full NLP + ML + Groq pipeline runs (same as text input)

Step 8: Response returned to browser and displayed as result card
```

**File responsible:** `static/js/voice.js`

---

## Complete Processing Pipeline (Every Message)

```
Patient Input: "I have high fever and chills for 3 days"
                              ↓
┌─────────────────────────────────────────────────────────┐
│ STAGE 0: Emergency Triage (predictor/triage.py)         │
│ Scans for 40+ red-flag keywords BEFORE any ML           │
│ "chest pain", "heart attack", "seizure" → alert         │
└─────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────┐
│ STAGE 1: Tokenization (nlp/pipeline.py)                 │
│ nltk.word_tokenize() → ["I","have","high","fever"...]   │
└─────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────┐
│ STAGE 2: POS Tagging                                    │
│ nltk.pos_tag() → fever/NN, high/JJ, chills/NNS          │
└─────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────┐
│ STAGE 3: Stopword Removal                               │
│ Removes "I","have","and" — keeps "no","not","without"   │
└─────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────┐
│ STAGE 4: Lemmatization                                  │
│ WordNetLemmatizer: "chills"→"chill", "aching"→"ache"    │
└─────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────┐
│ STAGE 5: Bigram Detection (nlp/synonyms.py)             │
│ "high fever" → high_fever (single symptom token)        │
│ "chest pain" → chest_pain, "weight loss" → weight_loss  │
└─────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────┐
│ STAGE 6: Synonym Expansion (nlp/synonyms.py)            │
│ "throwing up" → vomiting                                │
│ "runny nose" → runny_nose                               │
│ "tummy ache" → stomach_pain (150+ mappings)             │
└─────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────┐
│ STAGE 7: Named Entity Recognition (spaCy)               │
│ en_core_web_sm extracts: SYMPTOM, BODY_PART, DURATION   │
│ "fever" → SYMPTOM, "3 days" → DURATION                  │
└─────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────┐
│ STAGE 8: Negation Detection                             │
│ "no fever" → fever goes to negated_symptoms list        │
│ 40-char window scan before each symptom                 │
└─────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────┐
│ STAGE 9: Fuzzy Matching (rapidfuzz)                     │
│ "feverish" → high_fever (85% similarity, threshold 80%) │
└─────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────┐
│ STAGE 10: VADER Sentiment Analysis                      │
│ compound < -0.4 → "I'm really sorry you're going..."    │
│ compound ≥ -0.1 → "Thank you for sharing that."         │
└─────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────┐
│ STAGE 11: TF-IDF Vectorization                          │
│ TfidfVectorizer(ngram_range=(1,3), max_features=4000)   │
│ Converts text to 4000-dimensional numerical vector      │
└─────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────┐
│ STAGE 12: Duration Extraction                           │
│ Regex: "for 3 days", "since yesterday", "2 hours ago"   │
└─────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────┐
│ GROQ LLM — Symptom Extraction                           │
│ Converts natural language to clinical terms             │
│ "twisted ankle playing football" →                      │
│ "ankle sprain, swelling, painful walking"               │
└─────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────┐
│ SESSION MANAGER (session/manager.py)                    │
│ Accumulates symptoms across multiple turns              │
│ Turn 1: fever → Turn 2: + chills → Turn 3: + headache  │
└─────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────┐
│ PyTorch ML MODEL (data/model_loader.py)                 │
│ Input: 4000 TF-IDF features                             │
│ Architecture: Dense-MLP (4000→512→256→128→110)          │
│ Output: Probability over 110 diseases                   │
│ Top-5 predictions passed to Groq as hints               │
└─────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────┐
│ GROQ LLM — Primary Disease Predictor                    │
│ Reads full conversation history                         │
│ Uses ML predictions as hints                            │
│ Picks most likely disease from 110 options              │
│ Returns: disease, confidence, reasoning, triage,        │
│          follow-up questions                            │
└─────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────┐
│ SEVERITY ENGINE (predictor/severity.py)                 │
│ Averages symptom weights from Symptom-severity.csv      │
│ avg < 2 → Mild, 2-4 → Moderate, 4-6 → High, ≥6 → Crit │
└─────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────┐
│ GROQ LLM — Response Generator                           │
│ Writes empathetic, conversational doctor-like response  │
│ Uses conversation history for context                   │
└─────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────┐
│ FORMATTER (utils/formatter.py)                          │
│ Builds complete JSON response with all fields           │
└─────────────────────────────────────────────────────────┘
                              ↓
Patient sees: Disease + Confidence + Description +
              Precautions + Severity + Triage +
              Follow-up Questions + Red Flags +
              ICD-10 Code + PDF Report
```

---

## All 5 NLP Module Concepts

### Module 1 — Text Processing
| Concept | Implementation | File |
|---|---|---|
| Tokenization | `nltk.word_tokenize()` | `nlp/pipeline.py` Stage 1 |
| Text Cleaning | Lowercase, whitespace, typo fix | `data/cleaner.py` |
| Script Validation | Latin ratio check | `nlp/linguistics.py` |

### Module 2 — Morphology & Language Models
| Concept | Implementation | File |
|---|---|---|
| Stemming | Porter Stemmer | `nlp/linguistics.py` |
| Lemmatization | WordNetLemmatizer | `nlp/pipeline.py` Stage 4 |
| POS Tagging | `nltk.pos_tag()` | `nlp/pipeline.py` Stage 2 |
| N-Gram Model | NGramModel class (bigram/trigram) | `nlp/linguistics.py` |
| TF-IDF | TfidfVectorizer(ngram_range=(1,3)) | `train_model.py` |

### Module 3 — Chunking, Corpora, WordNet
| Concept | Implementation | File |
|---|---|---|
| Chunking (NP) | RegexpParser grammar | `nlp/linguistics.py` |
| NLTK Corpora | stopwords, wordnet corpus | `nlp/pipeline.py` |
| WordNet Synonyms | `wordnet.synsets()` | `nlp/linguistics.py` |
| WordNet Antonyms | `lemma.antonyms()` | `nlp/linguistics.py` |
| WordNet Hypernyms | `syn.hypernyms()` | `nlp/linguistics.py` |
| WordNet Hyponyms | `syn.hyponyms()` | `nlp/linguistics.py` |
| WordNet Meronyms | `syn.part_meronyms()` | `nlp/linguistics.py` |
| Word Similarity | `wup_similarity()` | `nlp/linguistics.py` |
| Bigram Detection | BIGRAM_SYMPTOMS dict | `nlp/synonyms.py` |

### Module 4 — NER, Parsing, WSD
| Concept | Implementation | File |
|---|---|---|
| NER | spaCy `en_core_web_sm` | `nlp/pipeline.py` Stage 7 |
| Constituency Parse | RegexpParser NP tree | `nlp/linguistics.py` |
| Dependency Parse | spaCy dep relations | `nlp/linguistics.py` |
| WSD | SYNONYM_MAP 150+ entries | `nlp/synonyms.py` |

### Module 5 — Coreference & Embeddings
| Concept | Implementation | File |
|---|---|---|
| Coreference Resolution | Rule-based pronoun resolution | `nlp/linguistics.py` |
| Word2Vec | gensim Word2Vec | `nlp/linguistics.py` |
| Fuzzy Matching | rapidfuzz ratio ≥ 80% | `nlp/pipeline.py` Stage 9 |
| VADER Sentiment | SentimentIntensityAnalyzer | `nlp/pipeline.py` Stage 10 |

---

## Deep Learning Model

**Architecture: Dense-MLP (PyTorch)**
```
Input: 4000 TF-IDF features
  → Dense(512) + BatchNorm + ReLU + Dropout(0.4)
  → Dense(256) + BatchNorm + ReLU + Dropout(0.3)
  → Dense(128) + BatchNorm + ReLU + Dropout(0.3)
  → Dense(110) + Softmax
Output: Probability over 110 diseases
```

**Training:**
- Dataset: DxGPT v3 (500,000 rows)
- GPU: NVIDIA GTX 1650 (CUDA)
- Optimizer: AdamW
- Epochs: 17 (early stopping)
- Validation Accuracy: **98.32%**
- F1-Score: **98.33%**

---

## Datasets

| File | Rows | Content |
|---|---|---|
| dxgpt_v3_500k.csv | 500,000 | Natural language symptom descriptions + 110 diseases |
| nhs_medical_training_data_200k.csv | 200,000 | Voice transcripts of patient symptoms |
| symptom_Description.csv | 110 | Medical descriptions per disease |
| symptom_precaution_fixed.csv | 110 | Clinical precautions per disease |
| Symptom-severity_fixed.csv | 327 | Symptom severity weights (1-7) |

---

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| POST | `/predict` | Text symptom input → prediction |
| POST | `/voice` | Voice transcript → prediction |
| GET | `/symptoms` | All 327 canonical symptoms |
| GET | `/diseases` | All 110 diseases + descriptions |
| GET | `/health` | System status |
| GET | `/model-info` | Model architecture + metrics |
| POST | `/nlp-analysis` | Full linguistic analysis |
| POST | `/session/reset` | Clear conversation |
| POST | `/hospitals/nearby` | Find hospitals/clinics near a location |
| GET | `/hospitals/geocode` | Convert location text to coordinates |

---

## Nearby Hospital Suggestion Feature

Added as a post-submission enhancement. After a disease prediction, the system conditionally suggests nearby hospitals or clinics based on severity.

### How It Works

```
Disease Prediction Result
         ↓
Severity Gate Check
         ↓
┌────────────────────────────────────────────────────────┐
│ Mild severity OR disease in MILD_DISEASE_OVERRIDES?    │
│ (Gastroenteritis, Common Cold, Migraine, UTI, etc.)    │
│                                                        │
│  YES → Show passive teal text-link button:             │
│        "Looking for a doctor? Search nearby clinics."  │
│        (user must click — never auto-triggered)        │
│                                                        │
│  NO  → Show location prompt automatically:             │
│        "Your condition is High severity.               │
│         Would you like to find nearby hospitals?"      │
└────────────────────────────────────────────────────────┘
         ↓
Patient enters location (text) or clicks "Use My Location" (GPS)
         ↓
┌────────────────────────────────────────────────────────┐
│ Text input → Nominatim geocoding → lat/lng             │
│ GPS input  → browser geolocation → lat/lng             │
│             + reverse geocode for readable name        │
└────────────────────────────────────────────────────────┘
         ↓
Severity-aware Overpass API query (OpenStreetMap)
         ↓
┌────────────────────────────────────────────────────────┐
│ Critical/High → amenity=hospital + emergency=yes       │
│ Moderate      → amenity=hospital OR amenity=clinic     │
│ Mild (passive)→ amenity=clinic OR amenity=doctors      │
└────────────────────────────────────────────────────────┘
         ↓
Results sorted by Haversine distance, capped at 5
         ↓
Hospital Panel rendered inside result card:
  - Hospital name
  - Readable address (reverse geocoded if OSM has no tags)
  - Distance in km
  - 🗺️ Get Directions (Google Maps deep-link)
  - 📞 Call Hospital (tel: link, only if phone available)
  - 📍 Change Location button
```

### Fallback (Demo Day Safety Net)

If Overpass API times out or returns an error, the system automatically serves 3 hardcoded Indian hospitals from `data/hospitals_fallback.json`:
- All India Institute of Medical Sciences (AIIMS), New Delhi
- Tata Memorial Hospital, Mumbai
- Christian Medical College, Vellore

The UI shows a subtle notice: "Live hospital data unavailable — showing sample results."

### New Files Added

| File | Purpose |
|---|---|
| `hospital/__init__.py` | Public module interface |
| `hospital/resolver.py` | Location_Resolver — Nominatim geocoding + reverse geocoding |
| `hospital/finder.py` | Hospital_Finder — Overpass query, Haversine distance, fallback |
| `routes/hospitals.py` | Flask Blueprint — POST /hospitals/nearby, GET /hospitals/geocode |
| `data/hospitals_fallback.json` | 3 hardcoded fallback hospitals |

### Config Constants Added (config.py)

```python
HOSPITAL_SEARCH_RADIUS_KM = 10        # default search radius
HOSPITAL_SEARCH_RADIUS_WIDE_KM = 15   # auto-expand if 10km returns zero
HOSPITAL_MAX_RESULTS = 5              # max hospitals shown
HOSPITAL_GEOCODE_TIMEOUT_S = 5        # Nominatim timeout
HOSPITAL_OVERPASS_TIMEOUT_S = 15      # Overpass timeout
HOSPITAL_FALLBACK_ENABLED = True      # enable/disable fallback
HOSPITAL_DATA_SOURCE = "live"         # "live" or "static"

# Self-limiting diseases that never show hospital prompt
MILD_DISEASE_OVERRIDES = {
    "Gastroenteritis", "Common Cold", "Influenza", "Allergy",
    "Migraine", "GERD", "Urinary tract infection", ...
}
```

### Severity Gate Logic

| Severity | Disease Override? | UI Shown |
|---|---|---|
| Mild | — | Passive "Search nearby clinics" text-link |
| Any | In MILD_DISEASE_OVERRIDES | Passive "Search nearby clinics" text-link |
| Moderate | No | Location prompt → hospital OR clinic search |
| High | No | Location prompt → emergency=yes hospital search |
| Critical | No | Location prompt → emergency=yes hospital search |

---

## Project Structure

```
D:\MINI NEW\
├── app.py                    Flask entry point
├── config.py                 Constants (emergency keywords, negation cues)
├── train_model.py            PyTorch GPU training pipeline
├── requirements.txt          All Python dependencies
├── .env                      API keys (GROQ_API_KEY)
├── data/
│   ├── cleaner.py            Dataset cleaning (typos, normalization)
│   ├── loader.py             KnowledgeBase (loads all 4 CSVs)
│   └── model_loader.py       PyTorch model + DxGPT KB loader
├── nlp/
│   ├── pipeline.py           12-stage NLP pipeline
│   ├── synonyms.py           150+ synonym + bigram maps
│   ├── groq_engine.py        Groq LLM (symptom extract + predict + respond)
│   └── linguistics.py        All NLP module concepts
├── predictor/
│   ├── engine.py             3-layer disease predictor
│   ├── severity.py           Mild/Moderate/High/Critical
│   └── triage.py             Emergency keyword detection
├── session/
│   └── manager.py            Multi-turn conversation memory
├── utils/
│   └── formatter.py          JSON response builder
├── routes/
│   ├── predict.py            /predict, /voice, /session/reset
│   ├── info.py               /symptoms, /diseases, /health, /model-info, /nlp-analysis
│   ├── pages.py              /, /library, /emergency
│   └── hospitals.py          /hospitals/nearby, /hospitals/geocode (NEW)
├── hospital/                 NEW — Nearby Hospital Suggestion module
│   ├── __init__.py           Public interface
│   ├── resolver.py           Nominatim geocoding + reverse geocoding
│   └── finder.py             Overpass API, Haversine distance, fallback logic
├── templates/
│   ├── index.html            Main chat UI
│   ├── library.html          Health library (110 diseases)
│   └── emergency.html        Emergency guide + first aid
├── static/
│   ├── css/main.css          Global styles, responsive layout
│   ├── css/chat.css          Chat bubbles, result cards, emergency banner
│   ├── css/components.css    Autocomplete, library, emergency page
│   ├── js/voice.js           Web Speech API integration
│   ├── js/chat.js            Chat UI, result rendering, session
│   ├── js/autocomplete.js    Symptom autocomplete dropdown
│   ├── js/pdf.js             PDF report generation (jsPDF)
│   └── js/i18n.js            Hindi locale support
└── savedmodels/
    ├── diseasemodel.pt       Trained PyTorch model (98.32% accuracy)
    ├── tfidfvectorizer.pkl   Fitted TF-IDF vectorizer
    ├── labelencoder.pkl      Disease label encoder
    ├── dxgpt_knowledge_base.json  ICD-10, triage, follow-ups, red flags
    ├── classification_report.txt  Model evaluation report
    └── confusion_matrix.png  Confusion matrix heatmap
```

---

## How to Run

```bash
# 1. Activate virtual environment (Python 3.11)
.venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Download spaCy model
python -m spacy download en_core_web_sm

# 4. Download NLTK data
python -c "import nltk; nltk.download('all')"

# 5. Train the model (or use pre-trained from savedmodels/)
python train_model.py

# 6. Start the app
python app.py

# 7. Open in Chrome or Edge (required for voice)
# http://localhost:5000
```

---

## Disclaimer

This tool provides general health guidance only. Always consult a qualified doctor for medical decisions.
