# MedLex — Complete Project Context for Report Generation

## Project Identity

- **Project Name:** MedLex — Voice-Enabled Symptom-Based Disease Prediction System
- **Course:** 23AD653 Mini Project IV: Natural Language Processing
- **Institution:** [Your Institution Name]
- **Academic Year:** 2024–2025
- **Tech Stack:** Python, Flask, PyTorch, NLTK, spaCy, Groq LLM (Llama 3.3 70B), Vanilla JS

---

## Problem Statement

Patients in India often lack immediate access to medical guidance. They either self-diagnose using unreliable internet searches or delay seeking care due to uncertainty about symptom severity. MedLex addresses this by providing an intelligent, conversational health assistant that:
1. Understands natural language symptom descriptions (voice or text)
2. Applies clinical NLP techniques to extract and analyse symptoms
3. Predicts the most likely disease using a trained deep learning model
4. Provides severity assessment, precautions, first aid, and nearby hospital suggestions
5. Shows follow-up questions as clickable chips after each prediction

---

## Objectives

1. Build a production-quality Flask web application for symptom-based disease prediction
2. Implement a 12-stage NLP pipeline covering all 5 NLP module concepts
3. Train a PyTorch deep learning model achieving ≥90% validation accuracy
4. Integrate Groq LLM (Llama 3.3 70B) as the primary disease predictor with ML as hints
5. Implement voice input using the browser Web Speech API
6. Add severity-gated nearby hospital suggestion using OpenStreetMap APIs
7. Build a single-page UI with inline Health Library and Emergency Guide tabs

---

## System Architecture

### High-Level Architecture

```
Browser (Chrome/Edge)
    │
    ├── Voice Input (Web Speech API) ──────────────────────┐
    ├── Text Input (Textarea)                              │
    └── Chat UI (Vanilla JS)                               │
                                                           ▼
                                              Flask Application (Python)
                                                           │
                    ┌──────────────────────────────────────┤
                    │                                      │
              POST /predict                        POST /hospitals/nearby
              POST /voice                          GET /hospitals/geocode
                    │
                    ▼
         ┌─────────────────────┐
         │  12-Stage NLP       │
         │  Pipeline           │
         │  (nlp/pipeline.py)  │
         └────────┬────────────┘
                  │
         ┌────────▼────────────┐
         │  Groq LLM           │
         │  Symptom Extraction │
         │  (groq_engine.py)   │
         └────────┬────────────┘
                  │
         ┌────────▼────────────┐
         │  Session Manager    │
         │  Symptom Accumulate │
         │  (session/manager)  │
         └────────┬────────────┘
                  │
         ┌────────▼────────────┐
         │  PyTorch ML Model   │
         │  Top-5 Predictions  │
         │  (model_loader.py)  │
         └────────┬────────────┘
                  │
         ┌────────▼────────────┐
         │  Groq LLM           │
         │  Primary Predictor  │
         │  (groq_engine.py)   │
         └────────┬────────────┘
                  │
         ┌────────▼────────────┐
         │  Severity Engine    │
         │  (severity.py)      │
         └────────┬────────────┘
                  │
         ┌────────▼────────────┐
         │  Groq LLM           │
         │  Response Generator │
         │  (groq_engine.py)   │
         └────────┬────────────┘
                  │
              JSON Response → Browser → Chat UI
                  │
         ┌────────▼────────────┐
         │  Hospital Finder    │
         │  (hospital/)        │
         │  Severity-gated     │
         └─────────────────────┘
```

---

## Complete 12-Stage NLP Pipeline

Every patient message passes through all 12 stages in `nlp/pipeline.py`:

| Stage | Name | Implementation | Example |
|---|---|---|---|
| 0 | Emergency Triage | Keyword scan (40+ red-flags) | "chest pain" → emergency alert |
| 1 | Tokenization | `nltk.word_tokenize()` | "high fever" → ["high", "fever"] |
| 2 | POS Tagging | `nltk.pos_tag()` | fever/NN, high/JJ |
| 3 | Stopword Removal | NLTK stopwords (preserve negations) | removes "I","have" keeps "no","not" |
| 4 | Lemmatization | `WordNetLemmatizer` | "chills"→"chill", "aching"→"ache" |
| 5 | Bigram Detection | BIGRAM_SYMPTOMS dict | "high fever"→`high_fever` |
| 6 | Synonym Expansion | SYNONYM_MAP (150+ entries) | "throwing up"→`vomiting` |
| 7 | NER | spaCy `en_core_web_sm` | extracts SYMPTOM, BODY_PART, DURATION |
| 8 | Negation Detection | 40-char window regex scan | "no fever"→fever in negated list |
| 9 | Fuzzy Matching | rapidfuzz ratio ≥ 80% | "feverish"→`high_fever` (85%) |
| 10 | VADER Sentiment | `SentimentIntensityAnalyzer` | compound < -0.4 → empathetic prefix |
| 11 | TF-IDF Vectorization | `TfidfVectorizer(ngram_range=(1,3))` | 4000-dim feature vector |
| 12 | Duration Extraction | Regex patterns | "for 3 days", "since yesterday" |

---

## All 5 NLP Module Concepts Implemented

### Module 1 — Text Processing
| Concept | Implementation | File |
|---|---|---|
| Tokenization | `nltk.word_tokenize()` | `nlp/pipeline.py` Stage 1 |
| Text Cleaning | Lowercase, whitespace, typo correction | `data/cleaner.py` |
| Script Validation | Latin character ratio check | `nlp/linguistics.py` |

### Module 2 — Morphology & Language Models
| Concept | Implementation | File |
|---|---|---|
| Stemming | Porter Stemmer | `nlp/linguistics.py` |
| Lemmatization | WordNetLemmatizer | `nlp/pipeline.py` Stage 4 |
| POS Tagging | `nltk.pos_tag()` | `nlp/pipeline.py` Stage 2 |
| N-Gram Model | NGramModel class (bigram/trigram) | `nlp/linguistics.py` |
| TF-IDF | TfidfVectorizer(ngram_range=(1,3), max_features=4000) | `train_model.py` |

### Module 3 — Chunking, Corpora, WordNet
| Concept | Implementation | File |
|---|---|---|
| NP Chunking | RegexpParser grammar | `nlp/linguistics.py` |
| NLTK Corpora | stopwords, wordnet | `nlp/pipeline.py` |
| WordNet Synonyms | `wordnet.synsets()` | `nlp/linguistics.py` |
| WordNet Antonyms | `lemma.antonyms()` | `nlp/linguistics.py` |
| WordNet Hypernyms | `syn.hypernyms()` | `nlp/linguistics.py` |
| WordNet Hyponyms | `syn.hyponyms()` | `nlp/linguistics.py` |
| WordNet Meronyms | `syn.part_meronyms()` | `nlp/linguistics.py` |
| Word Similarity | `wup_similarity()` | `nlp/linguistics.py` |
| Bigram Detection | BIGRAM_SYMPTOMS dict (50+ pairs) | `nlp/synonyms.py` |

### Module 4 — NER, Parsing, WSD
| Concept | Implementation | File |
|---|---|---|
| Named Entity Recognition | spaCy `en_core_web_sm` | `nlp/pipeline.py` Stage 7 |
| Constituency Parsing | RegexpParser NP tree | `nlp/linguistics.py` |
| Dependency Parsing | spaCy dependency relations | `nlp/linguistics.py` |
| Word Sense Disambiguation | SYNONYM_MAP 150+ colloquial→canonical | `nlp/synonyms.py` |

### Module 5 — Coreference & Embeddings
| Concept | Implementation | File |
|---|---|---|
| Coreference Resolution | Rule-based pronoun resolution | `nlp/linguistics.py` |
| Word2Vec Embeddings | gensim Word2Vec | `nlp/linguistics.py` |
| Fuzzy String Matching | rapidfuzz ratio ≥ 80% threshold | `nlp/pipeline.py` Stage 9 |
| Sentiment Analysis | VADER SentimentIntensityAnalyzer | `nlp/pipeline.py` Stage 10 |

---

## Deep Learning Model

### Architecture: Dense-MLP (PyTorch)

```
Input Layer:    4000 TF-IDF features (ngram_range=(1,3))
                        ↓
Hidden Layer 1: Dense(512) + BatchNorm + ReLU + Dropout(0.4)
                        ↓
Hidden Layer 2: Dense(256) + BatchNorm + ReLU + Dropout(0.3)
                        ↓
Hidden Layer 3: Dense(128) + BatchNorm + ReLU + Dropout(0.3)
                        ↓
Output Layer:   Dense(110) + Softmax
                        ↓
Output: Probability distribution over 110 diseases
```

### Training Details

| Parameter | Value |
|---|---|
| Dataset | DxGPT v3 — 500,000 rows |
| Diseases | 110 classes |
| GPU | NVIDIA GTX 1650 (CUDA) |
| Optimizer | AdamW |
| Learning Rate | 0.001 with scheduler |
| Epochs | 17 (early stopping, patience=5) |
| Batch Size | 32 |
| Train/Val Split | 80/20 |
| Validation Accuracy | **98.32%** |
| F1-Score (weighted) | **98.33%** |

### Model Files (savedmodels/)

| File | Purpose |
|---|---|
| `diseasemodel.pt` | Trained PyTorch model weights |
| `tfidfvectorizer.pkl` | Fitted TF-IDF vectorizer |
| `labelencoder.pkl` | Disease label encoder |
| `dxgpt_knowledge_base.json` | ICD-10 codes, triage levels, follow-up questions, red flags |
| `classification_report.txt` | Per-class precision, recall, F1 |
| `confusion_matrix.png` | 110×110 confusion matrix heatmap |
| `training_log.csv` | Per-epoch accuracy and loss |

---

## Groq LLM Integration (Llama 3.3 70B)

The system uses Groq API (free tier) with Llama 3.3 70B for three tasks:

### Task 1: Symptom Extraction (`extract_symptoms_with_llm`)
- Converts natural language to canonical symptom names
- Example: "twisted ankle playing football, it's swollen" → `ankle_pain`, `swelling`, `painful_walking`
- Merges with NLP pipeline results for maximum coverage

### Task 2: Primary Disease Prediction (`predict_disease_with_llm`)
- Receives full conversation history (last 6 turns)
- Receives ML model's top-5 predictions as hints
- Returns: disease name, confidence %, reasoning, triage level, 3 follow-up questions
- Safety rule: never suggests A&E/emergency with fewer than 3 confirmed symptoms

### Task 3: Conversational Response Generation (`generate_medical_response`)
- Always runs in **prediction mode** — generates a full empathetic response
- Includes: empathy, condition explanation, 2-3 first aid/home care steps, warning sign, severity-appropriate doctor advice, one follow-up question
- Emergency: starts with "Please call 102 or 108 immediately!"

---

## Conversation Flow (Current Implementation)

Every message from the patient triggers the full pipeline and shows a complete result card. This is the stable, working behaviour:

```
Patient sends message
        ↓
Full 12-stage NLP pipeline runs
        ↓
Groq extracts symptoms + predicts disease
        ↓
Session accumulates symptoms across turns
        ↓
Full result card shown:
  - Disease name + confidence bar
  - Severity badge (💚/💛/⚠️/🚨)
  - Disease description
  - Precautions grid
  - Detected symptom chips
  - Alternative diagnoses
  - Triage recommendation
  - ICD-10 code + body system
  - Duration
  - Download Report button
        ↓
Groq LLM response shown above card
(empathetic, first aid steps, warning signs)
        ↓
Follow-up question chips appear as separate AI bubble
(3 clickable chips — tapping auto-sends the question)
        ↓
Hospital/clinic suggestion based on severity:
  - Mild disease override → passive "Search nearby clinics" link
  - Moderate → location prompt → hospital OR clinic search
  - High/Critical → location prompt → emergency=yes hospital search
```

---

## Nearby Hospital Suggestion Feature

### Overview
After every disease prediction, the system conditionally suggests nearby hospitals or clinics based on severity level and disease type.

### Severity Gate

| Condition | UI Behaviour |
|---|---|
| Severity = Mild | Passive teal text-link: "Looking for a doctor? Search nearby clinics." |
| Disease in MILD_DISEASE_OVERRIDES (Gastroenteritis, Common Cold, Migraine, UTI, etc.) | Same passive button regardless of symptom weights |
| Severity = Moderate | Location prompt → searches `amenity=hospital OR amenity=clinic` |
| Severity = High | Location prompt → searches `amenity=hospital AND emergency=yes` |
| Severity = Critical | Location prompt → searches `amenity=hospital AND emergency=yes` |

### MILD_DISEASE_OVERRIDES (22 diseases)
Gastroenteritis, Common Cold, Influenza, Allergy, Drug Reaction, Chicken pox, Impetigo, Acne, Psoriasis, Fungal infection, Dimorphic Hemorrhoids, Cervical spondylosis, Hypoglycemia, Migraine, Osteoarthritis, Arthritis, Vertigo, Hypothyroidism, Hyperthyroidism, GERD, Peptic ulcer disease, Urinary tract infection

### Location Input Methods
1. **Text input**: Patient types city/address → Nominatim geocoding → lat/lng
2. **GPS button**: Browser `navigator.geolocation` → lat/lng → reverse geocoded to readable city name

### Hospital Search (OpenStreetMap Overpass API)
- Uses GET request with `Accept: */*` header (avoids 406 errors)
- Default radius: 10 km (auto-expands to 15 km if zero results)
- Results sorted by Haversine distance, capped at 5
- Each hospital card: name, readable address (reverse geocoded), distance, Google Maps link, phone call link
- "Change Location" button re-opens the location prompt

### Demo Day Failsafe
If Overpass API fails, automatically serves 3 hardcoded Indian hospitals from `data/hospitals_fallback.json`:
- AIIMS New Delhi (+91-11-26588500)
- Tata Memorial Hospital Mumbai (+91-22-24177000)
- Christian Medical College Vellore (+91-416-2281000)

---

## UI Features

### Single-Page Application (No Navigation Away)
All sections are inline — switching tabs never destroys the chat conversation:
- **Symptom Checker**: Main chat interface (default)
- **Health Library**: All 110 diseases with descriptions, live search by name or symptom
- **Emergency**: Inline emergency contacts (102/108/100/1800-180-1104) + 6 first aid cards
- **About**: Project information

### Chat Interface
- User messages: right-aligned blue bubbles
- AI responses: left-aligned white cards with LLM text above the result card
- Result card: disease, confidence bar, severity badge, description, precautions grid, symptom chips, alternatives, triage, ICD-10, duration, Download Report button
- Follow-up chips: separate AI bubble with 3 clickable question buttons — tapping auto-sends
- Hospital panel: appended to result card after location search

### Voice Input
- Web Speech API (browser-native, no server audio)
- Language: en-IN with en-US fallback
- Visual "Listening…" indicator, auto-submits on result
- Graceful degradation if API unsupported

### PDF Report
- Client-side jsPDF generation
- Includes disease, confidence, severity, symptoms, precautions, disclaimer

### Accessibility
- ARIA labels on all interactive elements
- Keyboard navigation, visible focus indicators
- Minimum 4.5:1 color contrast
- Hindi locale support

---

## Datasets Used

| File | Rows | Purpose |
|---|---|---|
| `dxgpt_v3_500k.csv` | 500,000 | Primary training: natural language symptoms + 110 diseases |
| `nhs_medical_training_data_200k.csv` | 200,000 | Voice transcript training data |
| `symptom_Description.csv` | 110 | Disease descriptions for result cards |
| `symptom_precaution_fixed.csv` | 110 | Clinical precautions per disease |
| `Symptom-severity_fixed.csv` | 327 | Symptom severity weights (1–7 scale) |
| `dataset.csv` | ~4,920 | Structured symptom-disease pairs (41 diseases) |

---

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| POST | `/predict` | Text symptom input → full prediction JSON |
| POST | `/voice` | Voice transcript → same pipeline as /predict |
| GET | `/symptoms` | All canonical symptom names (for autocomplete) |
| GET | `/diseases` | All disease names + descriptions |
| GET | `/health` | System status, model loaded flag, uptime |
| GET | `/model-info` | Model architecture, accuracy, parameters |
| POST | `/nlp-analysis` | Full linguistic analysis of input text |
| POST | `/session/reset` | Clear conversation and session |
| POST | `/hospitals/nearby` | Find hospitals/clinics near a location |
| GET | `/hospitals/geocode` | Convert location string to coordinates |

### /predict Response Schema

```json
{
  "disease": "Malaria",
  "confidence": 87.3,
  "source": "Groq+ML",
  "severity_level": "High",
  "severity_score": 4.8,
  "severity_emoji": "⚠️",
  "description": "An infectious disease caused by...",
  "precautions": ["drink papaya leaf juice", "avoid fatty spicy food"],
  "confirmed_symptoms": [{"symptom": "high_fever", "weight": 7, "match_type": "exact"}],
  "negated_symptoms": [],
  "alternatives": [{"disease": "Dengue", "confidence": 62.1}],
  "emergency": false,
  "emergency_contacts": [],
  "llm_response": "I understand you're feeling unwell...",
  "followup_questions": ["Do you have chills?", "Any recent travel?", "Do you have body aches?"],
  "triage_recommendation": "See GP",
  "icd10": "B54",
  "body_system": "Infectious",
  "red_flags": ["Severe headache", "Difficulty breathing"],
  "symptom_duration": "for 3 days",
  "session_symptom_count": 3,
  "response_mode": "prediction",
  "sequence_insight": ""
}
```

### /hospitals/nearby Response Schema

```json
{
  "hospitals": [
    {
      "name": "Kumaran Hospital",
      "address": "Sivakasi, Virudhunagar",
      "distance_km": 6.3,
      "lat": 9.4881,
      "lng": 77.8142,
      "directions_url": "https://www.google.com/maps/dir/?api=1&destination=9.4881,77.8142",
      "phone": null
    }
  ],
  "search_location": "Sivakasi, Virudhunagar",
  "search_radius_km": 10,
  "filter_type": "emergency",
  "suppressed": false,
  "fallback_used": false,
  "source": "live",
  "is_clinic_search": false
}
```

---

## Project File Structure

```
D:\MINI NEW\
├── app.py                         Flask entry point, blueprint registration
├── config.py                      All constants:
│                                  - MAX_INPUT_CHARS, SESSION_TTL, FUZZY_THRESHOLD
│                                  - HIGH_RISK_DISEASES, NEGATION_CUES, EMERGENCY_KEYWORDS
│                                  - HOSPITAL_SEARCH_RADIUS_KM=10, HOSPITAL_MAX_RESULTS=5
│                                  - HOSPITAL_FALLBACK_ENABLED, HOSPITAL_DATA_SOURCE
│                                  - MILD_DISEASE_OVERRIDES (22 diseases)
├── train_model.py                 PyTorch GPU training pipeline
├── requirements.txt               All Python dependencies (including requests)
├── .env                           GROQ_API_KEY
│
├── data/
│   ├── cleaner.py                 Dataset cleaning (typos, normalization, deduplication)
│   ├── loader.py                  KnowledgeBase class (loads all CSVs)
│   ├── model_loader.py            PyTorch model + DxGPT knowledge base loader
│   └── hospitals_fallback.json   3 hardcoded fallback hospitals (AIIMS, Tata, CMC)
│
├── nlp/
│   ├── pipeline.py                12-stage NLP pipeline (NLPPipeline class)
│   ├── synonyms.py                150+ synonym map + 50+ bigram symptom map
│   ├── groq_engine.py             Groq LLM: symptom extraction, prediction, response
│   │                              (3 functions: extract_symptoms, predict_disease,
│   │                               generate_medical_response)
│   ├── linguistics.py             All NLP module concepts (WordNet, Word2Vec, etc.)
│   └── bilstm_session.py          BiLSTM sequence analysis for dangerous progressions
│
├── predictor/
│   ├── engine.py                  3-layer disease predictor (ML + overlap + safety gate)
│   ├── severity.py                Severity: Mild(<2)/Moderate(2-4)/High(4-6)/Critical(≥6)
│   └── triage.py                  Emergency keyword detection (40+ red-flag phrases)
│
├── session/
│   └── manager.py                 Multi-turn conversation:
│                                  - symptom accumulation (union, no duplicates)
│                                  - turn_count, prev_symptom_count tracking
│                                  - 30-min TTL expiry
│
├── utils/
│   └── formatter.py               JSON response builder
│
├── routes/
│   ├── predict.py                 POST /predict, POST /voice, POST /session/reset
│   │                              Always returns response_mode="prediction"
│   ├── info.py                    GET /symptoms, /diseases, /health, /model-info, /nlp-analysis
│   ├── pages.py                   GET / (passes disease objects with name+description)
│   └── hospitals.py               POST /hospitals/nearby, GET /hospitals/geocode
│                                  (force_clinic flag for passive clinic search)
│
├── hospital/
│   ├── __init__.py                Public interface
│   ├── resolver.py                Location_Resolver:
│   │                              - resolve(query) → Nominatim geocoding
│   │                              - reverse_geocode(lat, lng) → readable city name
│   └── finder.py                  Hospital_Finder:
│                                  - build_overpass_query(lat, lng, radius_m, severity)
│                                  - haversine(lat1, lng1, lat2, lng2) → km
│                                  - find_nearby_hospitals() with retry + fallback
│
├── templates/
│   ├── index.html                 Main SPA:
│   │                              - Chat UI (Symptom Checker tab)
│   │                              - Inline Health Library (110 diseases, searchable)
│   │                              - Inline Emergency Guide (contacts + 6 first aid cards)
│   │                              - About section
│   │                              - Tab switching JS (no page navigation)
│   │                              - window.MEDLEX_DISEASES set before tab script
│   ├── library.html               Standalone health library (separate page)
│   └── emergency.html             Standalone emergency guide (separate page)
│
├── static/
│   ├── css/main.css               Global styles, responsive layout, color palette
│   ├── css/chat.css               Chat bubbles, result cards, severity badges,
│   │                              emergency banner, hospital panel styles
│   ├── css/components.css         Autocomplete, library grid, wellness tips
│   ├── js/voice.js                Web Speech API (en-IN + en-US fallback)
│   ├── js/chat.js                 Chat UI, result rendering, follow-up chips,
│   │                              hospital suggestion UI (buildLocationPrompt,
│   │                              buildPassiveClinicButton, buildHospitalPanel,
│   │                              _buildChangeLocationBtn), tab switching
│   ├── js/autocomplete.js         Symptom autocomplete dropdown
│   ├── js/pdf.js                  PDF report generation (jsPDF)
│   └── js/i18n.js                 Hindi locale support
│
└── savedmodels/
    ├── diseasemodel.pt            Trained PyTorch model (98.32% accuracy)
    ├── tfidfvectorizer.pkl        Fitted TF-IDF vectorizer
    ├── labelencoder.pkl           Disease label encoder
    ├── dxgpt_knowledge_base.json  ICD-10, triage, follow-ups, red flags per disease
    ├── classification_report.txt  Per-class precision, recall, F1
    ├── confusion_matrix.png       110×110 confusion matrix heatmap
    └── training_log.csv           Per-epoch accuracy and loss curves
```

---

## Key Technical Innovations

### 1. Hybrid Prediction Architecture
Two-layer prediction:
- **Layer 1 (ML)**: PyTorch Dense-MLP gives top-5 disease probabilities from TF-IDF features
- **Layer 2 (LLM)**: Groq Llama 3.3 70B uses ML hints + full conversation history for final prediction

### 2. Severity-Aware Hospital Routing
Overpass API query adapts to severity:
- Critical/High: `amenity=hospital AND emergency=yes` (ERs only)
- Moderate: `amenity=hospital OR amenity=clinic`
- Mild passive: `amenity=clinic OR amenity=doctors OR amenity=pharmacy`

### 3. Disease-Level Severity Override
22 self-limiting diseases bypass the hospital prompt regardless of symptom weights. Gastroenteritis with `diarrhea` (weight=4) would normally score High, but the override shows only the passive clinic button.

### 4. Reverse Geocoding for Readability
When GPS coordinates are used, the system calls Nominatim `/reverse` to convert `9.5245, 77.8578` → `Sivakasi, Virudhunagar` for the hospital panel header and address fields.

### 5. Demo Day Failsafe
Overpass API uses GET with `Accept: */*` (fixes 406 errors). If it still fails, 3 hardcoded hospitals serve automatically. UI renders identically to live results.

### 6. Follow-up Chips as Separate Bubble
After each result card, follow-up questions appear as a separate AI message with clickable blue chip buttons. Tapping a chip auto-fills and auto-sends the question, continuing the conversation naturally.

### 7. Single-Page Tab Architecture
Health Library and Emergency Guide are inline sections — switching tabs never navigates away and never destroys the chat conversation. `window.MEDLEX_DISEASES` is set before the tab-switching script to ensure library data is available.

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

# 5. Set GROQ_API_KEY in .env file
# GROQ_API_KEY=your_key_here

# 6. Train the model (or use pre-trained from savedmodels/)
python train_model.py

# 7. Start the app
python app.py

# 8. Open in Chrome or Edge (required for voice input)
# http://localhost:5000
```

---

## Sample Test Inputs for Demonstration

### Emergency Banner + Hospital Prompt (Critical)
```
"I have severe chest pain going to my left arm and I am sweating a lot"
```

### Full Result Card + Hospital Prompt (High Severity)
```
"I have high fever, chills, sweating and headache for 3 days"
```

### Full Result Card + Passive Clinic Button (Mild Override)
```
"I have stomach pain and loose stools for 2 days"
```

### Voice Input Demo
Click 🎤 Speak and say: "I have fever and body aches since yesterday"

### Hospital Search Demo
After any High severity prediction, type "Sivakasi" in the location box — shows real hospitals (Kumaran Hospital, Thiruthangal Government Hospital, MSB Multispeciality, etc.)

---

## Disclaimer

This tool provides general health guidance only. Always consult a qualified doctor for medical decisions. MedLex is built for educational purposes as part of a university NLP project.

---

## Problem Statement

Patients in India often lack immediate access to medical guidance. They either self-diagnose using unreliable internet searches or delay seeking care due to uncertainty about symptom severity. MedLex addresses this by providing an intelligent, conversational health assistant that:
1. Understands natural language symptom descriptions (voice or text)
2. Applies clinical NLP techniques to extract and analyse symptoms
3. Predicts the most likely disease using a trained deep learning model
4. Provides severity assessment, precautions, first aid, and nearby hospital suggestions
5. Engages in a multi-turn conversation to gather more information before showing predictions

---

## Objectives

1. Build a production-quality Flask web application for symptom-based disease prediction
2. Implement a 12-stage NLP pipeline covering all 5 NLP module concepts
3. Train a PyTorch deep learning model achieving ≥90% validation accuracy
4. Integrate Groq LLM (Llama 3.3 70B) as the primary disease predictor with ML as hints
5. Implement voice input using the browser Web Speech API
6. Add severity-gated nearby hospital suggestion using OpenStreetMap APIs
7. Build an interactive conversational UI that asks follow-up questions naturally

---

## System Architecture

### High-Level Architecture

```
Browser (Chrome/Edge)
    │
    ├── Voice Input (Web Speech API) ──────────────────────┐
    ├── Text Input (Textarea)                              │
    └── Chat UI (Vanilla JS)                               │
                                                           ▼
                                              Flask Application (Python)
                                                           │
                    ┌──────────────────────────────────────┤
                    │                                      │
              POST /predict                        POST /hospitals/nearby
              POST /voice                          GET /hospitals/geocode
                    │
                    ▼
         ┌─────────────────────┐
         │  12-Stage NLP       │
         │  Pipeline           │
         │  (nlp/pipeline.py)  │
         └────────┬────────────┘
                  │
         ┌────────▼────────────┐
         │  Groq LLM           │
         │  Symptom Extraction │
         │  (groq_engine.py)   │
         └────────┬────────────┘
                  │
         ┌────────▼────────────┐
         │  Session Manager    │
         │  Symptom Accumulate │
         │  (session/manager)  │
         └────────┬────────────┘
                  │
         ┌────────▼────────────┐
         │  PyTorch ML Model   │
         │  Top-5 Predictions  │
         │  (model_loader.py)  │
         └────────┬────────────┘
                  │
         ┌────────▼────────────┐
         │  Groq LLM           │
         │  Primary Predictor  │
         │  (groq_engine.py)   │
         └────────┬────────────┘
                  │
         ┌────────▼────────────┐
         │  Severity Engine    │
         │  (severity.py)      │
         └────────┬────────────┘
                  │
         ┌────────▼────────────┐
         │  Groq LLM           │
         │  Response Generator │
         │  (groq_engine.py)   │
         └────────┬────────────┘
                  │
              JSON Response → Browser → Chat UI
```

---

## Complete 12-Stage NLP Pipeline

Every patient message passes through all 12 stages in `nlp/pipeline.py`:

| Stage | Name | Implementation | Example |
|---|---|---|---|
| 0 | Emergency Triage | Keyword scan (40+ red-flags) | "chest pain" → emergency alert |
| 1 | Tokenization | `nltk.word_tokenize()` | "high fever" → ["high", "fever"] |
| 2 | POS Tagging | `nltk.pos_tag()` | fever/NN, high/JJ |
| 3 | Stopword Removal | NLTK stopwords (preserve negations) | removes "I","have" keeps "no","not" |
| 4 | Lemmatization | `WordNetLemmatizer` | "chills"→"chill", "aching"→"ache" |
| 5 | Bigram Detection | BIGRAM_SYMPTOMS dict | "high fever"→`high_fever` |
| 6 | Synonym Expansion | SYNONYM_MAP (150+ entries) | "throwing up"→`vomiting` |
| 7 | NER | spaCy `en_core_web_sm` | extracts SYMPTOM, BODY_PART, DURATION |
| 8 | Negation Detection | 40-char window regex scan | "no fever"→fever in negated list |
| 9 | Fuzzy Matching | rapidfuzz ratio ≥ 80% | "feverish"→`high_fever` (85%) |
| 10 | VADER Sentiment | `SentimentIntensityAnalyzer` | compound < -0.4 → empathetic prefix |
| 11 | TF-IDF Vectorization | `TfidfVectorizer(ngram_range=(1,3))` | 4000-dim feature vector |
| 12 | Duration Extraction | Regex patterns | "for 3 days", "since yesterday" |

---

## All 5 NLP Module Concepts Implemented

### Module 1 — Text Processing
| Concept | Implementation | File |
|---|---|---|
| Tokenization | `nltk.word_tokenize()` | `nlp/pipeline.py` Stage 1 |
| Text Cleaning | Lowercase, whitespace, typo correction | `data/cleaner.py` |
| Script Validation | Latin character ratio check | `nlp/linguistics.py` |

### Module 2 — Morphology & Language Models
| Concept | Implementation | File |
|---|---|---|
| Stemming | Porter Stemmer | `nlp/linguistics.py` |
| Lemmatization | WordNetLemmatizer | `nlp/pipeline.py` Stage 4 |
| POS Tagging | `nltk.pos_tag()` | `nlp/pipeline.py` Stage 2 |
| N-Gram Model | NGramModel class (bigram/trigram) | `nlp/linguistics.py` |
| TF-IDF | TfidfVectorizer(ngram_range=(1,3), max_features=4000) | `train_model.py` |

### Module 3 — Chunking, Corpora, WordNet
| Concept | Implementation | File |
|---|---|---|
| NP Chunking | RegexpParser grammar | `nlp/linguistics.py` |
| NLTK Corpora | stopwords, wordnet | `nlp/pipeline.py` |
| WordNet Synonyms | `wordnet.synsets()` | `nlp/linguistics.py` |
| WordNet Antonyms | `lemma.antonyms()` | `nlp/linguistics.py` |
| WordNet Hypernyms | `syn.hypernyms()` | `nlp/linguistics.py` |
| WordNet Hyponyms | `syn.hyponyms()` | `nlp/linguistics.py` |
| WordNet Meronyms | `syn.part_meronyms()` | `nlp/linguistics.py` |
| Word Similarity | `wup_similarity()` | `nlp/linguistics.py` |
| Bigram Detection | BIGRAM_SYMPTOMS dict (50+ pairs) | `nlp/synonyms.py` |

### Module 4 — NER, Parsing, WSD
| Concept | Implementation | File |
|---|---|---|
| Named Entity Recognition | spaCy `en_core_web_sm` | `nlp/pipeline.py` Stage 7 |
| Constituency Parsing | RegexpParser NP tree | `nlp/linguistics.py` |
| Dependency Parsing | spaCy dependency relations | `nlp/linguistics.py` |
| Word Sense Disambiguation | SYNONYM_MAP 150+ colloquial→canonical | `nlp/synonyms.py` |

### Module 5 — Coreference & Embeddings
| Concept | Implementation | File |
|---|---|---|
| Coreference Resolution | Rule-based pronoun resolution | `nlp/linguistics.py` |
| Word2Vec Embeddings | gensim Word2Vec | `nlp/linguistics.py` |
| Fuzzy String Matching | rapidfuzz ratio ≥ 80% threshold | `nlp/pipeline.py` Stage 9 |
| Sentiment Analysis | VADER SentimentIntensityAnalyzer | `nlp/pipeline.py` Stage 10 |

---

## Deep Learning Model

### Architecture: Dense-MLP (PyTorch)

```
Input Layer:    4000 TF-IDF features (ngram_range=(1,3))
                        ↓
Hidden Layer 1: Dense(512) + BatchNorm + ReLU + Dropout(0.4)
                        ↓
Hidden Layer 2: Dense(256) + BatchNorm + ReLU + Dropout(0.3)
                        ↓
Hidden Layer 3: Dense(128) + BatchNorm + ReLU + Dropout(0.3)
                        ↓
Output Layer:   Dense(110) + Softmax
                        ↓
Output: Probability distribution over 110 diseases
```

### Training Details

| Parameter | Value |
|---|---|
| Dataset | DxGPT v3 — 500,000 rows |
| Diseases | 110 classes |
| GPU | NVIDIA GTX 1650 (CUDA) |
| Optimizer | AdamW |
| Learning Rate | 0.001 with scheduler |
| Epochs | 17 (early stopping, patience=5) |
| Batch Size | 32 |
| Train/Val Split | 80/20 |
| Validation Accuracy | **98.32%** |
| F1-Score (weighted) | **98.33%** |

### Model Files (savedmodels/)

| File | Purpose |
|---|---|
| `diseasemodel.pt` | Trained PyTorch model weights |
| `tfidfvectorizer.pkl` | Fitted TF-IDF vectorizer |
| `labelencoder.pkl` | Disease label encoder |
| `dxgpt_knowledge_base.json` | ICD-10 codes, triage levels, follow-up questions, red flags |
| `classification_report.txt` | Per-class precision, recall, F1 |
| `confusion_matrix.png` | 110×110 confusion matrix heatmap |
| `training_log.csv` | Per-epoch accuracy and loss |

---

## Groq LLM Integration (Llama 3.3 70B)

The system uses Groq API (free tier) with Llama 3.3 70B for three tasks:

### Task 1: Symptom Extraction
- Converts natural language to canonical symptom names
- Example: "twisted ankle playing football, it's swollen" → `ankle_pain`, `swelling`, `painful_walking`
- Merges with NLP pipeline results for maximum coverage

### Task 2: Primary Disease Prediction
- Receives full conversation history (last 6 turns)
- Receives ML model's top-5 predictions as hints
- Returns: disease name, confidence %, reasoning, triage level, follow-up questions
- Safety rule: never suggests A&E/emergency with fewer than 3 confirmed symptoms

### Task 3: Conversational Response Generation
- Two modes:
  - **Prediction mode** (first turn or new symptoms): Full empathetic response with first aid steps, warning signs, severity advice, one follow-up question
  - **Chat mode** (answering follow-ups, no new symptoms): Short 60-word acknowledgement + one follow-up question only

---

## Intelligent Conversation Flow

### Response Mode Logic

The system tracks two session variables:
- `turn_count`: number of messages sent
- `prev_symptom_count`: symptom count before current message

**Decision rule:**
```
IF turn_count == 1 OR new_symptoms_added OR emergency:
    response_mode = "prediction"  → show full result card
ELSE:
    response_mode = "chat"        → show short conversational reply only
```

This prevents the UI from showing a new result card for every follow-up answer.

### Conversation Example

```
Turn 1 — Patient: "I have stomach pain and loose stools for 2 days"
         MedLex:  [Full result card: Gastroenteritis, Mild severity]
                  [Follow-up chips: "Do you have a fever?",
                                    "Is the pain constant or does it come and go?",
                                    "Have you eaten anything unusual recently?"]

Turn 2 — Patient clicks: "Do you have a fever?"
         MedLex:  [Short reply: "Thanks for letting me know. Is the pain
                   sharp or more of a dull ache?"]
                  [No result card — no new symptoms added]

Turn 3 — Patient: "Yes I have mild fever and the pain is sharp"
         MedLex:  [New result card — fever is a new symptom]
                  [Updated prediction with higher confidence]
```

---

## Nearby Hospital Suggestion Feature

### Overview
After disease prediction, the system conditionally suggests nearby hospitals or clinics based on severity level and disease type.

### Severity Gate

| Condition | UI Behaviour |
|---|---|
| Severity = Mild | Passive teal text-link: "Looking for a doctor? Search nearby clinics." |
| Disease in MILD_DISEASE_OVERRIDES (e.g. Gastroenteritis, Common Cold, Migraine) | Same passive button regardless of symptom weights |
| Severity = Moderate | Location prompt → searches hospitals OR clinics |
| Severity = High | Location prompt → searches hospitals with `emergency=yes` tag |
| Severity = Critical | Location prompt → searches hospitals with `emergency=yes` tag |

### Location Input Methods
1. **Text input**: Patient types city/address → Nominatim geocoding → lat/lng
2. **GPS button**: Browser `navigator.geolocation` → lat/lng → reverse geocoded to readable name

### Hospital Search (OpenStreetMap Overpass API)
- Default radius: 10 km (auto-expands to 15 km if zero results)
- Results sorted by Haversine distance, capped at 5
- Each hospital card shows: name, readable address, distance, Google Maps directions link, phone call link (if available)
- "Change Location" button allows re-searching

### Demo Day Failsafe
If Overpass API is unavailable (rate-limited, timeout), the system automatically serves 3 hardcoded Indian hospitals:
- AIIMS New Delhi
- Tata Memorial Hospital Mumbai
- Christian Medical College Vellore

Response includes `"fallback_used": true` so UI shows a subtle notice.

### New Files for This Feature

| File | Purpose |
|---|---|
| `hospital/__init__.py` | Public module interface |
| `hospital/resolver.py` | Nominatim geocoding + reverse geocoding |
| `hospital/finder.py` | Overpass query builder, Haversine distance, fallback |
| `routes/hospitals.py` | Flask Blueprint: POST /hospitals/nearby, GET /hospitals/geocode |
| `data/hospitals_fallback.json` | 3 hardcoded fallback hospitals |

---

## UI Features

### Chat Interface
- Chat-style conversation: user messages as right-aligned blue bubbles, AI responses as left-aligned white cards
- Result card contains: disease name, confidence bar, severity badge (💚 Mild / 💛 Moderate / ⚠️ High / 🚨 Critical), description, precautions grid, detected symptom chips, alternatives, triage recommendation, ICD-10 code, duration
- Follow-up questions appear as a **separate AI message** with clickable chip buttons — tapping a chip auto-sends it
- Full conversation history preserved when switching between tabs

### Navigation Tabs (Single Page — No Navigation Away)
- **Symptom Checker**: Main chat interface
- **Health Library**: All 110 diseases with descriptions, searchable by name or symptom keyword
- **Emergency**: Inline emergency contacts (102/108/100) + 6 first aid cards (Heart Attack, Stroke, Choking, Bleeding, Seizure, High Fever)
- **About**: Project information

### Voice Input
- Web Speech API (browser-native, no server audio processing)
- Language: en-IN (Indian English) with en-US fallback
- Visual "Listening…" indicator
- Auto-submits on recognition result
- Graceful degradation: hides mic button if API unsupported

### PDF Report
- Client-side generation using jsPDF
- Includes: disease, confidence, severity, symptoms, precautions, disclaimer

### Accessibility
- ARIA labels on all interactive elements
- Keyboard navigation throughout
- Minimum 4.5:1 color contrast ratio
- Hindi locale support via static translation dictionary

---

## Datasets Used

| File | Rows | Purpose |
|---|---|---|
| `dxgpt_v3_500k.csv` | 500,000 | Primary training: natural language symptoms + 110 diseases |
| `nhs_medical_training_data_200k.csv` | 200,000 | Voice transcript training data |
| `symptom_Description.csv` | 110 | Disease descriptions for result cards |
| `symptom_precaution_fixed.csv` | 110 | Clinical precautions per disease |
| `Symptom-severity_fixed.csv` | 327 | Symptom severity weights (1–7 scale) |
| `dataset.csv` | ~4,920 | Structured symptom-disease pairs (41 diseases) |

---

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| POST | `/predict` | Text symptom input → full prediction JSON |
| POST | `/voice` | Voice transcript → same pipeline as /predict |
| GET | `/symptoms` | All canonical symptom names (for autocomplete) |
| GET | `/diseases` | All disease names + descriptions |
| GET | `/health` | System status, model loaded flag, uptime |
| GET | `/model-info` | Model architecture, accuracy, parameters |
| POST | `/nlp-analysis` | Full linguistic analysis of input text |
| POST | `/session/reset` | Clear conversation and session |
| POST | `/hospitals/nearby` | Find hospitals/clinics near a location |
| GET | `/hospitals/geocode` | Convert location string to coordinates |

### /predict Response Schema

```json
{
  "disease": "Malaria",
  "confidence": 87.3,
  "source": "Groq+ML",
  "severity_level": "High",
  "severity_score": 4.8,
  "severity_emoji": "⚠️",
  "description": "An infectious disease caused by...",
  "precautions": ["drink papaya leaf juice", "avoid fatty spicy food", ...],
  "confirmed_symptoms": [{"symptom": "high_fever", "weight": 7, "match_type": "exact"}],
  "negated_symptoms": [],
  "alternatives": [{"disease": "Dengue", "confidence": 62.1}],
  "emergency": false,
  "emergency_contacts": [],
  "llm_response": "I understand you're feeling unwell...",
  "followup_questions": ["Do you have chills?", "Any recent travel?"],
  "triage_recommendation": "See GP",
  "icd10": "B54",
  "body_system": "Infectious",
  "red_flags": ["Severe headache", "Difficulty breathing"],
  "symptom_duration": "for 3 days",
  "session_symptom_count": 3,
  "response_mode": "prediction",
  "sequence_insight": ""
}
```

---

## Project File Structure

```
D:\MINI NEW\
├── app.py                         Flask entry point, blueprint registration
├── config.py                      All constants (emergency keywords, severity thresholds,
│                                  hospital search params, mild disease overrides)
├── train_model.py                 PyTorch GPU training pipeline
├── requirements.txt               All Python dependencies (including requests)
├── .env                           GROQ_API_KEY
│
├── data/
│   ├── cleaner.py                 Dataset cleaning (typos, normalization, deduplication)
│   ├── loader.py                  KnowledgeBase class (loads all CSVs)
│   ├── model_loader.py            PyTorch model + DxGPT knowledge base loader
│   └── hospitals_fallback.json   3 hardcoded fallback hospitals
│
├── nlp/
│   ├── pipeline.py                12-stage NLP pipeline (NLPPipeline class)
│   ├── synonyms.py                150+ synonym map + 50+ bigram symptom map
│   ├── groq_engine.py             Groq LLM: symptom extraction, prediction, response
│   ├── linguistics.py             All NLP module concepts (WordNet, Word2Vec, etc.)
│   └── bilstm_session.py          BiLSTM sequence analysis for dangerous progressions
│
├── predictor/
│   ├── engine.py                  3-layer disease predictor (ML + overlap + safety gate)
│   ├── severity.py                Severity classification (Mild/Moderate/High/Critical)
│   └── triage.py                  Emergency keyword detection (40+ red-flag phrases)
│
├── session/
│   └── manager.py                 Multi-turn conversation: symptom accumulation,
│                                  turn counting, prev_symptom_count tracking
│
├── utils/
│   └── formatter.py               JSON response builder
│
├── routes/
│   ├── predict.py                 POST /predict, POST /voice, POST /session/reset
│   │                              (includes response_mode logic)
│   ├── info.py                    GET /symptoms, /diseases, /health, /model-info, /nlp-analysis
│   ├── pages.py                   GET / (index), /library, /emergency
│   └── hospitals.py               POST /hospitals/nearby, GET /hospitals/geocode
│
├── hospital/
│   ├── __init__.py                Public interface
│   ├── resolver.py                Location_Resolver (Nominatim + reverse geocoding)
│   └── finder.py                  Hospital_Finder (Overpass API, Haversine, fallback)
│
├── templates/
│   ├── index.html                 Main SPA: chat UI + inline Health Library +
│   │                              inline Emergency Guide + About section
│   ├── library.html               Standalone health library page
│   └── emergency.html             Standalone emergency guide page
│
├── static/
│   ├── css/main.css               Global styles, responsive layout, color palette
│   ├── css/chat.css               Chat bubbles, result cards, severity badges,
│   │                              emergency banner, hospital panel
│   ├── css/components.css         Autocomplete, library grid, wellness tips
│   ├── js/voice.js                Web Speech API integration
│   ├── js/chat.js                 Chat UI, result rendering, follow-up chips,
│   │                              hospital suggestion UI, tab switching
│   ├── js/autocomplete.js         Symptom autocomplete dropdown
│   ├── js/pdf.js                  PDF report generation (jsPDF)
│   └── js/i18n.js                 Hindi locale support
│
└── savedmodels/
    ├── diseasemodel.pt            Trained PyTorch model (98.32% accuracy)
    ├── tfidfvectorizer.pkl        Fitted TF-IDF vectorizer
    ├── labelencoder.pkl           Disease label encoder
    ├── dxgpt_knowledge_base.json  ICD-10, triage, follow-ups, red flags per disease
    ├── classification_report.txt  Per-class precision, recall, F1
    ├── confusion_matrix.png       110×110 confusion matrix heatmap
    └── training_log.csv           Per-epoch accuracy and loss curves
```

---

## Key Technical Innovations

### 1. Hybrid Prediction Architecture
The system uses a two-layer prediction approach:
- **Layer 1 (ML)**: PyTorch Dense-MLP gives top-5 disease probabilities from TF-IDF features
- **Layer 2 (LLM)**: Groq Llama 3.3 70B uses ML hints + full conversation history to make the final prediction

This combines the speed and accuracy of ML with the contextual understanding of LLMs.

### 2. Smart Conversation Mode
The `response_mode` field controls whether a full result card or a short chat reply is shown:
- Prevents prediction fatigue (showing a new card for every follow-up answer)
- Only shows a new card when genuinely new symptoms are detected
- Session tracks `prev_symptom_count` before each accumulation for accurate comparison

### 3. Severity-Aware Hospital Routing
The Overpass API query changes based on severity:
- Critical/High: `amenity=hospital AND emergency=yes` (only hospitals with ERs)
- Moderate: `amenity=hospital OR amenity=clinic`
- Mild (passive): `amenity=clinic OR amenity=doctors OR amenity=pharmacy`

### 4. Disease-Level Severity Override
22 self-limiting diseases (Gastroenteritis, Common Cold, Migraine, etc.) are in `MILD_DISEASE_OVERRIDES`. Even if their symptom weights score as High, the hospital prompt is suppressed — only the passive clinic button shows.

### 5. Demo Day Failsafe
If Overpass API fails during the presentation, the system silently falls back to 3 hardcoded Indian hospitals. The UI renders identically to a live result, with only a subtle notice.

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

# 5. Set GROQ_API_KEY in .env file
# GROQ_API_KEY=your_key_here

# 6. Train the model (or use pre-trained from savedmodels/)
python train_model.py

# 7. Start the app
python app.py

# 8. Open in Chrome or Edge (required for voice input)
# http://localhost:5000
```

---

## Sample Test Inputs for Demonstration

### Shows Emergency Banner + Hospital Prompt
```
"I have severe chest pain going to my left arm and I am sweating a lot"
```

### Shows Full Result Card + Hospital Prompt (High Severity)
```
"I have high fever, chills, sweating and headache for 3 days"
```

### Shows Full Result Card + Passive Clinic Button (Mild Override)
```
"I have stomach pain and loose stools for 2 days"
```

### Shows Conversational Follow-up (No New Card)
After the above, click any follow-up chip — the system replies conversationally without showing a new result card.

### Shows Voice Input
Click the 🎤 Speak button and say: "I have fever and body aches since yesterday"

---

## Disclaimer

This tool provides general health guidance only. Always consult a qualified doctor for medical decisions. MedLex is built for educational purposes as part of a university NLP project.
