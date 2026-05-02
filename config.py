"""
MedLex — Application-level configuration constants.
"""

# ── Input validation ──────────────────────────────────────────────────────────
MAX_INPUT_CHARS = 2000

# ── Session ───────────────────────────────────────────────────────────────────
SESSION_TTL = 1800  # 30 minutes in seconds

# ── NLP / matching ────────────────────────────────────────────────────────────
FUZZY_THRESHOLD = 80          # minimum rapidfuzz ratio for symptom matching
DEFAULT_SEVERITY_WEIGHT = 3   # assigned when symptom missing from severity CSV

# ── High-risk diseases (require ≥ 3 confirmed symptoms + overlap ≥ 2) ─────────
HIGH_RISK_DISEASES = [
    "AIDS",
    "Heart attack",
    "Diabetes",
    "Hypertension",
    "Tuberculosis",
    "Hepatitis A",
    "Hepatitis B",
    "Hepatitis C",
    "Hepatitis D",
    "Hepatitis E",
    "Alcoholic hepatitis",
    "Chronic cholestasis",
    "Paralysis (brain hemorrhage)",
    "Jaundice",
]

# ── Negation cues (used in 40-char window scan before a symptom) ──────────────
NEGATION_CUES = {
    "no",
    "not",
    "without",
    "never",
    "don't",
    "doesn't",
    "don't have",
    "doesn't have",
    "absent",
    "deny",
    "denies",
    "free from",
    "ruled out",
    "nor",
}

# ── Emergency red-flag keywords (triage runs before any ML inference) ─────────
EMERGENCY_KEYWORDS = {
    "chest pain",
    "heart attack",
    "can't breathe",
    "cannot breathe",
    "difficulty breathing",
    "trouble breathing",
    "shortness of breath severe",
    "stroke",
    "unconscious",
    "not breathing",
    "stopped breathing",
    "severe bleeding",
    "bleeding heavily",
    "bleeding profusely",
    "collapsed",
    "seizure",
    "convulsion",
    "fainted",
    "lost consciousness",
    "loss of consciousness",
    "paralysis",
    "paralysed",
    "paralyzed",
    "sudden numbness",
    "slurred speech",
    "coma",
    "choking",
    "overdose",
    "suicidal",
    "heart rate very fast",
    "pulse very fast",
    "extremely fast heart",
    "crushing pain chest",
    "severe chest pressure",
    "arm pain with chest",
    "jaw pain with chest",
    "sudden vision loss",
    "sudden severe headache",
    "unresponsive",
    "not waking up",
    "anaphylaxis",
    "allergic reaction severe",
    "drowning",
    "electric shock",
}

# ── Hospital suggestion ───────────────────────────────────────────────────────
HOSPITAL_SEARCH_RADIUS_KM = 10
HOSPITAL_SEARCH_RADIUS_WIDE_KM = 15
HOSPITAL_MAX_RESULTS = 5
HOSPITAL_GEOCODE_TIMEOUT_S = 5
HOSPITAL_OVERPASS_TIMEOUT_S = 15
HOSPITAL_FALLBACK_ENABLED = True
HOSPITAL_DATA_SOURCE = "live"

# Diseases that are self-limiting / manageable at home — override severity gate
# to "Mild" regardless of symptom weight scores, so no hospital prompt is shown.
MILD_DISEASE_OVERRIDES = {
    "Gastroenteritis",
    "Common Cold",
    "Influenza",
    "Allergy",
    "Drug Reaction",
    "Chicken pox",
    "Impetigo",
    "Acne",
    "Psoriasis",
    "Fungal infection",
    "Dimorphic Hemorrhoids (Piles)",
    "Cervical spondylosis",
    "Hypoglycemia",
    "Migraine",
    "Osteoarthritis",
    "Arthritis",
    "Vertigo",
    "Hypothyroidism",
    "Hyperthyroidism",
    "GERD",
    "Peptic ulcer disease",
    "Urinary tract infection",
}
