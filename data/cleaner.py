"""
data/cleaner.py — Data cleaning pipeline for MedLex.

Tasks 2.1 and 2.2:
  - clean_dataset()    : strip/normalize symptoms in dataset.csv → nlp_disease_dataset.csv
  - clean_severity()   : deduplicate Symptom-severity_fixed.csv (keep max weight)
  - clean_descriptions(): augment symptom_Description.csv with placeholders for missing diseases
  - clean_precautions(): augment symptom_precaution_fixed.csv with defaults for missing diseases
  - clean_all()        : run all four steps and return a summary dict
"""

import os
import pandas as pd

# ── Paths (relative to workspace root) ───────────────────────────────────────
_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)

DATASET_PATH      = os.path.join(_ROOT, "dataset.csv")
SEVERITY_PATH     = os.path.join(_ROOT, "Symptom-severity_fixed.csv")
DESCRIPTION_PATH  = os.path.join(_ROOT, "symptom_Description.csv")
PRECAUTION_PATH   = os.path.join(_ROOT, "symptom_precaution_fixed.csv")
OUTPUT_PATH       = os.path.join(_ROOT, "nlp_disease_dataset.csv")

DEFAULT_SEVERITY_WEIGHT = 3

# Known typos: raw (stripped+lowercased) value → canonical value
# Includes both the space-containing form and the double-underscore post-normalization form
KNOWN_TYPOS = {
    "dischromic _patches": "dischromic_patches",   # raw form with space
    "dischromic__patches": "dischromic_patches",   # post space→underscore form
    "spotting_ urination": "spotting_urination",   # raw form with space
    "spotting__urination": "spotting_urination",   # post space→underscore form
}

# Placeholder descriptions for diseases that may be missing from symptom_Description.csv
PLACEHOLDER_DESCRIPTIONS = {
    "Dimorphic Hemmorhoids(Piles)": (
        "Hemorrhoids (piles) are swollen veins in the lower rectum and anus. "
        "They can cause discomfort, bleeding, and itching. Treatment ranges from "
        "dietary changes to surgical procedures."
    ),
    "Osteoarthritis": (
        "Osteoarthritis is a degenerative joint disease characterized by the breakdown "
        "of cartilage. It causes pain, stiffness, and reduced range of motion, most "
        "commonly affecting the knees, hips, and hands."
    ),
    "(vertigo) Paroxysmal Positional Vertigo": (
        "Benign paroxysmal positional vertigo (BPPV) causes brief episodes of dizziness "
        "triggered by changes in head position. It results from displaced calcium crystals "
        "in the inner ear and is usually treatable with repositioning maneuvers."
    ),
    "Hypoglycemia": (
        "Hypoglycemia is a condition where blood sugar (glucose) drops below normal levels. "
        "Symptoms include shakiness, sweating, confusion, and in severe cases, loss of "
        "consciousness. It is commonly associated with diabetes treatment."
    ),
    "Impetigo": (
        "Impetigo is a highly contagious bacterial skin infection that mainly affects "
        "infants and young children. It appears as red sores that rupture and form "
        "honey-colored crusts, typically around the nose and mouth."
    ),
    "Varicose Veins": (
        "Varicose veins are enlarged, twisted veins that commonly appear in the legs. "
        "They result from weakened or damaged vein valves and may cause aching, swelling, "
        "and skin changes. Treatment includes compression stockings and medical procedures."
    ),
    "Hyperthyroidism": (
        "Hyperthyroidism occurs when the thyroid gland produces excessive thyroid hormone, "
        "accelerating the body's metabolism. Symptoms include weight loss, rapid heartbeat, "
        "anxiety, and heat intolerance."
    ),
    "Urinary Tract Infection": (
        "A urinary tract infection (UTI) is a bacterial infection affecting any part of the "
        "urinary system. Symptoms include a burning sensation during urination, frequent urge "
        "to urinate, and cloudy or strong-smelling urine."
    ),
    "Psoriasis": (
        "Psoriasis is a chronic autoimmune skin condition that causes rapid skin cell buildup, "
        "resulting in scaling, redness, and inflammation. It can affect any part of the body "
        "and may be associated with psoriatic arthritis."
    ),
    "Acne": (
        "Acne is a skin condition that occurs when hair follicles become clogged with oil and "
        "dead skin cells. It causes whiteheads, blackheads, and pimples, most commonly on the "
        "face, forehead, chest, and upper back."
    ),
    "Hypothyroidism": (
        "Hypothyroidism is a condition where the thyroid gland does not produce enough thyroid "
        "hormone. Symptoms include fatigue, weight gain, cold intolerance, and depression. "
        "It is managed with thyroid hormone replacement therapy."
    ),
    "COVID-19": (
        "COVID-19 is an infectious respiratory disease caused by the SARS-CoV-2 coronavirus. "
        "Symptoms range from mild (fever, cough, fatigue) to severe (pneumonia, organ failure). "
        "Vaccination and antiviral treatments are available."
    ),
    "Heart Attack": (
        "A heart attack (myocardial infarction) occurs when blood flow to part of the heart "
        "muscle is blocked, causing tissue damage. Symptoms include chest pain, shortness of "
        "breath, and pain radiating to the arm or jaw. It is a medical emergency."
    ),
    "Pneumonia": (
        "Pneumonia is an infection that inflames the air sacs in one or both lungs. The air "
        "sacs may fill with fluid or pus, causing cough, fever, chills, and difficulty "
        "breathing. It can be caused by bacteria, viruses, or fungi."
    ),
    "Arthritis": (
        "Arthritis refers to inflammation of one or more joints, causing pain and stiffness. "
        "The most common types are osteoarthritis and rheumatoid arthritis. It can affect "
        "people of all ages and is managed with medication and physical therapy."
    ),
}

# Default precautions for diseases missing from symptom_precaution_fixed.csv
PLACEHOLDER_PRECAUTIONS = {
    "Osteoarthritis": [
        "take prescribed pain relief medication",
        "engage in low-impact exercise like swimming or walking",
        "maintain a healthy weight to reduce joint stress",
        "consult an orthopedic specialist",
    ],
    "(vertigo) Paroxysmal Positional Vertigo": [
        "perform Epley maneuver as directed by a doctor",
        "avoid sudden head movements",
        "sit or lie down immediately when dizziness occurs",
        "consult an ENT specialist",
    ],
    "Hypoglycemia": [
        "consume fast-acting sugar (juice, glucose tablets) immediately",
        "monitor blood sugar levels regularly",
        "carry emergency glucose at all times",
        "consult your doctor to adjust medication dosage",
    ],
    "Impetigo": [
        "keep the affected area clean and dry",
        "apply prescribed antibiotic ointment",
        "avoid touching or scratching the sores",
        "consult a dermatologist",
    ],
    "Varicose Veins": [
        "elevate legs when resting",
        "wear compression stockings",
        "exercise regularly to improve circulation",
        "avoid prolonged standing or sitting",
    ],
    "Hyperthyroidism": [
        "take prescribed antithyroid medication",
        "avoid iodine-rich foods",
        "get regular thyroid function tests",
        "consult an endocrinologist",
    ],
    "Urinary Tract Infection": [
        "drink plenty of water to flush bacteria",
        "complete the full course of prescribed antibiotics",
        "avoid holding urine for long periods",
        "consult a doctor for recurrent infections",
    ],
    "Psoriasis": [
        "keep skin moisturized with fragrance-free creams",
        "avoid known triggers such as stress and smoking",
        "use prescribed topical corticosteroids",
        "consult a dermatologist for phototherapy options",
    ],
    "Acne": [
        "wash face twice daily with gentle cleanser",
        "avoid touching or picking at pimples",
        "use non-comedogenic skincare products",
        "consult a dermatologist for persistent acne",
    ],
    "Hypothyroidism": [
        "take levothyroxine as prescribed daily",
        "get regular TSH blood tests",
        "eat a balanced diet rich in selenium and zinc",
        "consult an endocrinologist for dose adjustments",
    ],
    "COVID-19": [
        "isolate yourself to prevent spreading the virus",
        "rest and stay well hydrated",
        "monitor oxygen levels and seek emergency care if below 94%",
        "consult a doctor for antiviral treatment options",
    ],
    "Heart Attack": [
        "call emergency services (102/108) immediately",
        "chew aspirin if not allergic and not contraindicated",
        "rest and avoid any physical exertion",
        "follow up with a cardiologist after stabilization",
    ],
    "Pneumonia": [
        "complete the full course of prescribed antibiotics or antivirals",
        "rest and drink plenty of fluids",
        "use a humidifier to ease breathing",
        "seek emergency care if breathing becomes severely difficult",
    ],
    "Arthritis": [
        "take prescribed anti-inflammatory medication",
        "apply hot or cold packs to affected joints",
        "engage in gentle range-of-motion exercises",
        "consult a rheumatologist for long-term management",
    ],
}


def _normalize_symptom(value: str) -> str:
    """Strip whitespace, lowercase, replace spaces with underscores, fix known typos."""
    if not isinstance(value, str):
        return value
    # Check for known typos on the raw stripped+lowercased value BEFORE space→underscore
    stripped_lower = value.strip().lower()
    if stripped_lower in KNOWN_TYPOS:
        return KNOWN_TYPOS[stripped_lower]
    # Standard normalization: replace spaces with underscores
    val = stripped_lower.replace(" ", "_")
    # Also check post-normalization (handles double-underscore variants)
    val = KNOWN_TYPOS.get(val, val)
    return val


def _normalize_disease(value: str) -> str:
    """Strip trailing/leading whitespace and normalize casing for disease names."""
    if not isinstance(value, str):
        return value
    return value.strip()


# ── Task 2.1 ─────────────────────────────────────────────────────────────────

def clean_dataset() -> dict:
    """
    Clean dataset.csv:
      - Strip whitespace from all symptom columns
      - Normalize symptom names (lowercase + underscores)
      - Correct known typos
      - Normalize disease name casing and trailing spaces
      - Write output to nlp_disease_dataset.csv

    Returns a summary dict with counts of changes made.
    """
    df = pd.read_csv(DATASET_PATH)

    symptom_cols = [c for c in df.columns if c.startswith("Symptom_")]
    disease_col = "Disease"

    typos_fixed = 0
    whitespace_fixed = 0

    # Normalize disease names
    df[disease_col] = df[disease_col].apply(_normalize_disease)

    # Normalize symptom columns
    for col in symptom_cols:
        for idx, val in df[col].items():
            if not isinstance(val, str):
                continue
            stripped = val.strip()
            if stripped != val:
                whitespace_fixed += 1
            # Check if a typo will be corrected
            stripped_lower = stripped.lower()
            if stripped_lower in KNOWN_TYPOS or stripped_lower.replace(" ", "_") in KNOWN_TYPOS:
                typos_fixed += 1
            normalized = _normalize_symptom(val)
            df.at[idx, col] = normalized if normalized else None

    df.to_csv(OUTPUT_PATH, index=False)

    summary = {
        "rows": len(df),
        "symptom_columns": len(symptom_cols),
        "whitespace_stripped": whitespace_fixed,
        "typos_fixed": typos_fixed,
        "output_file": OUTPUT_PATH,
    }
    print(f"[clean_dataset] {len(df)} rows processed.")
    print(f"  Whitespace instances stripped : {whitespace_fixed}")
    print(f"  Typos corrected               : {typos_fixed}")
    print(f"  Output written to             : {OUTPUT_PATH}")
    return summary


# ── Task 2.2 ─────────────────────────────────────────────────────────────────

def clean_severity() -> dict:
    """
    Deduplicate Symptom-severity_fixed.csv by retaining the max weight per symptom.
    Validate every symptom in nlp_disease_dataset.csv has a severity entry;
    assign DEFAULT_SEVERITY_WEIGHT (3) if missing.

    Returns a summary dict.
    """
    sev_df = pd.read_csv(SEVERITY_PATH)
    sev_df.columns = sev_df.columns.str.strip()
    sev_df["Symptom"] = sev_df["Symptom"].str.strip().str.lower().str.replace(" ", "_")

    before_count = len(sev_df)
    # Deduplicate: keep max weight per symptom
    sev_df = sev_df.groupby("Symptom", as_index=False)["weight"].max()
    duplicates_removed = before_count - len(sev_df)

    # Load cleaned dataset to find all unique symptoms
    if not os.path.exists(OUTPUT_PATH):
        clean_dataset()
    ds_df = pd.read_csv(OUTPUT_PATH)
    symptom_cols = [c for c in ds_df.columns if c.startswith("Symptom_")]

    all_symptoms = set()
    for col in symptom_cols:
        vals = ds_df[col].dropna().astype(str).str.strip().str.lower().str.replace(" ", "_")
        all_symptoms.update(vals[vals != ""].tolist())

    known_symptoms = set(sev_df["Symptom"].tolist())
    missing = all_symptoms - known_symptoms

    gaps_filled = 0
    if missing:
        new_rows = pd.DataFrame({
            "Symptom": sorted(missing),
            "weight": DEFAULT_SEVERITY_WEIGHT,
        })
        sev_df = pd.concat([sev_df, new_rows], ignore_index=True)
        gaps_filled = len(missing)

    sev_df.to_csv(SEVERITY_PATH, index=False)

    summary = {
        "duplicates_removed": duplicates_removed,
        "gaps_filled": gaps_filled,
        "total_symptoms": len(sev_df),
        "missing_symptoms": sorted(missing),
    }
    print(f"[clean_severity] Duplicates removed: {duplicates_removed}")
    print(f"  Severity gaps filled (default={DEFAULT_SEVERITY_WEIGHT}): {gaps_filled}")
    if missing:
        print(f"  Missing symptoms assigned default weight: {sorted(missing)}")
    print(f"  Total severity entries: {len(sev_df)}")
    return summary


def clean_descriptions() -> dict:
    """
    Augment symptom_Description.csv with placeholder descriptions for any
    diseases present in nlp_disease_dataset.csv but missing from the description file.

    Returns a summary dict.
    """
    desc_df = pd.read_csv(DESCRIPTION_PATH)
    desc_df.columns = desc_df.columns.str.strip()
    desc_df["Disease"] = desc_df["Disease"].str.strip()

    if not os.path.exists(OUTPUT_PATH):
        clean_dataset()
    ds_df = pd.read_csv(OUTPUT_PATH)
    all_diseases = set(ds_df["Disease"].str.strip().unique())
    known_diseases = set(desc_df["Disease"].tolist())
    missing = all_diseases - known_diseases

    added = 0
    for disease in sorted(missing):
        placeholder = PLACEHOLDER_DESCRIPTIONS.get(
            disease,
            f"{disease} is a medical condition. Please consult a qualified healthcare "
            f"professional for accurate diagnosis and treatment information."
        )
        new_row = pd.DataFrame({"Disease": [disease], "Description": [placeholder]})
        desc_df = pd.concat([desc_df, new_row], ignore_index=True)
        added += 1

    desc_df.to_csv(DESCRIPTION_PATH, index=False)

    summary = {
        "descriptions_added": added,
        "missing_diseases": sorted(missing),
        "total_diseases": len(desc_df),
    }
    print(f"[clean_descriptions] Placeholder descriptions added: {added}")
    if missing:
        print(f"  Diseases augmented: {sorted(missing)}")
    print(f"  Total disease descriptions: {len(desc_df)}")
    return summary


def clean_precautions() -> dict:
    """
    Augment symptom_precaution_fixed.csv with at least 2 precautions for any
    diseases present in nlp_disease_dataset.csv but missing from the precaution file.

    Returns a summary dict.
    """
    prec_df = pd.read_csv(PRECAUTION_PATH)
    prec_df.columns = prec_df.columns.str.strip()
    prec_df["Disease"] = prec_df["Disease"].str.strip()

    if not os.path.exists(OUTPUT_PATH):
        clean_dataset()
    ds_df = pd.read_csv(OUTPUT_PATH)
    all_diseases = set(ds_df["Disease"].str.strip().unique())
    known_diseases = set(prec_df["Disease"].tolist())
    missing = all_diseases - known_diseases

    added = 0
    for disease in sorted(missing):
        precs = PLACEHOLDER_PRECAUTIONS.get(
            disease,
            [
                "consult a qualified doctor for proper diagnosis",
                "follow prescribed treatment plan",
                "maintain a healthy lifestyle",
                "seek medical attention if symptoms worsen",
            ]
        )
        # Pad to 4 columns (Precaution_1 … Precaution_4)
        while len(precs) < 4:
            precs.append(None)
        new_row = pd.DataFrame({
            "Disease": [disease],
            "Precaution_1": [precs[0]],
            "Precaution_2": [precs[1]],
            "Precaution_3": [precs[2]],
            "Precaution_4": [precs[3]],
        })
        prec_df = pd.concat([prec_df, new_row], ignore_index=True)
        added += 1

    prec_df.to_csv(PRECAUTION_PATH, index=False)

    summary = {
        "precautions_added": added,
        "missing_diseases": sorted(missing),
        "total_diseases": len(prec_df),
    }
    print(f"[clean_precautions] Precaution entries added: {added}")
    if missing:
        print(f"  Diseases augmented: {sorted(missing)}")
    print(f"  Total precaution entries: {len(prec_df)}")
    return summary


# ── Orchestrator ──────────────────────────────────────────────────────────────

def clean_all() -> dict:
    """
    Run the full data cleaning pipeline in order:
      1. clean_dataset()     — normalize dataset.csv → nlp_disease_dataset.csv
      2. clean_severity()    — deduplicate & gap-fill severity weights
      3. clean_descriptions()— augment disease descriptions
      4. clean_precautions() — augment disease precautions

    Returns a combined summary dict.
    """
    print("=" * 60)
    print("MedLex — Data Cleaning Pipeline")
    print("=" * 60)

    summary = {}
    summary["dataset"]      = clean_dataset()
    summary["severity"]     = clean_severity()
    summary["descriptions"] = clean_descriptions()
    summary["precautions"]  = clean_precautions()

    print("=" * 60)
    print("Pipeline complete.")
    print(f"  Rows in cleaned dataset  : {summary['dataset']['rows']}")
    print(f"  Typos corrected          : {summary['dataset']['typos_fixed']}")
    print(f"  Severity duplicates removed: {summary['severity']['duplicates_removed']}")
    print(f"  Severity gaps filled     : {summary['severity']['gaps_filled']}")
    print(f"  Description entries added: {summary['descriptions']['descriptions_added']}")
    print(f"  Precaution entries added : {summary['precautions']['precautions_added']}")
    print("=" * 60)
    return summary


if __name__ == "__main__":
    clean_all()
