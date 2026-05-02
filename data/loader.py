"""
data/loader.py — Knowledge Base Loader for MedLex.

Task 3.1:
  - KnowledgeBase class loads all four CSVs at startup
  - Exposes: symptom_weights, disease_symptoms, disease_descriptions,
             disease_precautions, canonical_symptoms, synonym_map
  - Cached in Flask app.config['KB']
"""

import os
import logging

import pandas as pd

logger = logging.getLogger(__name__)

# ── Paths (relative to workspace root) ───────────────────────────────────────
_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)

SEVERITY_PATH    = os.path.join(_ROOT, "Symptom-severity_fixed.csv")
DATASET_PATH     = os.path.join(_ROOT, "nlp_disease_dataset.csv")
DESCRIPTION_PATH = os.path.join(_ROOT, "symptom_Description.csv")
PRECAUTION_PATH  = os.path.join(_ROOT, "symptom_precaution_fixed.csv")


class KnowledgeBase:
    """
    Loads and exposes all static medical knowledge used by the prediction pipeline.

    Attributes:
        symptom_weights   : dict[str, int]           — symptom_name → severity weight
        disease_symptoms  : dict[str, set[str]]      — disease_name → set of symptom names
        disease_descriptions : dict[str, str]        — disease_name → description string
        disease_precautions  : dict[str, list[str]]  — disease_name → list of precaution strings
        canonical_symptoms   : list[str]             — sorted list of all unique symptom names
        synonym_map          : dict[str, str]        — colloquial → canonical (from nlp/synonyms.py)
    """

    def __init__(self) -> None:
        # Run cleaner if the cleaned dataset is missing
        if not os.path.exists(DATASET_PATH):
            logger.info("nlp_disease_dataset.csv not found — running data cleaner.")
            try:
                from data.cleaner import clean_all
                clean_all()
            except Exception as exc:
                logger.error("Data cleaner failed: %s", exc)

        self.symptom_weights: dict[str, int] = self._load_symptom_weights()
        self.disease_symptoms: dict[str, set] = self._load_disease_symptoms()
        self.disease_descriptions: dict[str, str] = self._load_disease_descriptions()
        self.disease_precautions: dict[str, list] = self._load_disease_precautions()
        self.canonical_symptoms: list[str] = sorted(self.symptom_weights.keys())
        self.synonym_map: dict[str, str] = self._load_synonym_map()

        logger.info(
            "KnowledgeBase ready — %d symptoms, %d diseases.",
            len(self.canonical_symptoms),
            len(self.disease_symptoms),
        )

    # ── Loaders ──────────────────────────────────────────────────────────────

    def _load_symptom_weights(self) -> dict:
        """Load Symptom-severity_fixed.csv → {symptom: weight}."""
        try:
            df = pd.read_csv(SEVERITY_PATH)
            df.columns = df.columns.str.strip()
            df["Symptom"] = df["Symptom"].str.strip().str.lower().str.replace(" ", "_")
            # Keep max weight per symptom (deduplication)
            df = df.groupby("Symptom", as_index=False)["weight"].max()
            return dict(zip(df["Symptom"], df["weight"].astype(int)))
        except Exception as exc:
            logger.error("Failed to load symptom weights from %s: %s", SEVERITY_PATH, exc)
            return {}

    def _load_disease_symptoms(self) -> dict:
        """Load nlp_disease_dataset.csv → {disease: set_of_symptoms}."""
        try:
            df = pd.read_csv(DATASET_PATH)
            df.columns = df.columns.str.strip()
            df["Disease"] = df["Disease"].str.strip()

            symptom_cols = [c for c in df.columns if c.startswith("Symptom_")]
            result: dict[str, set] = {}
            for _, row in df.iterrows():
                disease = row["Disease"]
                symptoms: set[str] = set()
                for col in symptom_cols:
                    val = row[col]
                    if isinstance(val, str) and val.strip():
                        symptoms.add(val.strip().lower().replace(" ", "_"))
                if disease not in result:
                    result[disease] = symptoms
                else:
                    result[disease] |= symptoms
            return result
        except Exception as exc:
            logger.error("Failed to load disease symptoms from %s: %s", DATASET_PATH, exc)
            return {}

    def _load_disease_descriptions(self) -> dict:
        """Load symptom_Description.csv → {disease: description}."""
        try:
            df = pd.read_csv(DESCRIPTION_PATH)
            df.columns = df.columns.str.strip()
            df["Disease"] = df["Disease"].str.strip()
            return dict(zip(df["Disease"], df["Description"].fillna("").str.strip()))
        except Exception as exc:
            logger.error("Failed to load disease descriptions from %s: %s", DESCRIPTION_PATH, exc)
            return {}

    def _load_disease_precautions(self) -> dict:
        """Load symptom_precaution_fixed.csv → {disease: [precaution, ...]}."""
        try:
            df = pd.read_csv(PRECAUTION_PATH)
            df.columns = df.columns.str.strip()
            df["Disease"] = df["Disease"].str.strip()

            prec_cols = [c for c in df.columns if c.startswith("Precaution_")]
            result: dict[str, list] = {}
            for _, row in df.iterrows():
                disease = row["Disease"]
                precs = [
                    str(row[col]).strip()
                    for col in prec_cols
                    if isinstance(row[col], str) and str(row[col]).strip()
                ]
                result[disease] = precs
            return result
        except Exception as exc:
            logger.error("Failed to load disease precautions from %s: %s", PRECAUTION_PATH, exc)
            return {}

    def _load_synonym_map(self) -> dict:
        """Import SYNONYM_MAP from nlp/synonyms.py (Task 4). Falls back to empty dict."""
        try:
            from nlp.synonyms import SYNONYM_MAP  # type: ignore
            return SYNONYM_MAP
        except ImportError:
            logger.debug("nlp/synonyms.py not yet available — synonym_map is empty.")
            return {}
        except Exception as exc:
            logger.warning("Could not load synonym map: %s", exc)
            return {}
