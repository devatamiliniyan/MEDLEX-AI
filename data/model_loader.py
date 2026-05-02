"""
data/model_loader.py — ML Model Loader for MedLex (PyTorch).
"""

import os
import json
import logging
import pickle
import numpy as np

logger = logging.getLogger(__name__)

_HERE       = os.path.dirname(os.path.abspath(__file__))
_ROOT       = os.path.dirname(_HERE)
_MODELS_DIR = os.path.join(_ROOT, "savedmodels")

MODEL_PT_PATH  = os.path.join(_MODELS_DIR, "diseasemodel.pt")
TFIDF_PATH     = os.path.join(_MODELS_DIR, "tfidfvectorizer.pkl")
ENCODER_PATH   = os.path.join(_MODELS_DIR, "labelencoder.pkl")
META_PATH      = os.path.join(_MODELS_DIR, "model_metadata.pkl")
KB_PATH        = os.path.join(_MODELS_DIR, "dxgpt_knowledge_base.json")


def _load_pickle(path):
    try:
        with open(path, "rb") as f:
            return pickle.load(f)
    except FileNotFoundError:
        logger.warning("Not found: %s", path)
    except Exception as e:
        logger.error("Failed to load %s: %s", path, e)
    return None


class ModelLoader:
    def __init__(self):
        self.MODEL_OK            = False
        self._model              = None
        self._device             = None
        self._vectorizer         = None
        self._encoder            = None
        self.dxgpt_kb            = {}
        self.architecture        = "MedLexClassifier"
        self.input_features      = 8000
        self.output_classes      = 0
        self.training_accuracy   = None
        self.validation_accuracy = None
        self.parameters          = None

        # Load PyTorch model
        if os.path.exists(MODEL_PT_PATH):
            try:
                import torch
                import torch.nn as nn

                self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
                checkpoint = torch.load(MODEL_PT_PATH, map_location=self._device)
                input_dim  = checkpoint["input_dim"]
                n_classes  = checkpoint["n_classes"]

                # Rebuild model architecture
                class MedLexClassifier(nn.Module):
                    def __init__(self, input_dim, n_classes):
                        super().__init__()
                        self.net = nn.Sequential(
                            nn.Linear(input_dim, 512), nn.BatchNorm1d(512), nn.ReLU(), nn.Dropout(0.4),
                            nn.Linear(512, 256),  nn.BatchNorm1d(256),  nn.ReLU(), nn.Dropout(0.3),
                            nn.Linear(256, 128),  nn.BatchNorm1d(128),  nn.ReLU(), nn.Dropout(0.3),
                            nn.Linear(128, n_classes),
                        )
                    def forward(self, x): return self.net(x)

                self._model = MedLexClassifier(input_dim, n_classes).to(self._device)
                self._model.load_state_dict(checkpoint["model_state_dict"])
                self._model.eval()
                self.input_features  = input_dim
                self.output_classes  = n_classes
                logger.info("PyTorch model loaded on %s | %d classes", self._device, n_classes)
            except Exception as e:
                logger.error("Failed to load PyTorch model: %s", e)
                self._model = None

        self._vectorizer = _load_pickle(TFIDF_PATH)
        self._encoder    = _load_pickle(ENCODER_PATH)

        # Load DxGPT knowledge base
        if os.path.exists(KB_PATH):
            try:
                with open(KB_PATH, "r", encoding="utf-8") as f:
                    self.dxgpt_kb = json.load(f)
                logger.info("DxGPT KB: %d diseases", len(self.dxgpt_kb))
            except Exception as e:
                logger.warning("DxGPT KB load failed: %s", e)

        meta = _load_pickle(META_PATH)
        if meta:
            self.architecture        = meta.get("architecture", "MedLexClassifier")
            self.training_accuracy   = meta.get("training_accuracy")
            self.validation_accuracy = meta.get("validation_accuracy")
            self.parameters          = meta.get("parameters")

        if self._model is not None and self._encoder is not None and self._vectorizer is not None:
            self.MODEL_OK = True
            logger.info("ModelLoader: MODEL_OK=True | val_acc=%.4f", self.validation_accuracy or 0)
        else:
            logger.warning("ModelLoader: MODEL_OK=False — using evidence fallback.")

    def predict_from_text(self, text: str) -> np.ndarray:
        if not self.MODEL_OK:
            return np.array([])
        try:
            import torch
            vec = self._vectorizer.transform([text]).toarray().astype(np.float32)
            tensor = torch.tensor(vec, dtype=torch.float32).to(self._device)
            with torch.no_grad():
                logits = self._model(tensor)
                probs  = torch.softmax(logits, dim=1).cpu().numpy()[0]
            return probs
        except Exception as e:
            logger.error("predict_from_text failed: %s", e)
            return np.array([])

    def get_top_n_from_text(self, text: str, n: int = 10) -> list:
        probs = self.predict_from_text(text)
        if probs.size == 0:
            return []
        try:
            top_idx = np.argsort(probs)[::-1][:n]
            return [(self.decode_label(int(i)), float(probs[i])) for i in top_idx]
        except Exception as e:
            logger.error("get_top_n_from_text failed: %s", e)
            return []

    def decode_label(self, index: int) -> str:
        if self._encoder is None:
            return ""
        try:
            return str(self._encoder.inverse_transform([index])[0])
        except Exception as e:
            logger.error("decode_label(%d) failed: %s", index, e)
            return ""

    def get_disease_info(self, disease: str) -> dict:
        return self.dxgpt_kb.get(disease, {})

    def get_followup_questions(self, disease: str) -> list:
        return self.dxgpt_kb.get(disease, {}).get("followup_questions", [])

    def get_red_flags(self, disease: str) -> list:
        return self.dxgpt_kb.get(disease, {}).get("red_flags", [])

    def get_triage(self, disease: str) -> str:
        return self.dxgpt_kb.get(disease, {}).get("triage", "See GP")

    def get_differentials(self, disease: str) -> list:
        return self.dxgpt_kb.get(disease, {}).get("differentials", [])

    @property
    def vectorizer(self):
        return self._vectorizer
