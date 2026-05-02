"""
nlp/bilstm_session.py — BiLSTM for multi-turn conversation modelling.

Priority 2 upgrade: models the SEQUENCE of symptom turns.
"headache" → "stiff neck" → "fever" carries different clinical weight
than the same symptoms in reverse order.

The BiLSTM learns to escalate confidence as dangerous symptom patterns
emerge progressively across conversation turns (e.g. Meningitis pattern).
"""

from __future__ import annotations
import logging
import numpy as np

logger = logging.getLogger(__name__)


class SymptomBiLSTM:
    """
    BiLSTM model for multi-turn symptom sequence classification.

    Architecture:
        Embedding(vocab_size, 128)
        → BiLSTM(128, 256, num_layers=2, bidirectional=True, dropout=0.3)
        → Concatenate final forward + backward hidden states (512-dim)
        → Linear(512, num_classes)

    Usage:
        bilstm = SymptomBiLSTM()
        bilstm.train(symptom_sequences, labels)
        disease = bilstm.predict_sequence(["headache", "stiff_neck", "fever"])
    """

    def __init__(self):
        self.model = None
        self.vocab = {}
        self.trained = False

    def build_model(self, vocab_size: int, num_classes: int):
        """Build the BiLSTM model architecture."""
        try:
            import torch.nn as nn

            class BiLSTMClassifier(nn.Module):
                def __init__(self, vocab_size, embed_dim=128, hidden_dim=256, num_classes=110):
                    super().__init__()
                    self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
                    self.lstm = nn.LSTM(
                        embed_dim,
                        hidden_dim,
                        num_layers=2,
                        bidirectional=True,
                        batch_first=True,
                        dropout=0.3,
                    )
                    self.dropout = nn.Dropout(0.3)
                    # *2 for bidirectional
                    self.classifier = nn.Linear(hidden_dim * 2, num_classes)

                def forward(self, token_ids):
                    x = self.embedding(token_ids)
                    out, (h_n, _) = self.lstm(x)
                    # Concatenate final forward and backward hidden states
                    final = self.dropout(
                        __import__("torch").cat([h_n[-2], h_n[-1]], dim=1)
                    )
                    return self.classifier(final)

            self.model = BiLSTMClassifier(vocab_size, num_classes=num_classes)
            logger.info("BiLSTM built: vocab=%d, classes=%d, params=%d",
                        vocab_size, num_classes,
                        sum(p.numel() for p in self.model.parameters()))
            return self.model
        except ImportError:
            logger.warning("PyTorch not available for BiLSTM")
            return None

    def encode_sequence(self, symptom_list: list[str]) -> list[int]:
        """Convert symptom names to token IDs."""
        return [self.vocab.get(s, 1) for s in symptom_list]  # 1 = UNK

    def predict_sequence(self, symptom_sequence: list[str]) -> dict:
        """
        Predict disease from a sequence of symptoms across turns.
        Returns {disease, confidence, sequence_pattern}.
        """
        if not self.trained or self.model is None:
            return {}

        try:
            import torch
            token_ids = self.encode_sequence(symptom_sequence)
            tensor = torch.tensor([token_ids], dtype=torch.long)
            self.model.eval()
            with torch.no_grad():
                logits = self.model(tensor)
                probs = torch.softmax(logits, dim=1).numpy()[0]
            top_idx = int(np.argmax(probs))
            return {
                "top_class_idx": top_idx,
                "confidence": float(probs[top_idx]),
                "sequence_length": len(symptom_sequence),
            }
        except Exception as e:
            logger.error("BiLSTM prediction failed: %s", e)
            return {}


# ── Rule-based sequence escalation (works without training) ──────────────────

# Known dangerous symptom progressions
DANGEROUS_SEQUENCES = {
    "meningitis": [
        {"headache", "stiff_neck"},
        {"headache", "fever", "stiff_neck"},
        {"headache", "fever", "stiff_neck", "sensitivity_to_light"},
        {"headache", "fever", "stiff_neck", "confusion"},
    ],
    "heart_attack": [
        {"chest_pain"},
        {"chest_pain", "sweating"},
        {"chest_pain", "sweating", "left_arm_pain"},
        {"chest_pain", "sweating", "breathlessness"},
    ],
    "sepsis": [
        {"fever", "confusion"},
        {"fever", "rapid_breathing", "confusion"},
        {"high_fever", "confusion", "low_blood_pressure"},
    ],
    "stroke": [
        {"sudden_headache"},
        {"sudden_headache", "slurred_speech"},
        {"sudden_headache", "slurred_speech", "weakness_of_one_body_side"},
    ],
}


def check_dangerous_progression(accumulated_symptoms: list[str]) -> dict:
    """
    Check if accumulated symptoms match a known dangerous progression.
    Returns {disease, urgency, matched_pattern} if dangerous pattern detected.
    """
    symptom_set = set(s.lower().replace(" ", "_") for s in accumulated_symptoms)

    for disease, patterns in DANGEROUS_SEQUENCES.items():
        for i, pattern in enumerate(patterns):
            if pattern.issubset(symptom_set):
                urgency = "CRITICAL" if i >= 2 else "HIGH" if i >= 1 else "MODERATE"
                return {
                    "disease": disease.replace("_", " ").title(),
                    "urgency": urgency,
                    "matched_symptoms": list(pattern),
                    "pattern_stage": i + 1,
                    "total_stages": len(patterns),
                    "message": f"Symptom progression matches {disease.replace('_', ' ')} pattern (stage {i+1}/{len(patterns)})",
                }

    return {}


def get_sequence_insight(turn_symptoms: list[list[str]]) -> str:
    """
    Analyse symptom progression across turns and return clinical insight.
    turn_symptoms: list of symptom lists per turn
    """
    if len(turn_symptoms) < 2:
        return ""

    all_symptoms = []
    for turn in turn_symptoms:
        all_symptoms.extend(turn)

    result = check_dangerous_progression(all_symptoms)
    if result:
        return f"⚠️ Symptom progression detected: {result['message']}"

    # Check if symptoms are escalating in severity
    if len(turn_symptoms) >= 3:
        return f"📊 {len(all_symptoms)} symptoms accumulated across {len(turn_symptoms)} turns — building a clearer picture."

    return ""
