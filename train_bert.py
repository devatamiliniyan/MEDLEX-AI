"""
train_bert.py — Bio_ClinicalBERT Fine-tuning for MedLex
Priority 1 upgrade: replaces TF-IDF + Dense-MLP with BERT contextual embeddings.

Bio_ClinicalBERT understands:
- Medical vocabulary and abbreviations (SOB = shortness of breath)
- Context: "no fever" vs "I have fever" produce different embeddings
- Clinical phrasing from 2M MIMIC-III clinical notes

Run: python train_bert.py
Requirements: pip install transformers
"""

import os, pickle, logging, json
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torch.optim import AdamW
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
logger.info("Device: %s", device)

DXGPT_PATH = "dxgpt_v3_500k.csv"
MODELS_DIR = "savedmodels"
os.makedirs(MODELS_DIR, exist_ok=True)

BERT_MODEL_NAME = "emilyalsentzer/Bio_ClinicalBERT"
MAX_LEN = 128
BATCH_SIZE = 32 if torch.cuda.is_available() else 16
EPOCHS = 5
LR = 2e-5


# ── Dataset ───────────────────────────────────────────────────────────────────

class SymptomDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_len):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        encoding = self.tokenizer(
            self.texts[idx],
            max_length=self.max_len,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        return {
            "input_ids":      encoding["input_ids"].squeeze(),
            "attention_mask": encoding["attention_mask"].squeeze(),
            "label":          torch.tensor(self.labels[idx], dtype=torch.long),
        }


# ── Model ─────────────────────────────────────────────────────────────────────

class BERTDiseaseClassifier(nn.Module):
    """
    Bio_ClinicalBERT + classification head.
    Uses [CLS] token (position 0) as sentence representation.
    768-dim BERT output → Dropout → Linear(768, num_classes)
    """
    def __init__(self, bert_model, num_classes: int):
        super().__init__()
        self.bert = bert_model
        self.dropout = nn.Dropout(0.3)
        self.classifier = nn.Linear(768, num_classes)

    def forward(self, input_ids, attention_mask):
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        # [CLS] token = summary of entire sentence
        cls_output = outputs.last_hidden_state[:, 0, :]
        return self.classifier(self.dropout(cls_output))


# ── Training ──────────────────────────────────────────────────────────────────

def main():
    try:
        from transformers import AutoTokenizer, AutoModel
    except ImportError:
        logger.error("transformers not installed. Run: pip install transformers")
        return

    logger.info("=" * 55)
    logger.info("MedLex — Bio_ClinicalBERT Fine-tuning")
    logger.info("=" * 55)

    # Load data
    logger.info("Loading DxGPT v3...")
    df = pd.read_csv(DXGPT_PATH)
    df = df.rename(columns={"primary_diagnosis": "disease", "symptom_description": "text"})
    df = df[["disease", "text"]].dropna()
    df["disease"] = df["disease"].str.strip()
    df["text"] = df["text"].str.strip()
    logger.info("  Rows: %d, Diseases: %d", len(df), df["disease"].nunique())

    # Label encoding
    le = LabelEncoder()
    y = le.fit_transform(df["disease"].tolist())
    with open(os.path.join(MODELS_DIR, "labelencoder_bert.pkl"), "wb") as f:
        pickle.dump(le, f)
    logger.info("  Classes: %d", len(le.classes_))

    # Split
    X_train, X_val, y_train, y_val = train_test_split(
        df["text"].tolist(), y, test_size=0.15, random_state=42
    )
    logger.info("  Train: %d | Val: %d", len(X_train), len(X_val))

    # Tokenizer
    logger.info("Loading Bio_ClinicalBERT tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(BERT_MODEL_NAME)

    train_ds = SymptomDataset(X_train, y_train, tokenizer, MAX_LEN)
    val_ds   = SymptomDataset(X_val,   y_val,   tokenizer, MAX_LEN)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,  num_workers=0)
    val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    # Model
    logger.info("Loading Bio_ClinicalBERT model (110M params)...")
    bert_base = AutoModel.from_pretrained(BERT_MODEL_NAME)
    model = BERTDiseaseClassifier(bert_base, num_classes=len(le.classes_)).to(device)
    logger.info("  Parameters: %d", sum(p.numel() for p in model.parameters()))

    optimizer = AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    criterion = nn.CrossEntropyLoss()

    # Scheduler: linear warmup
    from transformers import get_linear_schedule_with_warmup
    total_steps = len(train_loader) * EPOCHS
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=total_steps // 10, num_training_steps=total_steps
    )

    best_val_acc = 0.0
    best_state = None

    for epoch in range(1, EPOCHS + 1):
        # Train
        model.train()
        total_loss, correct, total = 0.0, 0, 0
        for batch in train_loader:
            input_ids      = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels         = batch["label"].to(device)

            optimizer.zero_grad()
            logits = model(input_ids, attention_mask)
            loss   = criterion(logits, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            total_loss += loss.item() * len(labels)
            correct    += (logits.argmax(1) == labels).sum().item()
            total      += len(labels)

        train_acc = correct / total

        # Validate
        model.eval()
        val_correct, val_total = 0, 0
        with torch.no_grad():
            for batch in val_loader:
                input_ids      = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                labels         = batch["label"].to(device)
                logits = model(input_ids, attention_mask)
                val_correct += (logits.argmax(1) == labels).sum().item()
                val_total   += len(labels)

        val_acc = val_correct / val_total
        logger.info("Epoch %02d/%d | train_acc=%.4f | val_acc=%.4f",
                    epoch, EPOCHS, train_acc, val_acc)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    # Restore best
    if best_state:
        model.load_state_dict(best_state)

    # Save
    model_path = os.path.join(MODELS_DIR, "bert_disease_model.pt")
    torch.save({
        "model_state_dict": model.state_dict(),
        "num_classes": len(le.classes_),
        "bert_model_name": BERT_MODEL_NAME,
    }, model_path)
    tokenizer.save_pretrained(os.path.join(MODELS_DIR, "bert_tokenizer"))

    meta = {
        "architecture": "Bio_ClinicalBERT + Classification Head",
        "framework": "pytorch+transformers",
        "bert_model": BERT_MODEL_NAME,
        "input_type": "BERT tokenized text (max_len=128)",
        "output_classes": len(le.classes_),
        "validation_accuracy": float(best_val_acc),
        "parameters": sum(p.numel() for p in model.parameters()),
    }
    with open(os.path.join(MODELS_DIR, "bert_metadata.pkl"), "wb") as f:
        pickle.dump(meta, f)

    logger.info("=" * 55)
    logger.info("BERT fine-tuning complete!")
    logger.info("  Best val accuracy: %.4f", best_val_acc)
    logger.info("  Model saved: %s", model_path)
    logger.info("=" * 55)


if __name__ == "__main__":
    main()
