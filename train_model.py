"""
train_model.py — MedLex Training Pipeline (PyTorch + CUDA GPU)

Primary dataset: dxgpt_v3_500k.csv (500,000 rows)
Uses PyTorch which fully supports GPU on native Windows with CUDA.

Run: python train_model.py
"""

import os
import pickle
import logging
import json
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support,
    classification_report, confusion_matrix,
)

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

# ── GPU Setup ─────────────────────────────────────────────────────────────────
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if torch.cuda.is_available():
    gpu_name = torch.cuda.get_device_name(0)
    vram = torch.cuda.get_device_properties(0).total_memory / 1e9
    logger.info(f"✅ GPU: {gpu_name} ({vram:.1f} GB VRAM)")
    torch.backends.cudnn.benchmark = True  # faster training
else:
    logger.warning("⚠️  No GPU detected — training on CPU (slower)")

logger.info(f"Device: {device}")

# ── Paths ─────────────────────────────────────────────────────────────────────
DXGPT_PATH = "dxgpt_v3_500k.csv"
NHS_PATH   = "nhs_medical_training_data_200k.csv"
MODELS_DIR = "savedmodels"
os.makedirs(MODELS_DIR, exist_ok=True)


# ══════════════════════════════════════════════════════════════════════════════
# MODEL ARCHITECTURE
# ══════════════════════════════════════════════════════════════════════════════

class MedLexClassifier(nn.Module):
    def __init__(self, input_dim: int, n_classes: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, n_classes),
        )

    def forward(self, x):
        return self.net(x)


# ══════════════════════════════════════════════════════════════════════════════
# STAGE 1: Load data + build knowledge base
# ══════════════════════════════════════════════════════════════════════════════

def stage1_load_data():
    logger.info("=" * 55)
    logger.info("Stage 1: Loading DxGPT v3 500k dataset (clean, single source)")

    df = pd.read_csv(DXGPT_PATH)
    df = df.rename(columns={"primary_diagnosis": "disease", "symptom_description": "text"})
    df = df[["disease", "text"]].dropna()
    df["disease"] = df["disease"].str.strip()
    df["text"] = df["text"].str.strip()
    df = df[df["text"].str.len() > 5]

    logger.info(f"  Loaded: {len(df):,} rows, {df['disease'].nunique()} diseases")

    # Build knowledge base from full DxGPT columns
    df_full = pd.read_csv(DXGPT_PATH)
    _save_knowledge_base(df_full)

    return df


def _save_knowledge_base(df: pd.DataFrame):
    kb = {}
    for disease, group in df.groupby("primary_diagnosis"):
        row = group.iloc[0]
        followups = [str(row.get(f"followup_question_{i}", "")).strip()
                     for i in range(1, 5)
                     if str(row.get(f"followup_question_{i}", "")).strip() not in ("", "nan")]
        red_flags = [str(row.get(f"red_flag_{i}", "")).strip()
                     for i in range(1, 4)
                     if str(row.get(f"red_flag_{i}", "")).strip() not in ("", "nan")]
        differentials = [str(row.get(f"differential_{i}", "")).strip()
                         for i in range(1, 6)
                         if str(row.get(f"differential_{i}", "")).strip() not in ("", "nan")]
        kb[disease] = {
            "icd10":              str(row.get("icd10_code", "")).strip(),
            "body_system":        str(row.get("body_system", "")).strip(),
            "triage":             str(row.get("triage_recommendation", "See GP")).strip(),
            "followup_questions": followups,
            "red_flags":          red_flags,
            "differentials":      differentials,
            "severity_avg":       float(group["severity_score"].mean()),
            "paediatric":         bool(row.get("paediatric_flag", False)),
            "elderly":            bool(row.get("elderly_flag", False)),
            "womens_health":      bool(row.get("womens_health_flag", False)),
            "mental_health":      bool(row.get("mental_health_flag", False)),
            "tropical":           bool(row.get("tropical_flag", False)),
        }

    with open(os.path.join(MODELS_DIR, "dxgpt_knowledge_base.json"), "w", encoding="utf-8") as f:
        json.dump(kb, f, indent=2, ensure_ascii=False)
    logger.info(f"  Knowledge base: {len(kb)} diseases saved")

    diseases = sorted(df["primary_diagnosis"].unique().tolist())
    with open(os.path.join(MODELS_DIR, "disease_list.json"), "w") as f:
        json.dump(diseases, f, indent=2)


# ══════════════════════════════════════════════════════════════════════════════
# STAGE 2: TF-IDF features
# ══════════════════════════════════════════════════════════════════════════════

def stage2_tfidf(df: pd.DataFrame):
    logger.info("=" * 55)
    logger.info("Stage 2: TF-IDF Feature Engineering")

    texts  = df["text"].tolist()
    labels = df["disease"].tolist()

    le = LabelEncoder()
    y  = le.fit_transform(labels)
    logger.info(f"  Classes: {len(le.classes_)}")

    with open(os.path.join(MODELS_DIR, "labelencoder.pkl"), "wb") as f:
        pickle.dump(le, f)

    X_train_t, X_val_t, y_train, y_val = train_test_split(
        texts, y, test_size=0.15, random_state=42
    )
    logger.info(f"  Train: {len(X_train_t):,} | Val: {len(X_val_t):,}")

    vectorizer = TfidfVectorizer(
        ngram_range=(1, 3),
        max_features=4000,
        sublinear_tf=True,
        min_df=2,
        strip_accents="unicode",
    )
    X_train = vectorizer.fit_transform(X_train_t).toarray().astype(np.float32)
    X_val   = vectorizer.transform(X_val_t).toarray().astype(np.float32)

    with open(os.path.join(MODELS_DIR, "tfidfvectorizer.pkl"), "wb") as f:
        pickle.dump(vectorizer, f)
    logger.info(f"  TF-IDF features: {X_train.shape[1]}")

    return X_train, X_val, y_train, y_val, le


# ══════════════════════════════════════════════════════════════════════════════
# STAGE 3: PyTorch GPU Training
# ══════════════════════════════════════════════════════════════════════════════

def stage3_train_pytorch(X_train, X_val, y_train, y_val, n_classes):
    logger.info("=" * 55)
    logger.info(f"Stage 3: PyTorch Training on {str(device).upper()}")

    # Clear GPU cache before starting
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        logger.info(f"  VRAM free: {torch.cuda.mem_get_info()[0]/1e9:.1f} GB")

    # Convert to tensors and move to GPU
    X_tr = torch.tensor(X_train, dtype=torch.float32)
    y_tr = torch.tensor(y_train, dtype=torch.long)
    X_vl = torch.tensor(X_val,   dtype=torch.float32)
    y_vl = torch.tensor(y_val,   dtype=torch.long)

    train_ds = TensorDataset(X_tr, y_tr)
    val_ds   = TensorDataset(X_vl, y_vl)

    # Smaller batch size for 4GB VRAM (GTX 1650)
    batch_size = 256 if torch.cuda.is_available() else 128
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              pin_memory=torch.cuda.is_available(), num_workers=0)
    val_loader   = DataLoader(val_ds,   batch_size=512, shuffle=False,
                              pin_memory=torch.cuda.is_available(), num_workers=0)

    model = MedLexClassifier(X_train.shape[1], n_classes).to(device)
    logger.info(f"  Parameters: {sum(p.numel() for p in model.parameters()):,}")

    optimizer = optim.AdamW(model.parameters(), lr=0.001, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=3
    )
    criterion = nn.CrossEntropyLoss()

    best_val_acc = 0.0
    best_state   = None
    patience_counter = 0
    PATIENCE = 5
    EPOCHS   = 30

    history = {"train_acc": [], "val_acc": [], "train_loss": [], "val_loss": []}

    for epoch in range(1, EPOCHS + 1):
        # ── Train ──────────────────────────────────────────────────────────
        model.train()
        total_loss, correct, total = 0.0, 0, 0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            out  = model(xb)
            loss = criterion(out, yb)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(yb)
            correct    += (out.argmax(1) == yb).sum().item()
            total      += len(yb)

        train_acc  = correct / total
        train_loss = total_loss / total

        # ── Validate ───────────────────────────────────────────────────────
        model.eval()
        val_loss, val_correct, val_total = 0.0, 0, 0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                out  = model(xb)
                loss = criterion(out, yb)
                val_loss    += loss.item() * len(yb)
                val_correct += (out.argmax(1) == yb).sum().item()
                val_total   += len(yb)

        val_acc  = val_correct / val_total
        val_loss = val_loss / val_total

        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)

        scheduler.step(val_acc)

        logger.info(
            f"  Epoch {epoch:02d}/{EPOCHS} | "
            f"train_acc={train_acc:.4f} loss={train_loss:.4f} | "
            f"val_acc={val_acc:.4f} loss={val_loss:.4f}"
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state   = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= PATIENCE:
                logger.info(f"  Early stopping at epoch {epoch}")
                break

    # Restore best weights
    if best_state:
        model.load_state_dict(best_state)

    train_acc_final = max(history["train_acc"])
    logger.info(f"  Best train accuracy: {train_acc_final:.4f}")
    logger.info(f"  Best val accuracy:   {best_val_acc:.4f}")

    # Save training log
    pd.DataFrame(history).to_csv(os.path.join(MODELS_DIR, "training_log.csv"), index=False)

    return model, train_acc_final, best_val_acc


# ══════════════════════════════════════════════════════════════════════════════
# STAGE 4: Evaluate
# ══════════════════════════════════════════════════════════════════════════════

def stage4_evaluate(model, X_val, y_val, le):
    logger.info("=" * 55)
    logger.info("Stage 4: Evaluation")

    model.eval()
    X_t = torch.tensor(X_val, dtype=torch.float32)
    all_preds = []
    with torch.no_grad():
        for i in range(0, len(X_t), 1024):
            batch = X_t[i:i+1024].to(device)
            preds = model(batch).argmax(1).cpu().numpy()
            all_preds.extend(preds)

    y_pred = np.array(all_preds)
    acc  = accuracy_score(y_val, y_pred)
    prec, rec, f1, _ = precision_recall_fscore_support(
        y_val, y_pred, average="weighted", zero_division=0
    )
    logger.info(f"  Accuracy:  {acc:.4f}")
    logger.info(f"  Precision: {prec:.4f}")
    logger.info(f"  Recall:    {rec:.4f}")
    logger.info(f"  F1-score:  {f1:.4f}")

    report = classification_report(y_val, y_pred, zero_division=0)
    with open(os.path.join(MODELS_DIR, "classification_report.txt"), "w") as f:
        f.write(report)

    cm = confusion_matrix(y_val, y_pred)
    plt.figure(figsize=(20, 18))
    sns.heatmap(cm, annot=False, fmt="d", cmap="Blues")
    plt.title(f"Confusion Matrix — {len(le.classes_)} diseases")
    plt.tight_layout()
    plt.savefig(os.path.join(MODELS_DIR, "confusion_matrix.png"), dpi=80)
    plt.close()
    logger.info("  Saved: classification_report.txt, confusion_matrix.png")


# ══════════════════════════════════════════════════════════════════════════════
# STAGE 5: Serialize (save as both .pt PyTorch and compatible format)
# ══════════════════════════════════════════════════════════════════════════════

def stage5_serialize(model, le, train_acc, val_acc, input_dim, n_classes):
    logger.info("=" * 55)
    logger.info("Stage 5: Serialization")

    # Save PyTorch model
    pt_path = os.path.join(MODELS_DIR, "diseasemodel.pt")
    torch.save({
        "model_state_dict": model.state_dict(),
        "input_dim":        input_dim,
        "n_classes":        n_classes,
    }, pt_path)
    logger.info(f"  Saved: {pt_path}")

    # Also save as pickle for compatibility with model_loader.py
    pkl_path = os.path.join(MODELS_DIR, "diseasemodel_pytorch.pkl")
    with open(pkl_path, "wb") as f:
        pickle.dump({
            "model_state_dict": {k: v.cpu().numpy() for k, v in model.state_dict().items()},
            "input_dim":        input_dim,
            "n_classes":        n_classes,
        }, f)

    meta = {
        "architecture":        "MedLexClassifier (PyTorch Dense-MLP)",
        "framework":           "pytorch",
        "input_features":      input_dim,
        "output_classes":      n_classes,
        "training_accuracy":   float(train_acc),
        "validation_accuracy": float(val_acc),
        "parameters":          sum(p.numel() for p in model.parameters()),
        "dataset":             "DxGPT v3 500k",
    }
    with open(os.path.join(MODELS_DIR, "model_metadata.pkl"), "wb") as f:
        pickle.dump(meta, f)
    logger.info(f"  Metadata: val_acc={val_acc:.4f}, classes={n_classes}")


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main():
    logger.info("=" * 55)
    logger.info("MedLex — PyTorch GPU Training Pipeline")
    logger.info(f"Device: {device}")
    logger.info("=" * 55)

    df = stage1_load_data()
    X_train, X_val, y_train, y_val, le = stage2_tfidf(df)
    model, train_acc, val_acc = stage3_train_pytorch(
        X_train, X_val, y_train, y_val, len(le.classes_)
    )
    stage4_evaluate(model, X_val, y_val, le)
    stage5_serialize(model, le, train_acc, val_acc, X_train.shape[1], len(le.classes_))

    logger.info("=" * 55)
    logger.info("✅ Training complete!")
    logger.info(f"   Val accuracy: {val_acc:.4f}")
    logger.info(f"   Artifacts: {MODELS_DIR}/")
    logger.info("=" * 55)


if __name__ == "__main__":
    main()
