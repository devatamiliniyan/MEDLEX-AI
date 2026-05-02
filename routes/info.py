"""
routes/info.py — GET /symptoms, /diseases, /health, /model-info endpoints.
"""

from __future__ import annotations

import time
import logging
from flask import Blueprint, jsonify, current_app

logger = logging.getLogger(__name__)
info_bp = Blueprint("info", __name__)

_START_TIME = time.time()


@info_bp.route("/symptoms", methods=["GET"])
def symptoms():
    """GET /symptoms — return sorted list of all canonical symptom names."""
    kb = current_app.config.get("KB")
    if kb and kb.canonical_symptoms:
        return jsonify({"symptoms": kb.canonical_symptoms}), 200
    return jsonify({"symptoms": []}), 200


@info_bp.route("/diseases", methods=["GET"])
def diseases():
    """GET /diseases — return all disease names with descriptions."""
    kb = current_app.config.get("KB")
    if kb and kb.disease_descriptions:
        result = [
            {"name": name, "description": desc}
            for name, desc in sorted(kb.disease_descriptions.items())
        ]
        return jsonify({"diseases": result}), 200
    return jsonify({"diseases": []}), 200


@info_bp.route("/health", methods=["GET"])
def health():
    """GET /health — system status."""
    kb = current_app.config.get("KB")
    ml = current_app.config.get("ML")
    return jsonify({
        "status": "ok",
        "model_loaded": bool(ml and getattr(ml, "MODEL_OK", False)),
        "disease_count": len(kb.disease_symptoms) if kb else 0,
        "symptom_count": len(kb.canonical_symptoms) if kb else 0,
        "uptime_seconds": round(time.time() - _START_TIME, 1),
    }), 200


@info_bp.route("/model-info", methods=["GET"])
def model_info():
    """GET /model-info — model architecture and training metrics."""
    ml = current_app.config.get("ML")
    if ml and getattr(ml, "MODEL_OK", False):
        info = {
            "architecture": getattr(ml, "architecture", "MedLexClassifier"),
            "input_features": getattr(ml, "input_features", 4000),
            "output_classes": getattr(ml, "output_classes", 110),
            "training_accuracy": getattr(ml, "training_accuracy", None),
            "validation_accuracy": getattr(ml, "validation_accuracy", None),
            "parameters": getattr(ml, "parameters", None),
            "model_file": "savedmodels/diseasemodel.pt",
            "dataset": "DxGPT v3 500k",
        }
    else:
        info = {
            "architecture": "MedLexClassifier",
            "input_features": 4000,
            "output_classes": 110,
            "training_accuracy": None,
            "validation_accuracy": None,
            "parameters": None,
            "model_file": "savedmodels/diseasemodel.pt",
            "note": "Model not loaded — using evidence-based fallback.",
        }
    return jsonify(info), 200


@info_bp.route("/nlp-analysis", methods=["POST"])
def nlp_analysis():
    """POST /nlp-analysis — full linguistic analysis of input text."""
    if not request.is_json:
        return jsonify({"error": "Content-Type must be application/json"}), 400
    data = request.get_json(silent=True) or {}
    text = data.get("text", "").strip()
    if not text:
        return jsonify({"error": "text field required"}), 400

    try:
        from nlp.linguistics import full_nlp_analysis
        from nlp.pipeline import NLPPipeline
        kb = current_app.config.get("KB")
        ml = current_app.config.get("ML")
        pipeline = NLPPipeline(knowledge_base=kb, model_loader=ml)
        nlp_result = pipeline.process(text)

        analysis = full_nlp_analysis(text, nlp_result.tokens, nlp_result.lemmas)
        analysis["tokens"] = nlp_result.tokens
        analysis["lemmas"] = nlp_result.lemmas
        analysis["pos_tags"] = nlp_result.pos_tags
        analysis["ner_entities"] = nlp_result.ner_entities
        analysis["bigrams"] = nlp_result.bigrams
        analysis["sentiment"] = nlp_result.sentiment
        analysis["duration_phrases"] = nlp_result.duration_phrases
        analysis["confirmed_symptoms"] = [
            {"symptom": s.symptom, "match_type": s.match_type}
            for s in nlp_result.confirmed_symptoms
        ]
        analysis["negated_symptoms"] = [
            {"symptom": s.symptom}
            for s in nlp_result.negated_symptoms
        ]
        return jsonify(analysis), 200
    except Exception as e:
        logger.exception("NLP analysis error: %s", e)
        return jsonify({"error": str(e)}), 500
