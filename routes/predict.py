"""routes/predict.py — POST /predict and POST /voice endpoints."""
from __future__ import annotations
import logging
from flask import Blueprint, request, jsonify, current_app
from predictor.triage import check_emergency
from predictor.severity import compute_severity
from predictor.engine import DiseasePredictor
from session.manager import SessionManager
from utils.formatter import format_response
from config import MAX_INPUT_CHARS

logger = logging.getLogger(__name__)
predict_bp = Blueprint("predict", __name__)


def _run_pipeline(text: str) -> dict:
    kb = current_app.config.get("KB")
    ml = current_app.config.get("ML")

    # Stage 0: Emergency triage
    triage = check_emergency(text)

    # Stage 1: NLP pipeline
    from nlp.pipeline import NLPPipeline, SymptomMatch
    pipeline = NLPPipeline(knowledge_base=kb, model_loader=ml)
    nlp_result = pipeline.process(text)

    # Stage 2: Groq symptom extraction + clinical text
    nlp_symptom_names = [s.symptom for s in nlp_result.confirmed_symptoms]
    clinical_text = text

    try:
        from nlp.groq_engine import extract_symptoms_with_llm, is_groq_available
        if is_groq_available() and kb and kb.canonical_symptoms:
            enhanced_symptoms, clinical_text = extract_symptoms_with_llm(
                patient_text=text,
                canonical_symptoms=kb.canonical_symptoms,
                nlp_extracted=nlp_symptom_names,
            )
            existing = {s.symptom for s in nlp_result.confirmed_symptoms}
            for sym in enhanced_symptoms:
                if sym not in existing:
                    weight = kb.symptom_weights.get(sym, 3) if kb else 3
                    nlp_result.confirmed_symptoms.append(
                        SymptomMatch(symptom=sym, weight=weight, match_type="llm")
                    )
    except Exception as e:
        logger.warning("Groq symptom extraction error: %s", e)

    # Stage 3: Session accumulation
    sess = SessionManager()
    if sess.is_expired():
        sess.reset()
    sess.accumulate(nlp_result.confirmed_symptoms)
    sess.add_message("user", text)

    accumulated = sess.get_accumulated_symptoms()
    all_symptoms = [
        SymptomMatch(symptom=s["symptom"], weight=s.get("weight", 3),
                     match_type=s.get("match_type", "exact"))
        for s in accumulated if not s.get("negated", False)
    ]

    # BiLSTM sequence analysis — check for dangerous symptom progressions
    sequence_insight = ""
    try:
        from nlp.bilstm_session import check_dangerous_progression, get_sequence_insight
        symptom_names = [s.symptom for s in all_symptoms]
        danger = check_dangerous_progression(symptom_names)
        if danger:
            sequence_insight = danger.get("message", "")
            # Override triage if dangerous progression detected
            if danger.get("urgency") == "CRITICAL":
                logger.warning("Dangerous symptom progression: %s", danger)
    except Exception as e:
        logger.debug("BiLSTM sequence check error: %s", e)

    # Stage 4: ML prediction (get top candidates)
    ml_top = []
    if ml and getattr(ml, "MODEL_OK", False):
        try:
            ml_top = ml.get_top_n_from_text(clinical_text, n=5)
        except Exception as e:
            logger.warning("ML prediction error: %s", e)

    # Stage 5: Groq as primary predictor (uses ML as hints + full conversation history)
    groq_result = {}
    try:
        from nlp.groq_engine import predict_disease_with_llm, is_groq_available
        if is_groq_available():
            available_diseases = list(ml.dxgpt_kb.keys()) if ml and hasattr(ml, "dxgpt_kb") else []
            if not available_diseases and kb:
                available_diseases = list(kb.disease_descriptions.keys())
            # Pass full conversation history for context
            conversation_history = sess.get_history()
            groq_result = predict_disease_with_llm(
                patient_text=text,
                available_diseases=available_diseases,
                ml_top_predictions=ml_top,
                conversation_history=conversation_history,
            )
    except Exception as e:
        logger.warning("Groq disease prediction error: %s", e)

    # Stage 6: Build final prediction
    predictor = DiseasePredictor(knowledge_base=kb, model_loader=ml)

    if groq_result and groq_result.get("disease"):
        # Use Groq prediction — override ML
        from predictor.engine import PredictionResult, AltResult
        disease = groq_result["disease"]
        disease_info = ml.get_disease_info(disease) if ml and hasattr(ml, "get_disease_info") else {}
        triage_rec = groq_result.get("triage", disease_info.get("triage", "See GP"))
        # Safety: never Call 999 with < 3 symptoms
        if len(all_symptoms) < 3 and triage_rec in ("Call 999", "A&E"):
            triage_rec = "See GP"

        prediction = PredictionResult(
            disease=disease,
            confidence=float(groq_result.get("confidence", 70)),
            source="Groq+ML",
            icd10=disease_info.get("icd10", ""),
            body_system=disease_info.get("body_system", ""),
            triage=triage_rec,
            followup_questions=groq_result.get("followup_questions", disease_info.get("followup_questions", [])),
            red_flags=disease_info.get("red_flags", []),
            differentials=disease_info.get("differentials", []),
            alternatives=[AltResult(disease=d, confidence=round(p*100, 2)) for d, p in ml_top[1:4]],
            blocked_reason=None,
        )
        needs_more_info = groq_result.get("needs_more_info", False)
        reasoning = groq_result.get("reasoning", "")
    else:
        # Fallback to ML-only prediction
        prediction = predictor.predict(confirmed_symptoms=all_symptoms, session_text=clinical_text)
        needs_more_info = False
        reasoning = ""

    # Stage 7: Severity
    severity = compute_severity(all_symptoms, symptom_weights=kb.symptom_weights if kb else None)

    # Stage 8: Format response
    response = format_response(
        prediction=prediction, nlp_result=nlp_result,
        severity=severity, triage=triage, kb=kb,
        session_symptom_count=sess.symptom_count(),
    )

    # Stage 9: Groq natural language response — always show full prediction card
    response["response_mode"] = "prediction"

    try:
        from nlp.groq_engine import generate_medical_response, is_groq_available
        if is_groq_available():
            llm_response = generate_medical_response(
                patient_text=text,
                disease=prediction.disease,
                confidence=prediction.confidence,
                severity_level=severity.level,
                description=response.get("description", ""),
                precautions=response.get("precautions", []),
                confirmed_symptoms=[s["symptom"] for s in response.get("confirmed_symptoms", [])],
                alternatives=response.get("alternatives", []),
                is_emergency=triage.is_emergency,
                duration=response.get("symptom_duration", ""),
                needs_more_info=needs_more_info,
                reasoning=reasoning,
                conversation_history=sess.get_history(),
                response_mode="prediction",
            )
            if llm_response:
                response["llm_response"] = llm_response
    except Exception as e:
        logger.warning("Groq response generation error: %s", e)

    sess.add_message("ai", response.get("disease", ""))
    if sequence_insight:
        response["sequence_insight"] = sequence_insight
    return response


@predict_bp.route("/predict", methods=["POST"])
def predict():
    if not request.is_json:
        return jsonify({"error": "Content-Type must be application/json"}), 400
    data = request.get_json(silent=True) or {}
    text = data.get("text", "").strip()
    if not text:
        return jsonify({"error": "text field is required and must be non-empty"}), 400
    if len(text) > MAX_INPUT_CHARS:
        return jsonify({"error": f"Input too long. Maximum {MAX_INPUT_CHARS} characters."}), 400
    try:
        return jsonify(_run_pipeline(text)), 200
    except Exception as e:
        logger.exception("Prediction error: %s", e)
        return jsonify({"error": "An internal error occurred. Please try again."}), 500


@predict_bp.route("/voice", methods=["POST"])
def voice():
    if not request.is_json:
        return jsonify({"error": "Content-Type must be application/json"}), 400
    data = request.get_json(silent=True) or {}
    text = data.get("audio_text", "").strip()
    if not text:
        return jsonify({"error": "audio_text field is required and must be non-empty"}), 400
    if len(text) > MAX_INPUT_CHARS:
        return jsonify({"error": f"Input too long. Maximum {MAX_INPUT_CHARS} characters."}), 400
    try:
        return jsonify(_run_pipeline(text)), 200
    except Exception as e:
        logger.exception("Voice prediction error: %s", e)
        return jsonify({"error": "An internal error occurred. Please try again."}), 500


@predict_bp.route("/session/reset", methods=["POST"])
def reset_session():
    SessionManager().reset()
    return jsonify({"status": "ok", "message": "Session cleared. Starting new consultation."}), 200
