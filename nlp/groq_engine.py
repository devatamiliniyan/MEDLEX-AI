"""
nlp/groq_engine.py — Groq LLM integration for MedLex.
Primary role: understand natural language and predict disease directly.
Secondary role: format empathetic responses.
"""
from __future__ import annotations
import os, json, logging
from dotenv import load_dotenv
load_dotenv()
logger = logging.getLogger(__name__)

_client = None
_GROQ_OK = False
GROQ_MODEL = "llama-3.3-70b-versatile"


def _get_client():
    global _client, _GROQ_OK
    if _client is not None:
        return _client
    try:
        from groq import Groq
        api_key = os.environ.get("GROQ_API_KEY", "")
        if not api_key or "your_new" in api_key:
            logger.warning("GROQ_API_KEY not set.")
            return None
        _client = Groq(api_key=api_key)
        _GROQ_OK = True
        logger.info("Groq client initialized.")
        return _client
    except Exception as e:
        logger.warning("Groq init failed: %s", e)
        return None


def is_groq_available() -> bool:
    return _get_client() is not None


def predict_disease_with_llm(
    patient_text: str,
    available_diseases: list[str],
    ml_top_predictions: list[tuple],
    conversation_history: list[dict] = None,
) -> dict:
    """
    Use Groq LLM as primary disease predictor with full conversation context.
    Returns {disease, confidence, reasoning, triage, followup_questions}.
    """
    client = _get_client()
    if not client:
        return {}

    ml_hints = ""
    if ml_top_predictions:
        ml_hints = "ML model suggests: " + ", ".join(
            f"{d} ({p*100:.0f}%)" for d, p in ml_top_predictions[:3]
        )

    diseases_sample = available_diseases[:80]

    system_prompt = f"""You are MedLex, a professional medical assistant.
Your job is to identify the most likely disease based on the patient's symptoms.
Available diseases: {', '.join(diseases_sample)}
{ml_hints}

Rules:
- Use the FULL conversation history to understand all symptoms mentioned
- Be medically accurate and consider context (activity, duration, severity, age)
- If symptoms clearly point to a disease, predict it confidently
- Only set needs_more_info=true if symptoms are completely non-specific
- Never suggest emergency triage (Call 999/A&E) with fewer than 3 clear symptoms
- followup_questions should be specific, practical questions a doctor would ask
  (e.g. "Do you have a fever?", "How long have you had this pain?", "Is the pain sharp or dull?")

Always return ONLY this JSON:
{{
  "disease": "exact disease name from the list",
  "confidence": 75,
  "reasoning": "brief medical reasoning",
  "triage": "See GP",
  "followup_questions": ["specific question 1", "specific question 2", "specific question 3"],
  "needs_more_info": false
}}"""

    # Build messages with full conversation history
    messages = [{"role": "system", "content": system_prompt}]

    if conversation_history:
        for msg in conversation_history[-6:]:  # last 6 turns for context
            role = "user" if msg.get("role") == "user" else "assistant"
            content = msg.get("content", "")
            if content and len(content) < 500:
                messages.append({"role": role, "content": content})

    messages.append({"role": "user", "content": f"Patient: {patient_text}"})

    try:
        response = client.chat.completions.create(
            model=GROQ_MODEL,
            messages=messages,
            temperature=0.1,
            max_tokens=400,
        )
        content = response.choices[0].message.content.strip()
        start = content.find("{")
        end = content.rfind("}") + 1
        if start >= 0 and end > start:
            result = json.loads(content[start:end])
            logger.debug("Groq predicted: %s (%.0f%%)", result.get("disease"), result.get("confidence", 0))
            return result
    except Exception as e:
        logger.warning("Groq disease prediction failed: %s", e)
    return {}


def extract_symptoms_with_llm(
    patient_text: str,
    canonical_symptoms: list[str],
    nlp_extracted: list[str],
) -> tuple[list[str], str]:
    """Extract symptoms and generate clinical text."""
    client = _get_client()
    if not client:
        return nlp_extracted, patient_text

    sample_symptoms = canonical_symptoms[:150]
    prompt = f"""Patient said: "{patient_text}"
NLP extracted: {nlp_extracted}

Map to canonical symptoms from: {sample_symptoms}
Also generate clinical text for disease matching.

Return JSON: {{"symptoms": ["sym1", "sym2"], "clinical_text": "clinical description"}}
Output:"""

    try:
        response = client.chat.completions.create(
            model=GROQ_MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.1,
            max_tokens=200,
        )
        content = response.choices[0].message.content.strip()
        start = content.find("{")
        end = content.rfind("}") + 1
        if start >= 0 and end > start:
            parsed = json.loads(content[start:end])
            symptoms = parsed.get("symptoms", [])
            clinical_text = parsed.get("clinical_text", patient_text)
            canonical_set = set(canonical_symptoms)
            valid = [s for s in symptoms if s in canonical_set]
            merged = list(set(nlp_extracted + valid))
            return merged, clinical_text
    except Exception as e:
        logger.warning("LLM symptom extraction failed: %s", e)
    return nlp_extracted, patient_text


def generate_medical_response(
    patient_text: str,
    disease: str,
    confidence: float,
    severity_level: str,
    description: str,
    precautions: list[str],
    confirmed_symptoms: list[str],
    alternatives: list[dict],
    is_emergency: bool,
    duration: str = "",
    needs_more_info: bool = False,
    reasoning: str = "",
    conversation_history: list[dict] = None,
    response_mode: str = "prediction",
) -> str:
    """Generate a natural, empathetic, interactive doctor-like response."""
    client = _get_client()
    if not client:
        return ""

    # Chat mode — patient answered a follow-up, no new symptoms
    # Just acknowledge and ask the next question naturally
    if response_mode == "chat":
        system = "You are MedLex, a warm medical assistant. Keep responses under 60 words. No markdown. Be conversational and caring like a doctor."
        user_msg = f"""Patient said: "{patient_text}"
This is a follow-up in an ongoing consultation about {disease}.
Write a short, warm acknowledgement of what they said (1 sentence), then ask ONE specific follow-up question relevant to {disease}.
Do NOT repeat the diagnosis or show precautions again. Keep it natural and brief."""

    # Done mode — patient said they're finished or max follow-ups reached
    elif response_mode == "done":
        system = "You are MedLex, a warm medical assistant. Keep responses under 80 words. No markdown."
        user_msg = f"""Patient said: "{patient_text}" — they are done sharing symptoms.
The diagnosis is {disease} ({confidence:.0f}% confidence, {severity_level} severity).
Write a warm closing message that:
1. Thanks them for sharing (1 sentence)
2. Summarises the key advice in 1-2 sentences
3. Reminds them to see a doctor
Do NOT ask any more questions."""
        messages = [{"role": "system", "content": system}]
        if conversation_history:
            for msg in conversation_history[-4:]:
                role = "user" if msg.get("role") == "user" else "assistant"
                content = msg.get("content", "")
                if content and len(content) < 300:
                    messages.append({"role": role, "content": content})
        messages.append({"role": "user", "content": user_msg})
        try:
            response = client.chat.completions.create(
                model=GROQ_MODEL, messages=messages, temperature=0.3, max_tokens=120,
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            logger.warning("Groq chat response failed: %s", e)
        return ""

    if needs_more_info:
        system = "You are MedLex, a warm and professional medical assistant. Keep responses under 100 words. No markdown."
        user_msg = f"""Patient said: "{patient_text}"
Symptoms are too vague to diagnose. Write an empathetic, conversational response that:
1. Acknowledges their concern warmly (1 sentence)
2. Asks 2-3 specific follow-up questions to narrow down the diagnosis
   (e.g. duration, location of pain, fever, other symptoms, age, any recent travel)
Do NOT mention any disease name. Be friendly and caring."""
    else:
        emergency_note = "EMERGENCY SITUATION: Start with 'Please call 102 or 108 immediately!'" if is_emergency else ""
        prec_text = ", ".join(precautions[:3]) if precautions else "rest and hydration"

        severity_advice = {
            "Mild": "Reassure them it's manageable at home with rest.",
            "Moderate": "Advise them to see a doctor within 24-48 hours.",
            "High": "Strongly advise them to visit a doctor or clinic today.",
            "Critical": "Urgently advise them to go to a hospital immediately.",
        }.get(severity_level, "Advise them to consult a doctor.")

        system = "You are MedLex, a warm, caring, and professional medical assistant. Keep responses under 150 words. No markdown, no bullet points. Write in a natural conversational tone like a caring doctor."
        user_msg = f"""{emergency_note}
Patient said: "{patient_text}"
Diagnosis: {disease} ({confidence:.0f}% confidence, {severity_level} severity)
Reasoning: {reasoning}
Duration: {duration or "not specified"}
Key precautions: {prec_text}
Severity advice: {severity_advice}

Write a warm, conversational doctor-like response that:
1. Empathizes genuinely (1 sentence)
2. Explains the likely condition in simple words (1-2 sentences)
3. Gives 2-3 specific first aid or home care steps they can do RIGHT NOW
4. Mentions one important warning sign to watch for
5. Gives the severity-appropriate advice about seeing a doctor
6. Asks ONE follow-up question to learn more about their condition
End with: "Always consult a qualified doctor for proper diagnosis and treatment." """

    messages = [{"role": "system", "content": system}]
    if conversation_history:
        for msg in conversation_history[-4:]:
            role = "user" if msg.get("role") == "user" else "assistant"
            content = msg.get("content", "")
            if content and len(content) < 300:
                messages.append({"role": role, "content": content})
    messages.append({"role": "user", "content": user_msg})

    try:
        response = client.chat.completions.create(
            model=GROQ_MODEL,
            messages=messages,
            temperature=0.3,
            max_tokens=300,
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        logger.warning("Groq response generation failed: %s", e)
        return ""
