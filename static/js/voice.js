/**
 * voice.js — Web Speech API integration for MedLex
 * Supports en-IN and en-US locales with graceful degradation.
 */

(function () {
  'use strict';

  const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
  const micBtn     = document.getElementById('mic-btn');
  const micBtnNav  = document.getElementById('mic-btn-nav');
  const input      = document.getElementById('symptom-input');
  const indicator  = document.getElementById('listening-indicator');
  const errorDiv   = document.getElementById('voice-error');

  // ── Graceful degradation ──────────────────────────────────────────────────
  if (!SpeechRecognition) {
    if (micBtn)    { micBtn.title = 'Voice input requires Chrome or Edge'; micBtn.style.opacity = '0.4'; }
    if (micBtnNav) { micBtnNav.title = 'Voice input requires Chrome or Edge'; micBtnNav.style.opacity = '0.4'; }
    showError('🎤 Voice input requires Chrome or Edge browser.');
    return;
  }

  // ── Setup recognition ─────────────────────────────────────────────────────
  let recognition = null;
  let isListening = false;

  function createRecognition() {
    const r = new SpeechRecognition();
    r.continuous      = false;
    r.interimResults  = false;
    r.maxAlternatives = 1;
    r.lang            = 'en-US';   // en-US is most reliable on Windows Chrome

    r.onstart = () => {
      isListening = true;
      if (micBtn)    micBtn.classList.add('listening');
      if (micBtnNav) micBtnNav.classList.add('listening');
      if (indicator) indicator.classList.remove('hidden');
      if (errorDiv)  errorDiv.classList.add('hidden');
    };

    r.onresult = (event) => {
      const transcript = event.results[0][0].transcript.trim();
      if (input) {
        input.value = transcript;
        input.dispatchEvent(new Event('input'));
      }
      stopListening();
      // Auto-submit via voice endpoint
      if (window.MedLexChat && typeof window.MedLexChat.submitVoice === 'function') {
        window.MedLexChat.submitVoice(transcript);
      }
    };

    r.onerror = (event) => {
      stopListening();
      const messages = {
        'no-speech':              '🎤 No speech detected. Please speak clearly and try again.',
        'network':                '🌐 Network error. Check your internet connection.',
        'not-allowed':            '🚫 Microphone blocked. Click the 🔒 icon in the address bar → allow microphone → refresh.',
        'audio-capture':          '🎤 No microphone found. Please connect a microphone.',
        'aborted':                '',
        'language-not-supported': '🌐 Language not supported — retrying with English (US).',
        'service-not-allowed':    '🚫 Speech service not allowed. Try refreshing the page.',
      };
      const msg = messages[event.error] || `Voice error: ${event.error}. Please try again.`;
      if (msg) showError(msg);
    };

    r.onend = () => stopListening();

    return r;
  }

  function showError(msg) {
    if (!errorDiv) return;
    errorDiv.textContent = msg;
    errorDiv.classList.remove('hidden');
    setTimeout(() => errorDiv.classList.add('hidden'), 6000);
  }

  function stopListening() {
    isListening = false;
    if (micBtn)    micBtn.classList.remove('listening');
    if (micBtnNav) micBtnNav.classList.remove('listening');
    if (indicator) indicator.classList.add('hidden');
  }

  function startListening() {
    if (isListening) {
      // Toggle off
      if (recognition) recognition.stop();
      stopListening();
      return;
    }

    // Request mic permission explicitly first
    navigator.mediaDevices.getUserMedia({ audio: true })
      .then(() => {
        // Permission granted — start recognition
        recognition = createRecognition();
        try {
          recognition.start();
        } catch (e) {
          showError('Could not start voice input. Please refresh and try again.');
          stopListening();
        }
      })
      .catch((err) => {
        if (err.name === 'NotAllowedError' || err.name === 'PermissionDeniedError') {
          showError('🚫 Microphone blocked. Click the 🔒 icon in the address bar → allow microphone → refresh the page.');
        } else if (err.name === 'NotFoundError') {
          showError('🎤 No microphone found. Please connect a microphone and try again.');
        } else {
          showError(`Microphone error: ${err.message}`);
        }
        stopListening();
      });
  }

  // ── Button listeners ──────────────────────────────────────────────────────
  if (micBtn)    micBtn.addEventListener('click',    startListening);
  if (micBtnNav) micBtnNav.addEventListener('click', startListening);

  // ── Expose for external use ───────────────────────────────────────────────
  window.MedLexVoice = { start: startListening };

})();
