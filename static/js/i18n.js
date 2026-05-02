/**
 * i18n.js — Hindi locale support for MedLex
 * Applies when navigator.language starts with 'hi'
 */

(function () {
  'use strict';

  const HINDI = {
    'Symptom Checker':    'लक्षण जाँचकर्ता',
    'Health Library':     'स्वास्थ्य पुस्तकालय',
    'Emergency':          'आपातकाल',
    'About':              'के बारे में',
    'Speak':              'बोलें',
    'Send':               'भेजें',
    'New Consultation':   'नई परामर्श',
    'Describe your symptoms...': 'अपने लक्षण बताएं...',
    'Health Assistant':   'स्वास्थ्य सहायक',
    'Accumulated Symptoms': 'संचित लक्षण',
    'Tips':               'सुझाव',
    'Confidence':         'विश्वास',
    'Precautions':        'सावधानियाँ',
    'Detected Symptoms':  'पहचाने गए लक्षण',
    'Other Possibilities':'अन्य संभावनाएं',
    'Download Report':    'रिपोर्ट डाउनलोड करें',
    'Listening…':         'सुन रहा है…',
  };

  function applyHindi() {
    // Text nodes
    document.querySelectorAll('[data-i18n]').forEach(el => {
      const key = el.getAttribute('data-i18n');
      if (HINDI[key]) el.textContent = HINDI[key];
    });

    // Placeholders
    document.querySelectorAll('[data-i18n-placeholder]').forEach(el => {
      const key = el.getAttribute('data-i18n-placeholder');
      if (HINDI[key]) el.placeholder = HINDI[key];
    });

    // Aria labels
    document.querySelectorAll('[data-i18n-aria]').forEach(el => {
      const key = el.getAttribute('data-i18n-aria');
      if (HINDI[key]) el.setAttribute('aria-label', HINDI[key]);
    });
  }

  if (navigator.language && navigator.language.startsWith('hi')) {
    if (document.readyState === 'loading') {
      document.addEventListener('DOMContentLoaded',
 applyHindi);
    } else {
      applyHindi();
    }
  }

  window.MedLexI18n = { apply: applyHindi, translations: HINDI };

})();
