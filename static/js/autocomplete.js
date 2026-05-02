/**
 * autocomplete.js — Symptom autocomplete for MedLex
 * Fetches /symptoms on load, fuzzy prefix-matches as user types.
 */

(function () {
  'use strict';

  const input    = document.getElementById('symptom-input');
  const dropdown = document.getElementById('autocomplete-dropdown');
  if (!input || !dropdown) return;

  let symptoms = window.MEDLEX_SYMPTOMS || [];
  let activeIdx = -1;

  // Fetch if not pre-loaded
  if (!symptoms.length) {
    fetch('/symptoms')
      .then(r => r.json())
      .then(data => { symptoms = data.symptoms || []; })
      .catch(() => {});
  }

  function normalize(s) {
    return s.toLowerCase().replace(/_/g, ' ');
  }

  function match(query, symptom) {
    const q = query.toLowerCase().trim();
    const s = normalize(symptom);
    return s.includes(q) || symptom.toLowerCase().includes(q);
  }

  function renderDropdown(query) {
    if (!query || query.length < 2) { hideDropdown(); return; }
    const results = symptoms.filter(s => match(query, s)).slice(0, 8);
    if (!results.length) { hideDropdown(); return; }

    dropdown.innerHTML = '';
    activeIdx = -1;
    results.forEach((sym, i) => {
      const item = document.createElement('div');
      item.className = 'autocomplete-item';
      item.setAttribute('role', 'option');
      item.setAttribute('aria-selected', 'false');
      item.textContent = normalize(sym);
      item.dataset.value = sym;
      item.addEventListener('mousedown', (e) => {
        e.preventDefault();
        insertSymptom(sym);
      });
      dropdown.appendChild(item);
    });
    dropdown.classList.remove('hidden');
  }

  function hideDropdown() {
    dropdown.classList.add('hidden');
    dropdown.innerHTML = '';
    activeIdx = -1;
  }

  function insertSymptom(sym) {
    const readable = normalize(sym);
    const current  = input.value;
    // Append to existing text
    const words = current.split(/[\s,]+/);
    words[words.length - 1] = readable;
    input.value = words.join(' ') + ' ';
    input.dispatchEvent(new Event('input'));
    hideDropdown();
    input.focus();
  }

  // ── Input handler ─────────────────────────────────────────────────────────
  input.addEventListener('input', () => {
    const words = input.value.split(/[\s,]+/);
    const lastWord = words[words.length - 1];
    renderDropdown(lastWord);
  });

  // ── Keyboard navigation ───────────────────────────────────────────────────
  input.addEventListener('keydown', (e) => {
    const items = dropdown.querySelectorAll('.autocomplete-item');
    if (!items.length) return;

    if (e.key === 'ArrowDown') {
      e.preventDefault();
      activeIdx = Math.min(activeIdx + 1, items.length - 1);
      updateActive(items);
    } else if (e.key === 'ArrowUp') {
      e.preventDefault();
      activeIdx = Math.max(activeIdx - 1, -1);
      updateActive(items);
    } else if (e.key === 'Enter' && activeIdx >= 0) {
      e.preventDefault();
      insertSymptom(items[activeIdx].dataset.value);
    } else if (e.key === 'Escape') {
      hideDropdown();
    }
  });

  function updateActive(items) {
    items.forEach((item, i) => {
      item.classList.toggle('active', i === activeIdx);
      item.setAttribute('aria-selected', i === activeIdx ? 'true' : 'false');
    });
    if (activeIdx >= 0) items[activeIdx].scrollIntoView({ block: 'nearest' });
  }

  // ── Close on outside click ────────────────────────────────────────────────
  document.addEventListener('click', (e) => {
    if (!input.contains(e.target) && !dropdown.contains(e.target)) hideDropdown();
  });

})();
