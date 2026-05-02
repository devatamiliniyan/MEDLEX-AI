/**
 * chat.js — Chat interface logic for MedLex
 * Handles form submission, result rendering, session management.
 */

(function () {
  'use strict';

  const chatMessages   = document.getElementById('chat-messages');
  const input          = document.getElementById('symptom-input');
  const sendBtn        = document.getElementById('send-btn');
  const charCount      = document.getElementById('char-count');
  const newConsultBtn  = document.getElementById('new-consultation-btn');
  const symptomSummary = document.getElementById('symptom-summary');
  const chipsSidebar   = document.getElementById('symptom-chips-sidebar');
  const wellnessText   = document.getElementById('wellness-text');

  let turnCount = 0;

  const WELLNESS_TIPS = [
    "Stay hydrated — drink at least 8 glasses of water daily.",
    "Get 7–9 hours of sleep to support your immune system.",
    "Regular exercise reduces risk of chronic diseases.",
    "Eat a balanced diet rich in fruits and vegetables.",
    "Manage stress through meditation or deep breathing.",
    "Wash hands frequently to prevent infections.",
    "Schedule regular health check-ups with your doctor.",
    "Avoid smoking and limit alcohol consumption.",
    "Maintain a healthy weight through diet and exercise.",
    "Stay up to date with recommended vaccinations.",
  ];

  // Rotate wellness tip
  if (wellnessText) {
    wellnessText.textContent = WELLNESS_TIPS[Math.floor(Math.random() * WELLNESS_TIPS.length)];
  }

  // ── Character counter ─────────────────────────────────────────────────────
  if (input && charCount) {
    input.addEventListener('input', () => {
      charCount.textContent = `${input.value.length} / 2000`;
      charCount.style.color = input.value.length > 1800 ? 'var(--danger)' : '';
    });
  }

  // ── Send on Enter (Shift+Enter = newline) ─────────────────────────────────
  if (input) {
    input.addEventListener('keydown', (e) => {
      if (e.key === 'Enter' && !e.shiftKey) {
        e.preventDefault();
        submitText();
      }
    });
  }

  if (sendBtn) sendBtn.addEventListener('click', submitText);

  // ── New consultation ──────────────────────────────────────────────────────
  if (newConsultBtn) {
    newConsultBtn.addEventListener('click', () => {
      fetch('/session/reset', { method: 'POST' })
        .then(() => {
          turnCount = 0;
          chatMessages.innerHTML = '';
          appendAIMessage('Session cleared. Starting a new consultation. Please describe your symptoms.');
          if (symptomSummary) symptomSummary.classList.add('hidden');
          if (chipsSidebar) chipsSidebar.innerHTML = '';
          if (input) input.value = '';
        })
        .catch(() => appendAIMessage('Could not reset session. Please refresh the page.'));
    });
  }

  // ── Submit text ───────────────────────────────────────────────────────────
  function submitText() {
    const text = input ? input.value.trim() : '';
    if (!text) return;
    sendToBackend(text, '/predict', { text });
  }

  // ── Submit voice (called from voice.js) ───────────────────────────────────
  function submitVoice(transcript) {
    if (!transcript) return;
    sendToBackend(transcript, '/voice', { audio_text: transcript });
  }

  // ── Core send function ────────────────────────────────────────────────────
  function sendToBackend(displayText, endpoint, body) {
    appendUserMessage(displayText);
    if (input) input.value = '';
    if (charCount) charCount.textContent = '0 / 2000';
    if (sendBtn) sendBtn.disabled = true;

    const typingId = appendTypingIndicator();

    fetch(endpoint, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    })
      .then(r => r.json())
      .then(data => {
        removeTypingIndicator(typingId);
        if (sendBtn) sendBtn.disabled = false;

        if (data.session_expired) {
          appendSessionExpired();
          return;
        }
        renderResponse(data);
        turnCount++;
        updateSymptomSummary(data);
        rotateWellnessTip(data.disease);
        // Post follow-up questions as separate chat message
        if (data.followup_questions && data.followup_questions.length) {
          setTimeout(() => postFollowUpMessage(data.followup_questions), 800);
        }
      })
      .catch(err => {
        removeTypingIndicator(typingId);
        if (sendBtn) sendBtn.disabled = false;
        appendAIMessage('⚠️ Could not reach the server. Please check your connection and try again.');
      });
  }

  // ── Render full response ──────────────────────────────────────────────────
  function renderResponse(data) {
    const wrapper = document.createElement('div');
    wrapper.className = 'message ai-message';

    const avatar = document.createElement('div');
    avatar.className = 'message-avatar ai-avatar-img';
    avatar.innerHTML = '<img src="/static/icons/toji.jpg" alt="MedLex" onerror="this.parentElement.textContent=\'🤖\'">';

    const bubble = document.createElement('div');
    bubble.className = 'message-bubble ai-bubble';

    // Always show full result card — no chat/done mode suppression
    // PREDICTION MODE — full result card
    console.log('MedLex response_mode:', data.response_mode, '— showing full result card');

    // Sequence insight (BiLSTM progression detection)
    if (data.sequence_insight) {
      const si = document.createElement('div');
      si.style.cssText = 'background:#FFF3E0;border-left:3px solid #F57F17;padding:.6rem .9rem;border-radius:6px;margin-bottom:.75rem;font-size:.85rem;color:#E65100;font-weight:600;';
      si.textContent = data.sequence_insight;
      bubble.appendChild(si);
    }

    // Empathy prefix OR LLM response
    if (data.llm_response) {
      const llm = document.createElement('p');
      llm.className = 'llm-response';
      llm.textContent = data.llm_response;
      bubble.appendChild(llm);
    } else if (data.empathy_prefix) {
      const ep = document.createElement('p');
      ep.className = 'empathy-prefix';
      ep.textContent = data.empathy_prefix;
      bubble.appendChild(ep);
    }

    // Emergency banner
    if (data.emergency && data.emergency_contacts && data.emergency_contacts.length) {
      bubble.appendChild(buildEmergencyBanner(data.emergency_contacts));
    }

    // Result card — always show if we have a disease name
    const skipDiseases = ['Please describe your symptoms', 'General Health Concern'];
    if (data.disease && !skipDiseases.includes(data.disease)) {
      bubble.appendChild(buildResultCard(data));

      // Hospital suggestion severity gate
      // Also check disease-level overrides — self-limiting diseases never show hospital prompt
      const MILD_DISEASE_OVERRIDES = new Set([
        'Gastroenteritis', 'Common Cold', 'Influenza', 'Allergy', 'Drug Reaction',
        'Chicken pox', 'Impetigo', 'Acne', 'Psoriasis', 'Fungal infection',
        'Dimorphic Hemorrhoids (Piles)', 'Cervical spondylosis', 'Hypoglycemia',
        'Migraine', 'Osteoarthritis', 'Arthritis', 'Vertigo', 'Hypothyroidism',
        'Hyperthyroidism', 'GERD', 'Peptic ulcer disease', 'Urinary tract infection',
      ]);
      const diseaseOverride = MILD_DISEASE_OVERRIDES.has(data.disease);
      const sev = diseaseOverride ? 'mild' : (data.severity_level || 'Mild').toLowerCase();

      if (sev === 'mild') {
        bubble.appendChild(buildPassiveClinicButton(data.severity_level));
      } else if (['moderate', 'high', 'critical'].includes(sev)) {
        bubble.appendChild(buildLocationPrompt(data.severity_level, bubble));
      }
    } else {
      const msg = document.createElement('p');
      msg.textContent = data.blocked_reason || "I couldn't detect specific symptoms. Could you describe what you're feeling in more detail? For example: 'I have a headache and fever since yesterday.'";
      bubble.appendChild(msg);
    }

    wrapper.appendChild(avatar);
    wrapper.appendChild(bubble);
    chatMessages.appendChild(wrapper);
    scrollToBottom();
  }

  // ── Emergency banner ──────────────────────────────────────────────────────
  function buildEmergencyBanner(contacts) {
    const banner = document.createElement('div');
    banner.className = 'emergency-banner';
    banner.setAttribute('role', 'alert');
    banner.innerHTML = '<h3>🚨 Emergency Detected — Seek Immediate Help</h3>';
    const list = document.createElement('div');
    list.className = 'emergency-contacts-list';
    contacts.forEach(c => {
      const chip = document.createElement('span');
      chip.className = 'emergency-contact-chip';
      chip.textContent = `${c.label}: ${c.number}`;
      list.appendChild(chip);
    });
    banner.appendChild(list);
    return banner;
  }

  // ── Result card ───────────────────────────────────────────────────────────
  function buildResultCard(data) {
    const card = document.createElement('div');
    card.className = 'result-card';
    card.dataset.result = JSON.stringify(data);

    // Header
    const header = document.createElement('div');
    header.className = 'result-header';
    const title = document.createElement('h2');
    title.className = 'result-disease-name';
    title.textContent = data.disease;
    const badge = document.createElement('span');
    badge.className = `severity-badge severity-${(data.severity_level || 'mild').toLowerCase()}`;
    badge.textContent = `${data.severity_emoji || ''} ${data.severity_level || 'Mild'}`;
    header.appendChild(title);
    header.appendChild(badge);
    card.appendChild(header);

    // Confidence bar
    const confSection = document.createElement('div');
    confSection.className = 'confidence-section';
    const confLabel = document.createElement('div');
    confLabel.className = 'confidence-label';
    confLabel.innerHTML = `<span>Confidence</span><span>${data.confidence || 0}%</span>`;
    const track = document.createElement('div');
    track.className = 'confidence-bar-track';
    const fill = document.createElement('div');
    fill.className = 'confidence-bar-fill';
    fill.style.width = '0%';
    track.appendChild(fill);
    confSection.appendChild(confLabel);
    confSection.appendChild(track);
    card.appendChild(confSection);
    setTimeout(() => { fill.style.width = `${Math.min(data.confidence || 0, 100)}%`; }, 50);

    // Description
    if (data.description) {
      const desc = document.createElement('p');
      desc.className = 'result-description';
      desc.textContent = data.description;
      card.appendChild(desc);
    }

    // Precautions
    if (data.precautions && data.precautions.length) {
      const precSection = document.createElement('div');
      precSection.className = 'precautions-section';
      precSection.innerHTML = '<h4>🛡️ Precautions</h4>';
      const grid = document.createElement('div');
      grid.className = 'precautions-grid';
      data.precautions.forEach(p => {
        if (!p || p === 'nan') return;
        const item = document.createElement('div');
        item.className = 'precaution-item';
        item.textContent = p;
        grid.appendChild(item);
      });
      precSection.appendChild(grid);
      card.appendChild(precSection);
    }

    // Confirmed symptoms
    if (data.confirmed_symptoms && data.confirmed_symptoms.length) {
      const symSection = document.createElement('div');
      symSection.className = 'symptoms-section';
      symSection.innerHTML = '<h4>🔍 Detected Symptoms</h4>';
      const chipList = document.createElement('div');
      chipList.className = 'chip-list';
      data.confirmed_symptoms.forEach(s => {
        const chip = document.createElement('span');
        chip.className = 'chip chip-confirmed';
        chip.textContent = s.symptom.replace(/_/g, ' ');
        chipList.appendChild(chip);
      });
      data.negated_symptoms && data.negated_symptoms.forEach(s => {
        const chip = document.createElement('span');
        chip.className = 'chip chip-negated';
        chip.textContent = s.symptom.replace(/_/g, ' ');
        chipList.appendChild(chip);
      });
      symSection.appendChild(chipList);
      card.appendChild(symSection);
    }

    // Alternatives
    if (data.alternatives && data.alternatives.length) {
      const altSection = document.createElement('div');
      altSection.className = 'alternatives-section';
      altSection.innerHTML = '<h4>🔄 Other Possibilities</h4>';
      data.alternatives.forEach(a => {
        const item = document.createElement('div');
        item.className = 'alt-item';
        item.innerHTML = `<span>${a.disease}</span><span class="alt-confidence">${a.confidence}%</span>`;
        altSection.appendChild(item);
      });
      card.appendChild(altSection);
    }

    // Triage recommendation
    if (data.triage_recommendation && data.triage_recommendation !== 'See GP') {
      const triage = document.createElement('div');
      triage.style.cssText = `background:${data.triage_color || '#1565C0'}22;border-left:3px solid ${data.triage_color || '#1565C0'};padding:.5rem .75rem;border-radius:6px;margin-bottom:.75rem;font-size:.88rem;font-weight:700;color:${data.triage_color || '#1565C0'};`;
      const icons = {'Call 999':'🚑','A&E':'🏥','See GP':'👨‍⚕️','Self-care':'🏠','Pharmacist':'💊'};
      triage.textContent = `${icons[data.triage_recommendation] || '🏥'} Triage: ${data.triage_recommendation}`;
      card.appendChild(triage);
    }

    // ICD-10 and body system
    if (data.icd10 || data.body_system) {
      const meta = document.createElement('p');
      meta.style.cssText = 'font-size:.78rem;color:var(--text-muted);margin-bottom:.5rem;';
      meta.textContent = [data.icd10 ? `ICD-10: ${data.icd10}` : '', data.body_system ? `System: ${data.body_system}` : ''].filter(Boolean).join(' | ');
      card.appendChild(meta);
    }

    // Duration
    if (data.symptom_duration) {
      const dur = document.createElement('p');
      dur.style.cssText = 'font-size:.82rem;color:var(--text-muted);margin-bottom:.75rem;';
      dur.textContent = `⏱️ Duration: ${data.symptom_duration}`;
      card.appendChild(dur);
    }

    // Follow-up questions — removed from card, posted as separate chat message below
    // (see postFollowUpMessage called after renderResponse)

    // Red flags
    if (data.red_flags && data.red_flags.length) {
      const rf = document.createElement('div');
      rf.style.cssText = 'background:#FFEBEE;border-radius:8px;padding:.6rem 1rem;margin-bottom:.75rem;';
      rf.innerHTML = `<strong style="font-size:.83rem;color:#B71C1C;">⚠️ Red Flags — Seek immediate help if:</strong><p style="font-size:.82rem;color:#C62828;margin-top:.3rem;">${data.red_flags.join(' · ')}</p>`;
      card.appendChild(rf);
    }

    // Low confidence note
    if (data.confidence < 40 && !data.blocked_reason) {
      const note = document.createElement('p');
      note.style.cssText = 'font-size:.82rem;color:var(--warning);background:#FFF8E1;padding:.5rem .75rem;border-radius:6px;margin-bottom:.75rem;';
      note.textContent = '💡 Tip: Describe more symptoms for a more accurate prediction. For example, mention duration, severity, or other symptoms you have.';
      card.appendChild(note);
    }

    // Download button
    const dlBtn = document.createElement('button');
    dlBtn.className = 'btn-download-report';
    dlBtn.setAttribute('aria-label', 'Download consultation report as PDF');
    dlBtn.innerHTML = '📄 Download Report';
    dlBtn.addEventListener('click', () => {
      if (window.MedLexPDF && typeof window.MedLexPDF.generate === 'function') {
        window.MedLexPDF.generate(data);
      }
    });
    card.appendChild(dlBtn);

    return card;
  }

  // ── Hospital suggestion UI ───────────────────────────────────────────────

  function buildPassiveClinicButton(severityLevel) {
    const wrapper = document.createElement('div');
    wrapper.className = 'hospital-passive-btn-wrapper';
    wrapper.style.cssText = 'margin-top:.75rem;padding-top:.75rem;border-top:1px solid #e0e0e0;';

    const btn = document.createElement('button');
    btn.className = 'btn-passive-clinic';
    btn.setAttribute('aria-label', 'Search for nearby clinics');
    btn.style.cssText = 'background:none;border:none;color:#00ACC1;font-size:.88rem;cursor:pointer;text-decoration:underline;padding:0;';
    btn.textContent = '🏥 Looking for a doctor? Search nearby clinics.';

    btn.addEventListener('click', () => {
      wrapper.innerHTML = '';
      wrapper.appendChild(buildLocationPrompt('Mild', wrapper, true));
    });

    wrapper.appendChild(btn);
    return wrapper;
  }

  function buildLocationPrompt(severityLevel, container, isClinicSearch) {
    const section = document.createElement('div');
    section.className = 'hospital-location-prompt';
    section.style.cssText = 'margin-top:.75rem;padding:.75rem;background:#E3F2FD;border-radius:8px;border-left:3px solid #1565C0;';

    const sevLower = (severityLevel || 'Mild').toLowerCase();
    const headingText = isClinicSearch
      ? '🏥 Would you like to find nearby clinics or doctors?'
      : sevLower === 'mild'
        ? '🏥 Would you like to find nearby clinics?'
        : `🏥 Your condition is assessed as ${severityLevel} severity. Would you like to find nearby hospitals?`;

    const heading = document.createElement('p');
    heading.style.cssText = 'font-weight:600;font-size:.9rem;color:#1565C0;margin-bottom:.6rem;';
    heading.textContent = headingText;
    section.appendChild(heading);

    // Privacy notice
    const privacy = document.createElement('p');
    privacy.style.cssText = 'font-size:.75rem;color:#546E7A;margin-bottom:.6rem;';
    privacy.textContent = '🔒 Your location is used only to find nearby hospitals and is not stored.';
    section.appendChild(privacy);

    // Text input row
    const inputRow = document.createElement('div');
    inputRow.style.cssText = 'display:flex;gap:.5rem;margin-bottom:.5rem;flex-wrap:wrap;';

    const locInput = document.createElement('input');
    locInput.type = 'text';
    locInput.placeholder = 'Enter city or address…';
    locInput.maxLength = 200;
    locInput.setAttribute('aria-label', 'Enter your location to find nearby hospitals');
    locInput.style.cssText = 'flex:1;min-width:160px;padding:.45rem .7rem;border:1px solid #90CAF9;border-radius:6px;font-size:.88rem;';

    const searchBtn = document.createElement('button');
    searchBtn.textContent = 'Search';
    searchBtn.setAttribute('aria-label', 'Search for nearby hospitals');
    searchBtn.style.cssText = 'padding:.45rem .9rem;background:#1565C0;color:#fff;border:none;border-radius:6px;cursor:pointer;font-size:.88rem;white-space:nowrap;';

    inputRow.appendChild(locInput);
    inputRow.appendChild(searchBtn);

    // GPS button
    const gpsBtn = document.createElement('button');
    gpsBtn.textContent = '📍 Use My Location';
    gpsBtn.setAttribute('aria-label', 'Use device GPS to find nearby hospitals');
    gpsBtn.style.cssText = 'padding:.4rem .8rem;background:#00ACC1;color:#fff;border:none;border-radius:6px;cursor:pointer;font-size:.85rem;';

    if (!navigator.geolocation) {
      gpsBtn.style.display = 'none';
    }

    inputRow.appendChild(gpsBtn);
    section.appendChild(inputRow);

    // Loading indicator (hidden initially)
    const loader = document.createElement('div');
    loader.style.cssText = 'display:none;font-size:.85rem;color:#1565C0;margin-top:.4rem;';
    loader.textContent = '⏳ Searching for hospitals…';
    section.appendChild(loader);

    // Error message area
    const errorMsg = document.createElement('p');
    errorMsg.style.cssText = 'display:none;font-size:.83rem;color:#B71C1C;margin-top:.4rem;';
    section.appendChild(errorMsg);

    function showError(msg) {
      errorMsg.textContent = msg;
      errorMsg.style.display = 'block';
      loader.style.display = 'none';
    }

    function doSearch(payload) {
      loader.style.display = 'block';
      errorMsg.style.display = 'none';
      searchBtn.disabled = true;
      gpsBtn.disabled = true;

      fetch('/hospitals/nearby', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      })
        .then(r => r.json())
        .then(data => {
          loader.style.display = 'none';
          if (data.error) {
            const msgs = {
              location_not_found: 'Location not found. Please try a more specific address or city name.',
              geocode_timeout: 'Location service is temporarily unavailable. Please try again.',
            };
            showError(msgs[data.error] || 'Could not retrieve hospital data. Please try again.');
            searchBtn.disabled = false;
            gpsBtn.disabled = false;
            return;
          }
          // Replace the prompt section with the hospital panel
          const panel = buildHospitalPanel(data, severityLevel);
          section.replaceWith(panel);
          scrollToBottom();
        })
        .catch(() => {
          showError('Could not reach the server. Please check your connection and try again.');
          searchBtn.disabled = false;
          gpsBtn.disabled = false;
        });
    }

    searchBtn.addEventListener('click', () => {
      const loc = locInput.value.trim();
      if (!loc) { showError('Please enter a location.'); return; }
      const payload = { location: loc, severity: severityLevel };
      if (isClinicSearch) payload.force_clinic = true;
      doSearch(payload);
    });

    locInput.addEventListener('keydown', (e) => {
      if (e.key === 'Enter') { searchBtn.click(); }
    });

    gpsBtn.addEventListener('click', () => {
      navigator.geolocation.getCurrentPosition(
        (pos) => {
          const payload = { lat: pos.coords.latitude, lng: pos.coords.longitude, severity: severityLevel };
          if (isClinicSearch) payload.force_clinic = true;
          doSearch(payload);
        },
        (err) => {
          const msgs = {
            1: 'Location access denied. Please type your location instead.',
            2: 'Location unavailable. Please type your location instead.',
            3: 'Location request timed out. Please type your location instead.',
          };
          showError(msgs[err.code] || 'Could not get your location. Please type it instead.');
        },
        { timeout: 10000 }
      );
    });

    return section;
  }

  function buildHospitalPanel(data, severityLevel) {
    const panel = document.createElement('div');
    panel.className = 'hospital-panel';
    panel.style.cssText = 'margin-top:.75rem;padding:.75rem;background:#F1F8E9;border-radius:8px;border-left:3px solid #2E7D32;';
    // Store severity so "Change Location" can re-open the prompt
    panel._severity = severityLevel || data._severity || 'Moderate';
    panel._isClinicSearch = data.is_clinic_search || false;

    // Header
    const header = document.createElement('h4');
    header.style.cssText = 'font-size:.92rem;color:#2E7D32;margin-bottom:.6rem;';
    const placeLabel = data.is_clinic_search ? 'Clinics' : 'Hospitals';
    header.textContent = data.search_location
      ? `🏥 ${placeLabel} near ${data.search_location} within ${data.search_radius_km} km`
      : `🏥 Nearby ${placeLabel}`;
    panel.appendChild(header);

    // Fallback notice
    if (data.fallback_used) {
      const notice = document.createElement('p');
      notice.style.cssText = 'font-size:.78rem;color:#F57F17;background:#FFF8E1;padding:.35rem .6rem;border-radius:4px;margin-bottom:.6rem;';
      notice.textContent = '⚠️ Live hospital data unavailable — showing sample results.';
      panel.appendChild(notice);
    }

    // Zero results
    if (!data.hospitals || data.hospitals.length === 0) {
      const noResult = document.createElement('p');
      noResult.style.cssText = 'font-size:.85rem;color:#546E7A;margin-bottom:.5rem;';
      const placeWord = data.is_clinic_search ? 'clinics or doctors' : 'hospitals';
      noResult.textContent = `No ${placeWord} found within ${data.search_radius_km || 10} km of your location. Try a different location or increase the search area.`;
      panel.appendChild(noResult);

      if (data.zero_results) {
        const widerBtn = document.createElement('button');
        widerBtn.textContent = '🔍 Search wider (10 km)';
        widerBtn.setAttribute('aria-label', 'Search for hospitals within 10 km');
        widerBtn.style.cssText = 'padding:.4rem .8rem;background:#1565C0;color:#fff;border:none;border-radius:6px;cursor:pointer;font-size:.83rem;';
        widerBtn.addEventListener('click', () => {
          const payload = panel._searchPayload || {};
          payload.radius_km = 10;
          fetch('/hospitals/nearby', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(payload),
          })
            .then(r => r.json())
            .then(newData => {
              newData._severity = panel._severity;
              const newPanel = buildHospitalPanel(newData, panel._severity);
              panel.replaceWith(newPanel);
              scrollToBottom();
            })
            .catch(() => {
              widerBtn.textContent = '⚠️ Could not search. Please try again.';
            });
        });
        panel.appendChild(widerBtn);
      }

      // Change location link even on zero results
      panel.appendChild(_buildChangeLocationBtn(panel));
      return panel;
    }

    // Hospital cards
    data.hospitals.forEach(h => {
      const card = document.createElement('div');
      card.className = 'hospital-card';
      card.setAttribute('aria-label', `Hospital: ${h.name}`);
      card.style.cssText = 'background:#fff;border-radius:6px;padding:.6rem .8rem;margin-bottom:.5rem;box-shadow:0 1px 3px rgba(0,0,0,.08);';

      const nameEl = document.createElement('div');
      nameEl.style.cssText = 'font-weight:700;font-size:.9rem;color:#1B5E20;margin-bottom:.2rem;';
      nameEl.textContent = h.name;
      card.appendChild(nameEl);

      const addrEl = document.createElement('div');
      addrEl.style.cssText = 'font-size:.82rem;color:#546E7A;margin-bottom:.3rem;';
      addrEl.textContent = `📍 ${h.address}`;
      card.appendChild(addrEl);

      const distEl = document.createElement('div');
      distEl.style.cssText = 'font-size:.82rem;color:#37474F;margin-bottom:.4rem;';
      distEl.textContent = `📏 ${h.distance_km} km away`;
      card.appendChild(distEl);

      // Action links row
      const actions = document.createElement('div');
      actions.style.cssText = 'display:flex;gap:.6rem;flex-wrap:wrap;';

      const dirLink = document.createElement('a');
      dirLink.href = h.directions_url;
      dirLink.target = '_blank';
      dirLink.rel = 'noopener noreferrer';
      dirLink.setAttribute('aria-label', `Get directions to ${h.name}`);
      dirLink.style.cssText = 'font-size:.82rem;color:#1565C0;text-decoration:none;background:#E3F2FD;padding:.25rem .55rem;border-radius:4px;';
      dirLink.textContent = '🗺️ Get Directions';
      actions.appendChild(dirLink);

      if (h.phone) {
        const callLink = document.createElement('a');
        callLink.href = `tel:${h.phone}`;
        callLink.setAttribute('aria-label', `Call ${h.name}`);
        callLink.style.cssText = 'font-size:.82rem;color:#2E7D32;text-decoration:none;background:#E8F5E9;padding:.25rem .55rem;border-radius:4px;';
        callLink.textContent = `📞 Call Hospital`;
        actions.appendChild(callLink);
      }

      card.appendChild(actions);
      panel.appendChild(card);
    });

    // ── Change Location button ─────────────────────────────────────────────
    panel.appendChild(_buildChangeLocationBtn(panel));

    return panel;
  }

  function _buildChangeLocationBtn(panel) {
    const changeBtn = document.createElement('button');
    changeBtn.textContent = '📍 Change Location';
    changeBtn.setAttribute('aria-label', 'Search hospitals at a different location');
    changeBtn.style.cssText = 'margin-top:.6rem;background:none;border:1px solid #90CAF9;color:#1565C0;font-size:.82rem;padding:.3rem .7rem;border-radius:6px;cursor:pointer;';
    changeBtn.addEventListener('click', () => {
      const sev = panel._severity || 'Moderate';
      const isClinic = panel._isClinicSearch || false;
      const newPrompt = buildLocationPrompt(sev, null, isClinic);
      panel.replaceWith(newPrompt);
      scrollToBottom();
    });
    return changeBtn;
  }

  // ── Follow-up message (separate conversational bubble) ───────────────────
  function postFollowUpMessage(questions) {
    const wrapper = document.createElement('div');
    wrapper.className = 'message ai-message';

    const avatar = document.createElement('div');
    avatar.className = 'message-avatar ai-avatar-img';
    avatar.innerHTML = '<img src="/static/icons/toji.jpg" alt="MedLex" onerror="this.parentElement.textContent=\'🤖\'">';

    const bubble = document.createElement('div');
    bubble.className = 'message-bubble ai-bubble';
    bubble.style.cssText = 'max-width:85%;';

    const intro = document.createElement('p');
    intro.style.cssText = 'font-size:.9rem;color:#1565C0;font-weight:600;margin-bottom:.6rem;';
    intro.textContent = '💬 To help me understand better, could you answer a few questions?';
    bubble.appendChild(intro);

    // Quick-reply chips for each question
    const chipRow = document.createElement('div');
    chipRow.style.cssText = 'display:flex;flex-direction:column;gap:.45rem;';

    questions.forEach((q, i) => {
      const chip = document.createElement('button');
      chip.style.cssText = [
        'text-align:left;background:#E3F2FD;border:1px solid #90CAF9;',
        'color:#1565C0;border-radius:20px;padding:.4rem .9rem;',
        'font-size:.85rem;cursor:pointer;transition:background .15s;',
        'white-space:normal;line-height:1.4;',
      ].join('');
      chip.textContent = q;
      chip.setAttribute('aria-label', `Answer: ${q}`);

      chip.addEventListener('mouseenter', () => { chip.style.background = '#BBDEFB'; });
      chip.addEventListener('mouseleave', () => { chip.style.background = '#E3F2FD'; });

      chip.addEventListener('click', () => {
        // Fill input and send
        const inp = document.getElementById('symptom-input');
        if (inp) {
          inp.value = q;
          inp.focus();
          // Auto-send after brief moment so user sees it
          setTimeout(() => {
            const sendB = document.getElementById('send-btn');
            if (sendB) sendB.click();
          }, 150);
        }
        // Dim all chips after one is selected
        chipRow.querySelectorAll('button').forEach(b => {
          b.style.opacity = '0.5';
          b.disabled = true;
        });
      });

      chipRow.appendChild(chip);
    });

    bubble.appendChild(chipRow);

    const hint = document.createElement('p');
    hint.style.cssText = 'font-size:.75rem;color:#90A4AE;margin-top:.5rem;';
    hint.textContent = 'Tap a question to answer it, or type your own response below.';
    bubble.appendChild(hint);

    wrapper.appendChild(avatar);
    wrapper.appendChild(bubble);
    chatMessages.appendChild(wrapper);
    scrollToBottom();
  }

  // ── Helpers ───────────────────────────────────────────────────────────────
  function appendUserMessage(text) {
    const wrapper = document.createElement('div');
    wrapper.className = 'message user-message';
    wrapper.innerHTML = `
      <div class="message-avatar">👤</div>
      <div class="message-bubble user-bubble">${escapeHtml(text)}</div>`;
    chatMessages.appendChild(wrapper);
    scrollToBottom();
  }

  function appendAIMessage(text) {
    const wrapper = document.createElement('div');
    wrapper.className = 'message ai-message';
    wrapper.innerHTML = `
      <div class="message-avatar ai-avatar-img"><img src="/static/icons/toji.jpg" alt="MedLex" onerror="this.parentElement.textContent='🤖'"></div>
      <div class="message-bubble ai-bubble"><p>${escapeHtml(text)}</p></div>`;
    chatMessages.appendChild(wrapper);
    scrollToBottom();
  }

  function appendTypingIndicator() {
    const id = 'typing-' + Date.now();
    const wrapper = document.createElement('div');
    wrapper.className = 'message ai-message';
    wrapper.id = id;
    wrapper.innerHTML = `
      <div class="message-avatar ai-avatar-img"><img src="/static/icons/toji.jpg" alt="MedLex" onerror="this.parentElement.textContent='🤖'"></div>
      <div class="message-bubble ai-bubble">
        <div class="typing-indicator">
          <div class="typing-dot"></div>
          <div class="typing-dot"></div>
          <div class="typing-dot"></div>
        </div>
      </div>`;
    chatMessages.appendChild(wrapper);
    scrollToBottom();
    return id;
  }

  function removeTypingIndicator(id) {
    const el = document.getElementById(id);
    if (el) el.remove();
  }

  function appendSessionExpired() {
    const wrapper = document.createElement('div');
    wrapper.className = 'message ai-message';
    wrapper.innerHTML = `
      <div class="message-avatar">🤖</div>
      <div class="message-bubble ai-bubble">
        <div class="session-expired-notice">⏰ Your session has expired. Starting a new consultation.</div>
      </div>`;
    chatMessages.appendChild(wrapper);
    scrollToBottom();
  }

  function updateSymptomSummary(data) {
    if (!symptomSummary || !chipsSidebar) return;
    if (turnCount >= 2 && data.confirmed_symptoms && data.confirmed_symptoms.length) {
      symptomSummary.classList.remove('hidden');
      chipsSidebar.innerHTML = '';
      data.confirmed_symptoms.forEach(s => {
        const chip = document.createElement('span');
        chip.className = 'chip chip-symptom';
        chip.textContent = s.symptom.replace(/_/g, ' ');
        chipsSidebar.appendChild(chip);
      });
    }
  }

  function rotateWellnessTip(disease) {
    if (!wellnessText || !disease) return;
    const tip = WELLNESS_TIPS[Math.floor(Math.random() * WELLNESS_TIPS.length)];
    wellnessText.textContent = tip;
  }

  function scrollToBottom() {
    if (chatMessages) chatMessages.scrollTop = chatMessages.scrollHeight;
  }

  function escapeHtml(str) {
    return String(str)
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;');
  }

  // ── Expose for voice.js ───────────────────────────────────────────────────
  window.MedLexChat = { submitVoice };

})();
