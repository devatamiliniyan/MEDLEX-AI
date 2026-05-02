/** pdf.js — MedLex PDF Report Generator */
(function () {
  'use strict';

  function stripEmoji(str) {
    if (!str) return '';
    return String(str).replace(/[^\x00-\x7F]/g, '').replace(/\s+/g, ' ').trim();
  }

  function severityLabel(level) {
    return {'Mild':'Mild','Moderate':'Moderate','High':'High','Critical':'CRITICAL'}[level] || level || 'N/A';
  }

  function generate(data) {
    var jsPDFClass = null;
    if (window.jspdf && window.jspdf.jsPDF) {
      jsPDFClass = window.jspdf.jsPDF;
    } else if (window.jsPDF) {
      jsPDFClass = window.jsPDF;
    } else {
      alert('PDF library not loaded. Please ensure you have internet connection and refresh the page.');
      return;
    }

    var doc = new jsPDFClass({ unit: 'mm', format: 'a4' });
    var pageW = doc.internal.pageSize.getWidth();
    var y = 20;

    // Header
    doc.setFillColor(21, 101, 192);
    doc.rect(0, 0, pageW, 30, 'F');
    doc.setTextColor(255, 255, 255);
    doc.setFontSize(18);
    doc.setFont('helvetica', 'bold');
    doc.text('MedLex - Health Consultation Report', 15, 18);
    doc.setFontSize(9);
    doc.setFont('helvetica', 'normal');
    doc.text(new Date().toLocaleString(), pageW - 15, 18, { align: 'right' });

    y = 40;
    doc.setTextColor(26, 32, 44);

    // Disease
    doc.setFontSize(16);
    doc.setFont('helvetica', 'bold');
    doc.setTextColor(21, 101, 192);
    doc.text('Predicted Condition: ' + (stripEmoji(data.disease) || 'N/A'), 15, y);
    y += 8;

    doc.setFontSize(11);
    doc.setFont('helvetica', 'normal');
    doc.setTextColor(100, 100, 100);
    doc.text('Confidence: ' + (data.confidence || 0) + '%   |   Severity: ' + severityLabel(data.severity_level) + '   |   Source: ' + (data.source || 'N/A'), 15, y);
    y += 6;

    if (data.icd10 || data.body_system) {
      doc.setFontSize(9);
      doc.text('ICD-10: ' + (data.icd10 || 'N/A') + '   |   System: ' + (data.body_system || 'N/A'), 15, y);
      y += 6;
    }
    if (data.symptom_duration) {
      doc.setFontSize(9);
      doc.text('Duration: ' + stripEmoji(data.symptom_duration), 15, y);
      y += 6;
    }
    y += 4;

    // Description
    if (data.description) {
      doc.setFontSize(12);
      doc.setFont('helvetica', 'bold');
      doc.setTextColor(26, 32, 44);
      doc.text('Description', 15, y);
      y += 6;
      doc.setFontSize(10);
      doc.setFont('helvetica', 'normal');
      doc.setTextColor(80, 80, 80);
      var descLines = doc.splitTextToSize(stripEmoji(data.description), pageW - 30);
      doc.text(descLines, 15, y);
      y += descLines.length * 5 + 6;
    }

    // Precautions
    if (data.precautions && data.precautions.length) {
      doc.setFontSize(12);
      doc.setFont('helvetica', 'bold');
      doc.setTextColor(26, 32, 44);
      doc.text('Precautions', 15, y);
      y += 6;
      doc.setFontSize(10);
      doc.setFont('helvetica', 'normal');
      doc.setTextColor(80, 80, 80);
      data.precautions.forEach(function(p) {
        if (!p || p === 'nan') return;
        var lines = doc.splitTextToSize('- ' + stripEmoji(p), pageW - 35);
        doc.text(lines, 18, y);
        y += lines.length * 5;
      });
      y += 4;
    }

    // Symptoms
    if (data.confirmed_symptoms && data.confirmed_symptoms.length) {
      doc.setFontSize(12);
      doc.setFont('helvetica', 'bold');
      doc.setTextColor(26, 32, 44);
      doc.text('Detected Symptoms', 15, y);
      y += 6;
      doc.setFontSize(10);
      doc.setFont('helvetica', 'normal');
      doc.setTextColor(80, 80, 80);
      var symText = data.confirmed_symptoms.map(function(s) { return s.symptom.replace(/_/g, ' '); }).join(', ');
      var symLines = doc.splitTextToSize(symText, pageW - 30);
      doc.text(symLines, 15, y);
      y += symLines.length * 5 + 6;
    }

    // Triage
    if (data.triage_recommendation) {
      doc.setFontSize(12);
      doc.setFont('helvetica', 'bold');
      doc.setTextColor(26, 32, 44);
      doc.text('Triage Recommendation', 15, y);
      y += 6;
      doc.setFontSize(10);
      doc.setFont('helvetica', 'normal');
      doc.setTextColor(80, 80, 80);
      doc.text(stripEmoji(data.triage_recommendation), 15, y);
      y += 8;
    }

    // Alternatives
    if (data.alternatives && data.alternatives.length) {
      doc.setFontSize(12);
      doc.setFont('helvetica', 'bold');
      doc.setTextColor(26, 32, 44);
      doc.text('Other Possibilities', 15, y);
      y += 6;
      doc.setFontSize(10);
      doc.setFont('helvetica', 'normal');
      doc.setTextColor(80, 80, 80);
      data.alternatives.forEach(function(a) {
        doc.text('- ' + stripEmoji(a.disease) + ' (' + a.confidence + '%)', 18, y);
        y += 5;
      });
      y += 4;
    }

    // Red Flags
    if (data.red_flags && data.red_flags.length) {
      doc.setFontSize(11);
      doc.setFont('helvetica', 'bold');
      doc.setTextColor(183, 28, 28);
      doc.text('Red Flags - Seek Immediate Help If:', 15, y);
      y += 6;
      doc.setFontSize(10);
      doc.setFont('helvetica', 'normal');
      var rfLines = doc.splitTextToSize(data.red_flags.join(' | '), pageW - 30);
      doc.text(rfLines, 15, y);
      y += rfLines.length * 5 + 4;
    }

    // Disclaimer
    y = Math.max(y + 10, 255);
    doc.setFillColor(240, 244, 248);
    doc.rect(10, y, pageW - 20, 22, 'F');
    doc.setFontSize(9);
    doc.setFont('helvetica', 'italic');
    doc.setTextColor(100, 100, 100);
    var disclaimer = 'DISCLAIMER: This report is generated by MedLex for informational purposes only. It does not constitute medical advice. Always consult a qualified healthcare professional for diagnosis and treatment.';
    var dLines = doc.splitTextToSize(disclaimer, pageW - 30);
    doc.text(dLines, 15, y + 5);

    var filename = 'MedLex_Report_' + (data.disease || 'consultation').replace(/[^a-zA-Z0-9]/g, '_') + '_' + Date.now() + '.pdf';
    doc.save(filename);
  }

  window.MedLexPDF = { generate: generate };

})();
