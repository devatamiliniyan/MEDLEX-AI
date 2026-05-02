"""
routes/pages.py — HTML page routes for MedLex.
"""

from __future__ import annotations
from flask import Blueprint, render_template, current_app

pages_bp = Blueprint("pages", __name__)


@pages_bp.route("/", methods=["GET"])
def index():
    kb = current_app.config.get("KB")
    # Pass full disease objects {name, description} for the inline health library
    disease_data = []
    if kb:
        for name in sorted(kb.disease_descriptions.keys()):
            disease_data.append({
                "name": name,
                "description": kb.disease_descriptions.get(name, ""),
            })
    symptoms = kb.canonical_symptoms if kb else []
    return render_template("index.html", diseases=disease_data, symptoms=symptoms)


@pages_bp.route("/library", methods=["GET"])
def library():
    kb = current_app.config.get("KB")
    disease_data = []
    if kb:
        for name in sorted(kb.disease_descriptions.keys()):
            disease_data.append({
                "name": name,
                "description": kb.disease_descriptions.get(name, ""),
                "precautions": kb.disease_precautions.get(name, []),
                "symptoms": sorted(kb.disease_symptoms.get(name, set())),
            })
    return render_template("library.html", diseases=disease_data)


@pages_bp.route("/emergency", methods=["GET"])
def emergency():
    return render_template("emergency.html")
