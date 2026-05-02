"""routes/hospitals.py — POST /hospitals/nearby and GET /hospitals/geocode endpoints."""
from __future__ import annotations

import dataclasses
import logging

from flask import Blueprint, request, jsonify

import config
from hospital.finder import Hospital_Finder
from hospital.resolver import Location_Resolver, LocationNotFoundError, LocationServiceError

logger = logging.getLogger(__name__)

hospitals_bp = Blueprint("hospitals", __name__, url_prefix="/hospitals")

_VALID_SEVERITIES = {"Mild", "Moderate", "High", "Critical"}


@hospitals_bp.route("/nearby", methods=["POST"])
def nearby():
    """POST /hospitals/nearby — find hospitals near a given location for a given severity."""
    if not request.is_json:
        return jsonify({"error": "Content-Type must be application/json"}), 400

    data = request.get_json(silent=True) or {}

    # --- Validate severity ---
    severity = data.get("severity", "")
    if not severity or severity not in _VALID_SEVERITIES:
        return jsonify({
            "error": "invalid_severity",
            "message": f"severity must be one of: {', '.join(sorted(_VALID_SEVERITIES))}",
        }), 400

    # --- Mild suppression — return early without calling geocoder or finder ---
    # Exception: if force_clinic=true is sent (from passive clinic button), proceed with clinic filter
    force_clinic = data.get("force_clinic", False)
    if severity == "Mild" and not force_clinic:
        return jsonify({
            "hospitals": [],
            "suppressed": True,
            "reason": "Hospital suggestions are not shown for Mild severity.",
        }), 200

    # --- Determine radius ---
    radius_km = data.get("radius_km", config.HOSPITAL_SEARCH_RADIUS_KM)
    try:
        radius_km = float(radius_km)
    except (TypeError, ValueError):
        radius_km = config.HOSPITAL_SEARCH_RADIUS_KM

    # --- Resolve coordinates ---
    lat = data.get("lat")
    lng = data.get("lng")
    location_str = data.get("location", "")
    display_name = ""

    if lat is not None and lng is not None:
        # GPS coordinates provided — validate ranges
        try:
            lat = float(lat)
            lng = float(lng)
        except (TypeError, ValueError):
            return jsonify({"error": "invalid_coordinates", "message": "lat and lng must be numeric"}), 400

        if not (-90 <= lat <= 90):
            return jsonify({"error": "invalid_coordinates", "message": "lat must be between -90 and 90"}), 400
        if not (-180 <= lng <= 180):
            return jsonify({"error": "invalid_coordinates", "message": "lng must be between -180 and 180"}), 400

        # Reverse geocode to get a readable place name instead of raw coordinates
        display_name = Location_Resolver().reverse_geocode(lat, lng)

    elif location_str:
        # Text location provided — geocode it
        try:
            geocoded = Location_Resolver().resolve(location_str)
            lat = geocoded.lat
            lng = geocoded.lng
            display_name = geocoded.display_name
        except LocationNotFoundError:
            return jsonify({
                "error": "location_not_found",
                "message": "Location not found. Please try a more specific address or city name.",
            }), 200
        except LocationServiceError:
            return jsonify({
                "error": "geocode_timeout",
                "message": "Location service is temporarily unavailable. Please try again.",
            }), 200

    else:
        return jsonify({
            "error": "missing_location",
            "message": "Provide either 'location' string or 'lat'/'lng' coordinates.",
        }), 400

    # --- Find nearby hospitals ---
    try:
        result = Hospital_Finder().find_nearby_hospitals(lat, lng, radius_km, severity)
    except Exception as exc:
        logger.warning("Hospital finder error: %s", type(exc).__name__)
        return jsonify({"error": "An internal error occurred. Please try again."}), 500

    hospitals = result["hospitals"]
    filter_type = result["filter_type"]
    fallback_used = result.get("fallback_used", False)
    actual_radius_km = result.get("actual_radius_km", radius_km)

    # Serialize HospitalResult dataclasses to dicts
    hospitals_serialized = [dataclasses.asdict(h) for h in hospitals]

    return jsonify({
        "hospitals": hospitals_serialized,
        "search_location": display_name,
        "search_radius_km": actual_radius_km,
        "filter_type": filter_type,
        "suppressed": False,
        "fallback_used": fallback_used,
        "source": "fallback" if fallback_used else "live",
        "is_clinic_search": force_clinic,
    }), 200


@hospitals_bp.route("/geocode", methods=["GET"])
def geocode():
    """GET /hospitals/geocode?q=<location> — resolve a location string to coordinates."""
    q = request.args.get("q", "").strip()

    if not q:
        return jsonify({
            "error": "missing_parameter",
            "message": "q parameter is required",
        }), 400

    try:
        geocoded = Location_Resolver().resolve(q)
        return jsonify({
            "lat": geocoded.lat,
            "lng": geocoded.lng,
            "display_name": geocoded.display_name,
        }), 200
    except LocationNotFoundError:
        return jsonify({
            "error": "location_not_found",
            "message": "Location not found. Please try a more specific address or city name.",
        }), 200
    except LocationServiceError:
        return jsonify({
            "error": "geocode_timeout",
            "message": "Location service is temporarily unavailable. Please try again.",
        }), 200
