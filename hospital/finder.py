"""
hospital/finder.py — Haversine distance, Overpass query builder, and Hospital_Finder.

Implements:
  - haversine(lat1, lng1, lat2, lng2) -> float          (Task 5.1)
  - build_overpass_query(lat, lng, radius_m, severity)  (Task 5.3)
  - Hospital_Finder.find_nearby_hospitals(...)          (Task 5.5)
"""

from __future__ import annotations

import json
import logging
import math
import os
import time
from dataclasses import dataclass

import requests

import config

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Data class
# ---------------------------------------------------------------------------

@dataclass
class HospitalResult:
    name: str
    lat: float
    lng: float
    address: str
    distance_km: float
    directions_url: str
    phone: str | None


# ---------------------------------------------------------------------------
# Task 5.1 — Haversine great-circle distance
# ---------------------------------------------------------------------------

def haversine(lat1: float, lng1: float, lat2: float, lng2: float) -> float:
    """Return the great-circle distance in km between two geographic points.

    Uses the Haversine formula with Earth radius R = 6371.0 km.
    Result is always >= 0.  haversine(lat, lng, lat, lng) == 0.0.
    """
    R = 6371.0  # Earth radius in km

    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    delta_phi = math.radians(lat2 - lat1)
    delta_lambda = math.radians(lng2 - lng1)

    a = (
        math.sin(delta_phi / 2) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(delta_lambda / 2) ** 2
    )
    return R * 2 * math.asin(math.sqrt(a))


# ---------------------------------------------------------------------------
# Task 5.3 — Overpass QL query builder
# ---------------------------------------------------------------------------

def build_overpass_query(
    lat: float, lng: float, radius_m: int, severity: str
) -> tuple[str, str]:
    """Return ``(overpass_ql_string, filter_type)`` for the given severity.

    Severity mapping
    ----------------
    Critical / High  → amenity=hospital + emergency=yes  → filter_type "emergency"
    Moderate         → amenity=hospital OR amenity=clinic → filter_type "hospital_clinic"
    Mild             → amenity=clinic OR amenity=doctors  → filter_type "clinic_doctors"
    """
    severity_norm = severity.strip().lower()

    if severity_norm in ("critical", "high"):
        filter_type = "emergency"
        query = (
            f"[out:json][timeout:25];\n"
            f"(\n"
            f'  node["amenity"="hospital"]["emergency"="yes"](around:{radius_m},{lat},{lng});\n'
            f'  way["amenity"="hospital"]["emergency"="yes"](around:{radius_m},{lat},{lng});\n'
            f'  relation["amenity"="hospital"]["emergency"="yes"](around:{radius_m},{lat},{lng});\n'
            f");\n"
            f"out center;"
        )

    elif severity_norm == "moderate":
        filter_type = "hospital_clinic"
        query = (
            f"[out:json][timeout:25];\n"
            f"(\n"
            f'  node["amenity"="hospital"](around:{radius_m},{lat},{lng});\n'
            f'  way["amenity"="hospital"](around:{radius_m},{lat},{lng});\n'
            f'  relation["amenity"="hospital"](around:{radius_m},{lat},{lng});\n'
            f'  node["amenity"="clinic"](around:{radius_m},{lat},{lng});\n'
            f'  way["amenity"="clinic"](around:{radius_m},{lat},{lng});\n'
            f'  relation["amenity"="clinic"](around:{radius_m},{lat},{lng});\n'
            f");\n"
            f"out center;"
        )

    else:
        # Mild (and any unrecognised value defaults to mild/clinic path)
        # Include pharmacy as well for broader coverage in smaller towns
        filter_type = "clinic_doctors"
        query = (
            f"[out:json][timeout:25];\n"
            f"(\n"
            f'  node["amenity"="clinic"](around:{radius_m},{lat},{lng});\n'
            f'  way["amenity"="clinic"](around:{radius_m},{lat},{lng});\n'
            f'  relation["amenity"="clinic"](around:{radius_m},{lat},{lng});\n'
            f'  node["amenity"="doctors"](around:{radius_m},{lat},{lng});\n'
            f'  way["amenity"="doctors"](around:{radius_m},{lat},{lng});\n'
            f'  relation["amenity"="doctors"](around:{radius_m},{lat},{lng});\n'
            f'  node["amenity"="pharmacy"](around:{radius_m},{lat},{lng});\n'
            f'  way["amenity"="pharmacy"](around:{radius_m},{lat},{lng});\n'
            f'  node["amenity"="hospital"](around:{radius_m},{lat},{lng});\n'
            f'  way["amenity"="hospital"](around:{radius_m},{lat},{lng});\n'
            f");\n"
            f"out center;"
        )

    return query, filter_type


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

_FALLBACK_JSON_PATH = os.path.join(
    os.path.dirname(os.path.dirname(__file__)), "data", "hospitals_fallback.json"
)

OVERPASS_URL = "https://overpass-api.de/api/interpreter"


def _load_fallback() -> list[HospitalResult]:
    """Load and return HospitalResult objects from the static fallback JSON."""
    with open(_FALLBACK_JSON_PATH, encoding="utf-8") as fh:
        entries = json.load(fh)
    return [
        HospitalResult(
            name=e["name"],
            lat=e["lat"],
            lng=e["lng"],
            address=e["address"],
            distance_km=e["distance_km"],
            directions_url=e["directions_url"],
            phone=e.get("phone"),
        )
        for e in entries
    ]


def _extract_coords(element: dict) -> tuple[float, float] | None:
    """Extract (lat, lng) from an Overpass element dict.

    Nodes carry top-level ``lat``/``lon`` fields.
    Ways and relations carry a ``center`` sub-object.
    Returns None if coordinates cannot be determined.
    """
    etype = element.get("type")
    if etype == "node":
        raw_lat = element.get("lat")
        raw_lon = element.get("lon")
        if raw_lat is not None and raw_lon is not None:
            return float(raw_lat), float(raw_lon)
    else:
        center = element.get("center")
        if center:
            raw_lat = center.get("lat")
            raw_lon = center.get("lon")
            if raw_lat is not None and raw_lon is not None:
                return float(raw_lat), float(raw_lon)
    return None


def _parse_elements(
    elements: list[dict], origin_lat: float, origin_lng: float
) -> list[HospitalResult]:
    """Convert raw Overpass elements into HospitalResult objects."""
    resolver = None  # lazy-init only if needed for reverse geocoding
    results: list[HospitalResult] = []
    for element in elements:
        coords = _extract_coords(element)
        if coords is None:
            continue
        elat, elng = coords
        tags: dict = element.get("tags", {})

        name = tags.get("name", "Unnamed Hospital")

        street = tags.get("addr:street", "")
        city = tags.get("addr:city", "")
        town = tags.get("addr:town", "")
        district = tags.get("addr:district", "")
        state = tags.get("addr:state", "")

        if street and (city or town):
            address = f"{street}, {city or town}"
        elif street:
            address = street
        elif city or town:
            address = city or town
        elif district or state:
            address = ", ".join(filter(None, [district, state]))
        else:
            # No address tags — reverse geocode the hospital's coordinates
            try:
                from hospital.resolver import Location_Resolver
                if resolver is None:
                    resolver = Location_Resolver()
                address = resolver.reverse_geocode(elat, elng)
            except Exception:
                address = f"{elat:.4f}, {elng:.4f}"

        phone = tags.get("contact:phone") or tags.get("phone") or None

        dist = round(haversine(origin_lat, origin_lng, elat, elng), 1)
        directions_url = (
            f"https://www.google.com/maps/dir/?api=1&destination={elat},{elng}"
        )

        results.append(
            HospitalResult(
                name=name,
                lat=elat,
                lng=elng,
                address=address,
                distance_km=dist,
                directions_url=directions_url,
                phone=phone,
            )
        )
    return results


def _post_overpass(query_str: str) -> list[dict]:
    """GET query from Overpass API and return the elements list.

    Uses GET with Accept: */* to avoid 406 errors from the Overpass server.
    Raises requests.Timeout or requests.HTTPError on failure.
    """
    response = requests.get(
        OVERPASS_URL,
        params={"data": query_str},
        headers={"Accept": "*/*", "User-Agent": "MedLex/1.0"},
        timeout=config.HOSPITAL_OVERPASS_TIMEOUT_S,
    )
    response.raise_for_status()
    return response.json().get("elements", [])


def _broader_hospital_query(lat: float, lng: float, radius_m: int) -> tuple[str, str]:
    """Build a broader amenity=hospital query (no emergency=yes filter)."""
    filter_type = "hospital"
    query = (
        f"[out:json][timeout:25];\n"
        f"(\n"
        f'  node["amenity"="hospital"](around:{radius_m},{lat},{lng});\n'
        f'  way["amenity"="hospital"](around:{radius_m},{lat},{lng});\n'
        f'  relation["amenity"="hospital"](around:{radius_m},{lat},{lng});\n'
        f");\n"
        f"out center;"
    )
    return query, filter_type


# ---------------------------------------------------------------------------
# Task 5.5 — Hospital_Finder
# ---------------------------------------------------------------------------

class Hospital_Finder:
    """Queries the Overpass API for nearby hospitals and returns ranked results."""

    def find_nearby_hospitals(
        self,
        lat: float,
        lng: float,
        radius_km: float,
        severity: str,
    ) -> dict:
        """Find hospitals near (lat, lng) appropriate for the given severity.

        Parameters
        ----------
        lat, lng    : origin coordinates
        radius_km   : search radius in kilometres
        severity    : one of "Critical", "High", "Moderate", "Mild"

        Returns
        -------
        dict with keys:
          hospitals              : list[HospitalResult]
          filter_type            : str
          fallback_used          : bool
          zero_emergency_fallback: bool
        """
        # Static data source — skip API entirely
        if config.HOSPITAL_DATA_SOURCE == "static":
            hospitals = _load_fallback()
            return {
                "hospitals": hospitals[: config.HOSPITAL_MAX_RESULTS],
                "filter_type": "static",
                "fallback_used": True,
                "zero_emergency_fallback": False,
            }

        radius_m = int(radius_km * 1000)
        query_str, filter_type = build_overpass_query(lat, lng, radius_m, severity)
        zero_emergency_fallback = False

        # --- Attempt Overpass call (with one retry on ConnectionError) ---
        elements = self._call_overpass_with_retry(query_str, lat, lng, radius_m)
        if elements is None:
            # Timeout or non-2xx — activate fallback
            return self._fallback_response(filter_type)

        # --- Critical/High: zero emergency results → retry with broader query ---
        severity_norm = severity.strip().lower()
        if severity_norm in ("critical", "high") and len(elements) == 0:
            broader_query, broader_filter_type = _broader_hospital_query(
                lat, lng, radius_m
            )
            broader_elements = self._call_overpass_with_retry(
                broader_query, lat, lng, radius_m
            )
            if broader_elements is None:
                return self._fallback_response(broader_filter_type)
            elements = broader_elements
            filter_type = broader_filter_type
            zero_emergency_fallback = True

        # --- Any severity: zero results → auto-expand to wide radius ---
        if len(elements) == 0:
            wide_radius_m = int(config.HOSPITAL_SEARCH_RADIUS_WIDE_KM * 1000)
            wide_query_str, wide_filter_type = build_overpass_query(lat, lng, wide_radius_m, severity)
            wide_elements = self._call_overpass_with_retry(wide_query_str, lat, lng, wide_radius_m)
            if wide_elements is None:
                return self._fallback_response(filter_type)
            elements = wide_elements
            filter_type = wide_filter_type
            radius_km = config.HOSPITAL_SEARCH_RADIUS_WIDE_KM

        # --- Parse, sort, cap ---
        hospitals = _parse_elements(elements, lat, lng)
        hospitals.sort(key=lambda h: h.distance_km)
        hospitals = hospitals[: config.HOSPITAL_MAX_RESULTS]

        return {
            "hospitals": hospitals,
            "filter_type": filter_type,
            "fallback_used": False,
            "zero_emergency_fallback": zero_emergency_fallback,
            "actual_radius_km": radius_km,
        }

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _call_overpass_with_retry(
        self,
        query_str: str,
        lat: float,
        lng: float,
        radius_m: int,
    ) -> list[dict] | None:
        """Call Overpass API, retrying once after 2 s on ConnectionError.

        Returns the elements list on success, or None if a Timeout / non-2xx
        error occurs (triggering fallback logic in the caller).
        """
        try:
            return _post_overpass(query_str)
        except requests.ConnectionError:
            # Retry once after 2 seconds
            logger.warning("Overpass connection error — retrying in 2 s")
            time.sleep(2)
            try:
                return _post_overpass(query_str)
            except requests.ConnectionError:
                logger.warning("Overpass connection error on retry — activating fallback")
                return None
            except (requests.Timeout, requests.HTTPError) as exc:
                logger.warning("Overpass error after retry: %s", type(exc).__name__)
                return None
        except requests.Timeout:
            logger.warning("Overpass request timed out — activating fallback")
            return None
        except requests.HTTPError as exc:
            logger.warning(
                "Overpass returned non-2xx status: %s", exc.response.status_code
            )
            return None

    def _fallback_response(self, filter_type: str) -> dict:
        """Return a response dict using the static fallback JSON."""
        if not config.HOSPITAL_FALLBACK_ENABLED:
            raise RuntimeError(
                "Overpass API unavailable and HOSPITAL_FALLBACK_ENABLED is False."
            )
        hospitals = _load_fallback()
        return {
            "hospitals": hospitals[: config.HOSPITAL_MAX_RESULTS],
            "filter_type": filter_type,
            "fallback_used": True,
            "zero_emergency_fallback": False,
        }
