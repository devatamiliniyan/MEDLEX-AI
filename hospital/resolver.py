from dataclasses import dataclass

import requests

import config


@dataclass
class GeocodedLocation:
    lat: float      # [-90, 90]
    lng: float      # [-180, 180]
    display_name: str


class LocationNotFoundError(Exception):
    """Raised when Nominatim returns zero results for the supplied query."""
    pass


class LocationServiceError(Exception):
    """Raised on Nominatim timeout or non-2xx HTTP status."""
    pass


class Location_Resolver:
    NOMINATIM_URL = "https://nominatim.openstreetmap.org/search"
    NOMINATIM_REVERSE_URL = "https://nominatim.openstreetmap.org/reverse"
    USER_AGENT = "MedLex/1.0"

    def resolve(self, query: str) -> GeocodedLocation:
        """
        Convert a free-form location string to a GeocodedLocation via Nominatim.

        Raises LocationNotFoundError if Nominatim returns an empty list (HTTP 200, []).
        Raises LocationServiceError on requests.Timeout or non-2xx HTTP status.

        Never writes the query string or resolved coordinates to Flask session or
        any persistent store. Debug-level logging is used only when app.debug is True.
        """
        # Debug-level logging only — never log query at INFO or above
        try:
            from flask import current_app
            if current_app.debug:
                current_app.logger.debug("Location_Resolver.resolve called")
        except RuntimeError:
            # No active Flask app context — safe to ignore
            pass

        try:
            response = requests.get(
                self.NOMINATIM_URL,
                params={"q": query, "format": "json", "limit": 1},
                headers={"User-Agent": self.USER_AGENT},
                timeout=config.HOSPITAL_GEOCODE_TIMEOUT_S,
            )
        except requests.Timeout:
            raise LocationServiceError(
                "Location service timed out. Please try again."
            )
        except requests.RequestException as exc:
            raise LocationServiceError(
                f"Location service request failed: {exc}"
            )

        if not response.ok:
            raise LocationServiceError(
                f"Location service returned HTTP {response.status_code}."
            )

        results = response.json()

        if not results:
            raise LocationNotFoundError(
                "Location not found. Please try a more specific address or city name."
            )

        first = results[0]
        return GeocodedLocation(
            lat=float(first["lat"]),
            lng=float(first["lon"]),
            display_name=first["display_name"],
        )

    def reverse_geocode(self, lat: float, lng: float) -> str:
        """
        Convert coordinates to a human-readable place name via Nominatim reverse geocoding.

        Returns a short readable name (suburb/city/town) or falls back to
        'lat, lng' string if the call fails. Never raises — always returns a string.
        """
        try:
            response = requests.get(
                self.NOMINATIM_REVERSE_URL,
                params={"lat": lat, "lon": lng, "format": "json", "zoom": 14},
                headers={"User-Agent": self.USER_AGENT},
                timeout=config.HOSPITAL_GEOCODE_TIMEOUT_S,
            )
            if not response.ok:
                return f"{lat:.4f}, {lng:.4f}"
            data = response.json()
            addr = data.get("address", {})
            # Build a short readable name: prefer suburb/town/city/state_district
            parts = []
            for key in ("suburb", "town", "city", "state_district", "county", "state"):
                val = addr.get(key)
                if val:
                    parts.append(val)
                    if len(parts) == 2:
                        break
            if parts:
                return ", ".join(parts)
            # Fall back to display_name first segment
            display = data.get("display_name", "")
            if display:
                return display.split(",")[0].strip()
            return f"{lat:.4f}, {lng:.4f}"
        except Exception:
            return f"{lat:.4f}, {lng:.4f}"
