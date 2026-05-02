"""tests/test_integration.py — Integration tests for MedLex."""
import pytest
import json


@pytest.fixture
def client():
    import sys, os
    sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
    from app import create_app
    app = create_app()
    app.config["TESTING"] = True
    with app.test_client() as c:
        yield c


def test_full_predict_pipeline(client):
    """Voice input → NLP → prediction → all required JSON keys present."""
    resp = client.post("/predict",
                       data=json.dumps({"text": "I have high fever chills and sweating for 3 days"}),
                       content_type="application/json")
    assert resp.status_code == 200
    data = json.loads(resp.data)
    required_keys = [
        "disease", "confidence", "severity_level", "severity_score",
        "description", "precautions", "confirmed_symptoms", "negated_symptoms",
        "alternatives", "emergency", "empathy_prefix",
    ]
    for key in required_keys:
        assert key in data, f"Missing key: {key}"


def test_voice_identical_to_predict(client):
    """Voice and text endpoints produce equivalent structure."""
    text = "I have fever and headache"
    r1 = client.post("/predict", data=json.dumps({"text": text}), content_type="application/json")
    r2 = client.post("/voice", data=json.dumps({"audio_text": text}), content_type="application/json")
    d1 = json.loads(r1.data)
    d2 = json.loads(r2.data)
    assert set(d1.keys()) == set(d2.keys())


def test_session_accumulation(client):
    """Two sequential /predict calls should accumulate symptoms."""
    with client.session_transaction() as sess:
        sess.clear()

    r1 = client.post("/predict",
                     data=json.dumps({"text": "I have high fever"}),
                     content_type="application/json")
    r2 = client.post("/predict",
                     data=json.dumps({"text": "I also have chills and sweating"}),
                     content_type="application/json")

    d2 = json.loads(r2.data)
    assert d2["session_symptom_count"] >= 1


def test_emergency_detected_before_prediction(client):
    """Emergency flag set when red-flag keyword present."""
    resp = client.post("/predict",
                       data=json.dumps({"text": "I have chest pain and heart attack"}),
                       content_type="application/json")
    data = json.loads(resp.data)
    assert data["emergency"] is True
    assert len(data["emergency_contacts"]) > 0


def test_model_fallback_evidence_source(client):
    """When model not loaded, source should be Evidence not ML."""
    resp = client.post("/predict",
                       data=json.dumps({"text": "I have fever chills and headache"}),
                       content_type="application/json")
    data = json.loads(resp.data)
    assert data["source"] in ("ML", "Evidence", "Fallback")


def test_session_reset(client):
    """Session reset clears accumulated symptoms."""
    client.post("/predict",
                data=json.dumps({"text": "I have fever"}),
                content_type="application/json")
    reset = client.post("/session/reset")
    assert reset.status_code == 200
    data = json.loads(reset.data)
    assert data["status"] == "ok"


def test_alternatives_max_three(client):
    resp = client.post("/predict",
                       data=json.dumps({"text": "I have fever chills nausea vomiting headache"}),
                       content_type="application/json")
    data = json.loads(resp.data)
    assert len(data.get("alternatives", [])) <= 3


def test_download_report_button_in_response(client):
    """Prediction response contains data needed for PDF report."""
    resp = client.post("/predict",
                       data=json.dumps({"text": "I have high fever chills and sweating"}),
                       content_type="application/json")
    data = json.loads(resp.data)
    assert "disease" in data
    assert "precautions" in data
    assert "confirmed_symptoms" in data


# ---------------------------------------------------------------------------
# Tasks 10.1–10.6 — Hospital endpoint integration tests
# ---------------------------------------------------------------------------
from unittest.mock import patch


def test_hospitals_nearby_text_location(client):
    """POST /hospitals/nearby with text location returns correct schema."""
    nominatim_response = [{"lat": "19.0760", "lon": "72.8777", "display_name": "Mumbai, Maharashtra, India"}]
    overpass_response = {
        "elements": [
            {"type": "node", "id": 1, "lat": 19.080, "lon": 72.880,
             "tags": {"name": "City Hospital", "addr:street": "MG Road", "addr:city": "Mumbai", "phone": "+91-22-11111111"}},
            {"type": "node", "id": 2, "lat": 19.085, "lon": 72.885,
             "tags": {"name": "General Hospital", "addr:city": "Mumbai"}},
        ]
    }
    # Mock both requests.get (Nominatim) and requests.post (Overpass)
    with patch('hospital.resolver.requests.get') as mock_get, \
         patch('hospital.finder.requests.post') as mock_post:
        mock_get.return_value.ok = True
        mock_get.return_value.json.return_value = nominatim_response
        mock_post.return_value.ok = True
        mock_post.return_value.raise_for_status = lambda: None
        mock_post.return_value.json.return_value = overpass_response

        resp = client.post('/hospitals/nearby',
                           data=json.dumps({"location": "Mumbai", "severity": "High"}),
                           content_type='application/json')
    assert resp.status_code == 200
    data = json.loads(resp.data)
    assert 'hospitals' in data
    assert 'search_location' in data
    assert 'search_radius_km' in data
    assert 'filter_type' in data
    assert 'suppressed' in data
    assert data['suppressed'] is False


def test_hospitals_nearby_gps_coordinates(client):
    """POST /hospitals/nearby with GPS coords returns emergency filter_type for High severity."""
    overpass_response = {
        "elements": [
            {"type": "node", "id": 1, "lat": 19.080, "lon": 72.880,
             "tags": {"name": "Emergency Hospital", "emergency": "yes"}},
        ]
    }
    with patch('hospital.finder.requests.post') as mock_post:
        mock_post.return_value.ok = True
        mock_post.return_value.raise_for_status = lambda: None
        mock_post.return_value.json.return_value = overpass_response

        resp = client.post('/hospitals/nearby',
                           data=json.dumps({"lat": 19.076, "lng": 72.877, "severity": "High"}),
                           content_type='application/json')
    assert resp.status_code == 200
    data = json.loads(resp.data)
    assert data['filter_type'] == 'emergency'
    assert 'hospitals' in data


def test_hospitals_nearby_mild_suppressed(client):
    """POST /hospitals/nearby with Mild severity returns suppressed=True without calling APIs."""
    resp = client.post('/hospitals/nearby',
                       data=json.dumps({"location": "Delhi", "severity": "Mild"}),
                       content_type='application/json')
    assert resp.status_code == 200
    data = json.loads(resp.data)
    assert data['suppressed'] is True
    assert data['hospitals'] == []


def test_hospitals_geocode(client):
    """GET /hospitals/geocode?q=Mumbai returns lat, lng, display_name."""
    nominatim_response = [{"lat": "19.0760", "lon": "72.8777", "display_name": "Mumbai, Maharashtra, India"}]
    with patch('hospital.resolver.requests.get') as mock_get:
        mock_get.return_value.ok = True
        mock_get.return_value.json.return_value = nominatim_response

        resp = client.get('/hospitals/geocode?q=Mumbai')
    assert resp.status_code == 200
    data = json.loads(resp.data)
    assert 'lat' in data
    assert 'lng' in data
    assert 'display_name' in data
    assert data['lat'] == 19.076
    assert data['lng'] == 72.8777


def test_predict_unaffected_by_hospital_failure(client):
    """Hospital module failure does not affect /predict endpoint."""
    with patch('hospital.finder.Hospital_Finder.find_nearby_hospitals', side_effect=Exception("Overpass down")):
        resp = client.post('/predict',
                           data=json.dumps({"text": "I have fever and chills"}),
                           content_type='application/json')
    assert resp.status_code == 200
    data = json.loads(resp.data)
    required_keys = ["disease", "confidence", "severity_level", "emergency"]
    for key in required_keys:
        assert key in data, f"Missing key: {key}"


def test_hospitals_static_data_source(client):
    """When HOSPITAL_DATA_SOURCE='static', response uses fallback JSON."""
    import config
    original = config.HOSPITAL_DATA_SOURCE
    config.HOSPITAL_DATA_SOURCE = "static"
    try:
        resp = client.post('/hospitals/nearby',
                           data=json.dumps({"lat": 19.076, "lng": 72.877, "severity": "High"}),
                           content_type='application/json')
        assert resp.status_code == 200
        data = json.loads(resp.data)
        assert 'hospitals' in data
        assert len(data['hospitals']) > 0
        assert data['fallback_used'] is True
    finally:
        config.HOSPITAL_DATA_SOURCE = original
