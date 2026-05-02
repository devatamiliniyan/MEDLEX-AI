"""tests/test_api.py — API endpoint tests for MedLex."""
import pytest
import json


@pytest.fixture
def client():
    import sys, os
    sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
    from app import create_app
    app = create_app()
    app.config["TESTING"] = True
    app.config["WTF_CSRF_ENABLED"] = False
    with app.test_client() as c:
        yield c


def test_index_returns_200(client):
    resp = client.get("/")
    assert resp.status_code == 200


def test_health_endpoint(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    data = json.loads(resp.data)
    assert "status" in data
    assert "model_loaded" in data
    assert data["status"] == "ok"


def test_symptoms_endpoint(client):
    resp = client.get("/symptoms")
    assert resp.status_code == 200
    data = json.loads(resp.data)
    assert "symptoms" in data
    assert isinstance(data["symptoms"], list)


def test_diseases_endpoint(client):
    resp = client.get("/diseases")
    assert resp.status_code == 200
    data = json.loads(resp.data)
    assert "diseases" in data
    assert isinstance(data["diseases"], list)


def test_model_info_endpoint(client):
    resp = client.get("/model-info")
    assert resp.status_code == 200
    data = json.loads(resp.data)
    assert "architecture" in data


def test_predict_missing_text_returns_400(client):
    resp = client.post("/predict",
                       data=json.dumps({}),
                       content_type="application/json")
    assert resp.status_code == 400


def test_predict_empty_text_returns_400(client):
    resp = client.post("/predict",
                       data=json.dumps({"text": ""}),
                       content_type="application/json")
    assert resp.status_code == 400


def test_predict_too_long_returns_400(client):
    resp = client.post("/predict",
                       data=json.dumps({"text": "a" * 2001}),
                       content_type="application/json")
    assert resp.status_code == 400


def test_predict_valid_returns_200(client):
    resp = client.post("/predict",
                       data=json.dumps({"text": "I have high fever and chills for 3 days"}),
                       content_type="application/json")
    assert resp.status_code == 200
    data = json.loads(resp.data)
    assert "disease" in data
    assert "confidence" in data
    assert "severity_level" in data
    assert "confirmed_symptoms" in data
    assert "alternatives" in data


def test_predict_wrong_content_type_returns_400(client):
    resp = client.post("/predict",
                       data="I have fever",
                       content_type="text/plain")
    assert resp.status_code == 400


def test_voice_endpoint_valid(client):
    resp = client.post("/voice",
                       data=json.dumps({"audio_text": "I have fever and headache"}),
                       content_type="application/json")
    assert resp.status_code == 200
    data = json.loads(resp.data)
    assert "disease" in data


def test_voice_missing_audio_text_returns_400(client):
    resp = client.post("/voice",
                       data=json.dumps({}),
                       content_type="application/json")
    assert resp.status_code == 400


def test_emergency_response_has_contacts(client):
    resp = client.post("/predict",
                       data=json.dumps({"text": "I have chest pain and heart attack symptoms"}),
                       content_type="application/json")
    assert resp.status_code == 200
    data = json.loads(resp.data)
    assert data.get("emergency") is True
    assert len(data.get("emergency_contacts", [])) > 0


def test_library_page_returns_200(client):
    resp = client.get("/library")
    assert resp.status_code == 200


def test_emergency_page_returns_200(client):
    resp = client.get("/emergency")
    assert resp.status_code == 200
