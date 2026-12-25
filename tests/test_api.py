def test_root_returns_html(client):
    r = client.get("/")
    assert r.status_code == 200
    assert "text/html" in r.headers["content-type"]
    assert "reel" in r.text.lower()


def test_health_endpoint(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "healthy"}


def test_ready_endpoint(client):
    r = client.get("/ready")
    assert r.status_code == 200
    assert r.json()["status"] == "ready"


def test_predict_valid_review(client):
    r = client.post(
        "/predict",
        json={"review": "This movie was absolutely fantastic and I loved it."},
    )
    assert r.status_code == 200
    body = r.json()
    assert body["sentiment"] in ("positive", "negative")
    assert 0.0 <= body["confidence"] <= 1.0
    assert isinstance(body["model_version"], str)


def test_predict_empty_review_rejected(client):
    r = client.post("/predict", json={"review": ""})
    assert r.status_code == 422


def test_predict_missing_field_rejected(client):
    r = client.post("/predict", json={})
    assert r.status_code == 422


def test_predict_too_long_rejected(client):
    r = client.post("/predict", json={"review": "a" * 6000})
    assert r.status_code == 422


def test_static_css_accessible(client):
    r = client.get("/static/main.css")
    assert r.status_code == 200
    assert "text/css" in r.headers["content-type"]


def test_static_js_accessible(client):
    r = client.get("/static/main.js")
    assert r.status_code == 200
