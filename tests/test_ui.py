def test_index_contains_expected_elements(client):
    r = client.get("/")
    assert r.status_code == 200
    html = r.text
    assert "reviewBox" in html
    assert "analyzeButton" in html
    assert "resultCard" in html
    assert "/static/main.css" in html
    assert "/static/main.js" in html
