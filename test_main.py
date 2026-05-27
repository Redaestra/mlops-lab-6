import json
from fastapi.testclient import TestClient
from main import app

client = TestClient(app)


def test_predict_endpoint_with_real_data():
    # Читаем реальные данные
    with open("test_sample.json", "r") as f:
        test_samples = json.load(f)
    
    for payload in test_samples:
        response = client.post("/predict", json=payload)
        
        assert response.status_code == 200, f"Error with payload: {payload}"
        
        json_data = response.json()
        assert "prediction" in json_data
        assert json_data["prediction"] in ["Good Wine", "Average Wine"]