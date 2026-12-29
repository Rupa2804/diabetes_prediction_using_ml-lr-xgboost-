import pytest
from fastapi.testclient import TestClient

from app import app
from features import FEATURE_NAMES

HIGH = dict(HighBP=1, HighChol=1, CholCheck=1, BMI=38.5, Smoker=1, Stroke=1, HeartDiseaseorAttack=1, PhysActivity=0,
            Fruits=0, Veggies=0, HvyAlcoholConsump=0, AnyHealthcare=1, NoDocbcCost=0, GenHlth=5, MentHlth=15,
            PhysHlth=20, DiffWalk=1, Sex=1, Age=10, Education=4, Income=3)
LOW = dict(HighBP=0, HighChol=0, CholCheck=1, BMI=21.5, Smoker=0, Stroke=0, HeartDiseaseorAttack=0, PhysActivity=1,
           Fruits=1, Veggies=1, HvyAlcoholConsump=0, AnyHealthcare=1, NoDocbcCost=0, GenHlth=1, MentHlth=0,
           PhysHlth=0, DiffWalk=0, Sex=0, Age=2, Education=6, Income=8)


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


@pytest.mark.parametrize("path", ["/", "/predict_page", "/docs", "/health", "/static/style.css"])
def test_pages_load(client, path):
    assert client.get(path).status_code == 200


def test_form_asks_for_every_feature(client):
    html = client.get("/predict_page").text
    assert all(f'name="{name}"' in html for name in FEATURE_NAMES)


@pytest.mark.parametrize("patient, risk", [(HIGH, "higher"), (LOW, "lower")])
def test_api_prediction(client, patient, risk):
    body = client.post("/api/predict", json=patient).json()
    assert body["risk"] == risk
    assert (body["probability"] >= body["threshold"]) == (risk == "higher")
    assert all(f["contribution"] > 0 for f in body["raising"])
    assert all(f["contribution"] < 0 for f in body["lowering"])


@pytest.mark.parametrize("patient, text", [(HIGH, "Higher risk"), (LOW, "Lower risk")])
def test_form_prediction(client, patient, text):
    response = client.post("/predict", data=patient)
    assert response.status_code == 200
    assert text in response.text


@pytest.mark.parametrize("change", [{"BMI": 500}, {"Age": 14}, {"Sex": "x"}, {"MentHlth": 2.5}, {"BMI": "nan"}])
def test_api_rejects_bad_values(client, change):
    assert client.post("/api/predict", json={**HIGH, **change}).status_code == 422


def test_bad_form_keeps_answers_and_shows_error(client):
    response = client.post("/predict", data={**HIGH, "BMI": "500"})
    assert response.status_code == 422
    assert "Enter a number from 10 to 100." in response.text
    assert 'value="500"' in response.text


def test_empty_form(client):
    assert client.post("/predict", data={}).status_code == 422


def test_small_effects_are_hidden(client):
    body = client.post("/api/predict", json=HIGH).json()
    assert all(abs(f["contribution"]) >= 0.1 for f in body["raising"] + body["lowering"])


@pytest.mark.parametrize("change, text", [
    ({"HvyAlcoholConsump": 1}, "Heavy drinking does not protect you"),
    ({"CholCheck": 0}, "Skipping checkups does not protect you"),
])
def test_survey_quirks_are_explained(client, change, text):
    assert text in client.post("/predict", data={**LOW, **change}).text
    assert text not in client.post("/predict", data=LOW).text
