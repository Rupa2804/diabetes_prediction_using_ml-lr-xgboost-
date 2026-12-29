import pytest
from fastapi.testclient import TestClient

from app import app
from explainability import survey_quirk
from features import FEATURES, FORM_SECTIONS, model_row

HIGH = dict(HighBP=2, HighChol=1, CholCheck=1, Height=170, Weight=111, Smoking=1, Stroke=1,
            HeartDiseaseorAttack=1, PhysActivity=0,
            Fruits=0, Veggies=0, DrinksPerWeek=0, KidneyDisease=0, LastCheckup=1,
            AnyHealthcare=1, NoDocbcCost=0, GenHlth=5, MentHlth=15,
            PhysHlth=20, DiffWalk=1, Sex=1, Age=67, Education=4, Income=3)
LOW = dict(HighBP=0, HighChol=0, CholCheck=1, Height=170, Weight=62, Smoking=0, Stroke=0,
           HeartDiseaseorAttack=0, PhysActivity=1,
           Fruits=1, Veggies=1, DrinksPerWeek=0, KidneyDisease=0, LastCheckup=1,
            AnyHealthcare=1, NoDocbcCost=0, GenHlth=1, MentHlth=0,
           PhysHlth=0, DiffWalk=0, Sex=0, Age=27, Education=6, Income=8)


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


@pytest.mark.parametrize("path", ["/", "/predict_page", "/docs", "/health", "/static/style.css"])
def test_pages_load(client, path):
    assert client.get(path).status_code == 200


def test_form_asks_for_every_feature(client):
    html = client.get("/predict_page").text
    assert all(f'name="{name}"' in html for name in (f["name"] for f in FEATURES))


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


@pytest.mark.parametrize("change", [{"Weight": 500}, {"Age": 14}, {"Sex": "x"}, {"MentHlth": 2.5},
                                    {"Weight": "nan"}, {"Height": 100, "Weight": 250}])
def test_api_rejects_bad_values(client, change):
    assert client.post("/api/predict", json={**HIGH, **change}).status_code == 422


def test_bad_form_keeps_answers_and_shows_error(client):
    response = client.post("/predict", data={**HIGH, "Weight": "500"})
    assert response.status_code == 422
    assert "Enter a number from 25 to 300." in response.text
    assert 'value="500"' in response.text


def test_empty_form(client):
    assert client.post("/predict", data={}).status_code == 422


def test_small_effects_are_hidden(client):
    body = client.post("/api/predict", json=HIGH).json()
    assert all(abs(f["contribution"]) >= 0.1 for f in body["raising"] + body["lowering"])


@pytest.mark.parametrize("change, text", [
    ({"DrinksPerWeek": 20}, "Drinking alcohol does not protect you"),
    ({"CholCheck": 0}, "Skipping checkups does not protect you"),
])
def test_survey_quirks_are_explained(client, change, text):
    assert text in client.post("/predict", data={**LOW, **change}).text
    assert text not in client.post("/predict", data=LOW).text


def test_page_assets_work_behind_https_proxy(client):
    # Hosts such as Render end HTTPS at a proxy, so links to our own files must not hard-code http://.
    assert 'href="/static/style.css"' in client.get("/").text


def test_impossible_height_and_weight_reopen_form(client):
    response = client.post("/predict", data={**HIGH, "Height": 100, "Weight": 250})
    assert response.status_code == 422
    assert "Check your height and weight." in response.text


def test_model_row_uses_bmi_and_caps_age():
    row = model_row({**HIGH, "Age": 95})
    assert 38.4 in [round(value, 1) for value in row]
    assert 80 in row and 95 not in row


@pytest.mark.parametrize("age, warned", [(27, True), (60, False)])
def test_lower_risk_warning_for_under_45s(client, age, warned):
    body = client.post("/api/predict", json={**LOW, "Age": age}).json()
    assert body["risk"] == "lower"
    assert any("under 45" in tip for tip in body["recommendations"]) == warned


def test_form_sections_hold_every_question_once():
    names = [name for _, section in FORM_SECTIONS for name in section]
    assert sorted(names) == sorted(f["name"] for f in FEATURES)


def test_home_shows_a_labelled_example(client):
    html = client.get("/").text
    assert "Example result" in html
    assert 'class="scale"' in html


def test_result_page_shows_warning_once(client):
    assert client.post("/predict", data=LOW).text.count("under 45") == 1
    assert "under 45" not in client.post("/predict", data=HIGH).text


@pytest.mark.parametrize("name, value, contribution, text", [
    ("HighBP", 1, -0.2, "Untreated high blood pressure does not protect you"),
    ("DrinksPerWeek", 0, 0.2, "not a reason to drink"),
    ("HighBP", 2, 0.5, None),
    ("DrinksPerWeek", 14, 0.2, None),
])
def test_survey_quirk_depends_on_direction(name, value, contribution, text):
    note = survey_quirk(name, value, contribution)
    assert note is None if text is None else text in note
