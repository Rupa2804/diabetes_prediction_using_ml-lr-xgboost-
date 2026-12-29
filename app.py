"""FastAPI app: web form, result page and JSON API for the diabetes risk model."""

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field, ValidationError, create_model, model_validator

from explainability import caution, describe_factors, recommend
from features import FEATURES, FEATURES_BY_NAME, FORM_SECTIONS, bmi, model_row
from risk_model import RiskModel

BASE_DIR = Path(__file__).resolve().parent


def _field(feature):
    if "options" in feature:
        low, high, kind = min(feature["options"]), max(feature["options"]), int
        description = ", ".join(f"{value} = {text}" for value, text in feature["options"].items())
    else:
        low, high = feature["min"], feature["max"]
        kind = int if feature["step"] == 1 else float
        description = feature["hint"]
    return kind, Field(ge=low, le=high, title=feature["label"], description=description)


# Built from features.py so the API, the form and the model can't drift apart.
Answers = create_model("Answers", **{f["name"]: _field(f) for f in FEATURES})


class PatientInput(Answers):
    @model_validator(mode="after")
    def check_bmi(self):
        if not 10 <= bmi(self.Height, self.Weight) <= 100:
            raise ValueError("Height and weight don't fit together. Check both values.")
        return self


class Factor(BaseModel):
    feature: str
    label: str
    answer: str
    contribution: float = Field(description="SHAP value in log-odds; positive raises the risk")
    note: str | None = Field(description="Warning when the effect is a quirk of the survey data")


class Prediction(BaseModel):
    risk: Literal["higher", "lower"]
    probability: float = Field(description="Estimated probability of diabetes or pre-diabetes")
    threshold: float = Field(description="Probabilities at or above this are reported as higher risk")
    raising: list[Factor]
    lowering: list[Factor]
    recommendations: list[str]


@asynccontextmanager
async def lifespan(app):
    app.state.model = RiskModel.load()
    yield


app = FastAPI(title="Diabetes Risk Predictor", version="2.0.0", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=BASE_DIR / "static"), name="static")
templates = Jinja2Templates(directory=BASE_DIR / "templates")
SECTIONS = [(title, [FEATURES_BY_NAME[name] for name in names]) for title, names in FORM_SECTIONS]


def score(model, patient):
    values = patient.model_dump()
    row = [model_row(values)]
    probability = float(model.predict_proba(row)[0])
    contributions, _ = model.explain(row)
    higher = probability >= model.threshold
    return Prediction(
        risk="higher" if higher else "lower",
        probability=probability,
        threshold=model.threshold,
        recommendations=recommend(values, higher),
        **describe_factors(values, contributions[0]),
    )


# A made-up person for the sample on the home page. The model scores it live, so the numbers are always real.
EXAMPLE = PatientInput(
    HighBP=2, HighChol=1, CholCheck=1, Height=164, Weight=88, Smoking=1, Stroke=0, HeartDiseaseorAttack=0,
    PhysActivity=1, Fruits=0, Veggies=1, DrinksPerWeek=2, KidneyDisease=0, LastCheckup=1, AnyHealthcare=1,
    NoDocbcCost=0, GenHlth=3, MentHlth=0, PhysHlth=2, DiffWalk=0, Sex=0, Age=54, Education=5, Income=6)


def render_form(request, values=None, errors=None, status_code=200):
    return templates.TemplateResponse(
        request, "predict.html", {"sections": SECTIONS, "values": values or {}, "errors": errors or {}},
        status_code=status_code)


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def home(request: Request):
    model = request.app.state.model
    return templates.TemplateResponse(
        request, "index.html", {"example": score(model, EXAMPLE), "metrics": model.metrics})


@app.get("/predict_page", response_class=HTMLResponse, include_in_schema=False)
def predict_page(request: Request):
    return render_form(request)


@app.post("/predict", response_class=HTMLResponse, include_in_schema=False)
async def predict_form(request: Request):
    # Validated by hand so mistakes re-open the filled-in form instead of returning raw JSON.
    form = dict(await request.form())
    try:
        patient = PatientInput.model_validate(form)
    except ValidationError as exc:
        # An error without a field name comes from the combined height and weight check.
        errors = {e["loc"][0]: _error_text(e["loc"][0]) for e in exc.errors() if e["loc"]} or {
            "Weight": "Check your height and weight."}
        return render_form(request, form, errors, status_code=422)
    result = score(request.app.state.model, patient)
    return templates.TemplateResponse(request, "result.html", {
        "result": result, "caution": caution(patient.model_dump(), result.risk == "higher")})


def _error_text(name):
    feature = FEATURES_BY_NAME[name]
    if "options" in feature:
        return "Please choose an answer."
    kind = "a whole number" if feature["step"] == 1 else "a number"
    return f"Enter {kind} from {feature['min']} to {feature['max']}."


@app.post("/api/predict", response_model=Prediction, tags=["prediction"])
def predict_api(patient: PatientInput, request: Request):
    return score(request.app.state.model, patient)


@app.get("/health", tags=["status"])
def health():
    return {"status": "ok"}
