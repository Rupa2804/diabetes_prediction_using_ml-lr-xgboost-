"""FastAPI app: web form, result page and JSON API for the diabetes risk model."""

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field, ValidationError, create_model

from explainability import describe_factors, recommend
from features import FEATURE_NAMES, FEATURES, FEATURES_BY_NAME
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
PatientInput = create_model("PatientInput", **{f["name"]: _field(f) for f in FEATURES})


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


def score(model, patient):
    values = patient.model_dump()
    row = [[values[name] for name in FEATURE_NAMES]]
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


def render_form(request, values=None, errors=None, status_code=200):
    return templates.TemplateResponse(
        request, "predict.html", {"features": FEATURES, "values": values or {}, "errors": errors or {}},
        status_code=status_code)


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def home(request: Request):
    return templates.TemplateResponse(request, "index.html")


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
        errors = {str(e["loc"][0]): _error_text(str(e["loc"][0])) for e in exc.errors()}
        return render_form(request, form, errors, status_code=422)
    result = score(request.app.state.model, patient)
    return templates.TemplateResponse(request, "result.html", {"result": result})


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
