from __future__ import annotations
from sentence_transformers import SentenceTransformer
import src.memory as memory_mod
import src.rag as rag_mod


import inspect
import logging
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator

from src.agent import run_agent
from src.memory import Memory
from src.predict import RISK_THRESHOLD, predict_one
from src.text import classify_ticket
import src.rag as rag_mod

SESSION_MEMORIES: dict[str, Memory] = {}
_EMBEDDING_MODEL: Any = None

logger = logging.getLogger(__name__)

_default_version = inspect.signature(predict_one).parameters["version"].default
MODEL_VERSION: str = str(
    _default_version if _default_version is not inspect.Parameter.empty else "v2"
)

app = FastAPI(
    title="Order Risk, Triage & Agent API",
    version=MODEL_VERSION,
)

def _get_embedding_model() -> Any:
    global _EMBEDDING_MODEL
    if _EMBEDDING_MODEL is not None:
        return _EMBEDDING_MODEL
    try:
        from sentence_transformers import SentenceTransformer
        _EMBEDDING_MODEL = SentenceTransformer("all-MiniLM-L6-v2")
        return _EMBEDDING_MODEL
    except Exception as e:
        logging.error(f"Direct load failed: {e}")
    raise RuntimeError("Could not locate or initialize an embedding_model instance.")


def get_session_memory(session_id: str) -> Memory:
    if session_id not in SESSION_MEMORIES:
        logging.info(f"Initializing new session memory for session: {session_id}")
        SESSION_MEMORIES[session_id] = Memory(_get_embedding_model())
    else:
        logging.info(f"Retrieved existing session memory for session: {session_id}")
    return SESSION_MEMORIES[session_id]


# ---------------------------------------------------------------------------
# Exception handlers (structured JSON errors instead of crashes)
# ---------------------------------------------------------------------------
@app.exception_handler(RequestValidationError)
async def validation_exception_handler(
    request: Request, exc: RequestValidationError
) -> JSONResponse:
    return JSONResponse(
        status_code=422,
        content={
            "error": "invalid_input",
            "detail": exc.errors(),
        },
    )


@app.exception_handler(Exception)
async def unhandled_exception_handler(
    request: Request, exc: Exception
) -> JSONResponse:
    logger.exception("Unhandled error on %s %s", request.method, request.url.path)
    return JSONResponse(
        status_code=500,
        content={
            "error": "internal_error",
            "detail": "An unexpected error occurred while processing the request.",
        },
    )


# ---------------------------------------------------------------------------
# Pydantic schemas
# ---------------------------------------------------------------------------
class HealthResponse(BaseModel):
    status: str
    model_version: str


class PredictRiskRequest(BaseModel):
    """Cleaned-order fields passed to predict_one (including customer_id)."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    customer_id: str = Field(..., min_length=1)
    order_id: str | None = Field(default=None, min_length=1)
    order_value: float = Field(..., ge=0)
    item_count: int = Field(..., ge=1)
    discount_amount: float = Field(default=0.0, ge=0)
    shipping_cost: float = Field(default=0.0, ge=0)
    payment_method: str = Field(..., min_length=1)
    shipping_city: str = Field(..., min_length=1)
    promised_delivery_days: int = Field(..., ge=0)
    actual_delivery_days: int | None = Field(default=None, ge=0)
    is_cod: bool = False
    is_first_order: bool = False
    prior_order_count: int = Field(default=0, ge=0)
    prior_return_count: int = Field(default=0, ge=0)

    @field_validator("discount_amount")
    @classmethod
    def discount_not_above_order_value(cls, value: float, info: Any) -> float:
        order_value = info.data.get("order_value")
        if order_value is not None and value > order_value:
            raise ValueError("discount_amount cannot exceed order_value")
        return value


class PredictRiskResponse(BaseModel):
    customer_id: str
    risk_probability: float
    risk_threshold: float
    is_high_risk: bool


class TriageRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    text: str = Field(..., min_length=1, max_length=5000)


class TriageResponse(BaseModel):
    category: str
    confidence: float


class AskRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    message: str = Field(..., min_length=1, max_length=4000)
    session_id: str = Field(..., min_length=1, max_length=128)


class AskResponse(BaseModel):
    session_id: str
    answer: str
    trace: list[Any]


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------
@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(status="ok", model_version=MODEL_VERSION)


@app.post("/predict-risk", response_model=PredictRiskResponse)
def predict_risk(payload: PredictRiskRequest) -> PredictRiskResponse:
    try:
        prob = float(predict_one(payload.model_dump(), version=MODEL_VERSION))
    except (ValueError, KeyError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    threshold = float(RISK_THRESHOLD)
    return PredictRiskResponse(
        customer_id=payload.customer_id,
        risk_probability=round(prob, 6),
        risk_threshold=threshold,
        is_high_risk=prob >= threshold,
    )


@app.post("/triage", response_model=TriageResponse)
def triage(payload: TriageRequest) -> TriageResponse:
    try:
        category, confidence = classify_ticket(payload.text)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    return TriageResponse(
        category=str(category),
        confidence=round(float(confidence), 6),
    )


@app.post("/ask", response_model=AskResponse)
def ask(payload: AskRequest) -> AskResponse:
    session_memory = get_session_memory(payload.session_id)
    try:
        result = run_agent(payload.message, session=session_memory)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    answer = str(result.get("answer", ""))
    raw_trace = result.get("trace", [])
    trace = raw_trace if isinstance(raw_trace, list) else [raw_trace]

    return AskResponse(
        session_id=payload.session_id,
        answer=answer,
        trace=trace,
    )