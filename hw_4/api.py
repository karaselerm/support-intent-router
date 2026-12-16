"""HTTP API for local demonstration of ticket routing."""

import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, ConfigDict, StringConstraints

from hw_4.model import DEFAULT_ARTIFACT, MANUAL_QUEUE, load_router

logger = logging.getLogger("uvicorn.error")


class Ticket(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: Annotated[str, StringConstraints(strict=True, strip_whitespace=True)]


class Prediction(BaseModel):
    intent: str
    score: float
    needs_review: bool
    queue_id: str
    model_version: str
    policy_version: str
    mapping_version: str


@asynccontextmanager
async def lifespan(app: FastAPI):
    path = Path(os.environ.get("ROUTER_ARTIFACT", str(DEFAULT_ARTIFACT)))
    app.state.router = None
    try:
        app.state.router = load_router(path)
    except Exception as error:
        logger.error("Model unavailable (%s)", type(error).__name__)
    yield


app = FastAPI(title="Support Intent Router", lifespan=lifespan)


@app.get("/", include_in_schema=False)
def demo() -> FileResponse:
    return FileResponse(Path(__file__).with_name("index.html"))


def manual_error(status: int, code: str) -> HTTPException:
    return HTTPException(
        status_code=status,
        detail={"code": code, "queue_id": MANUAL_QUEUE, "needs_review": True},
    )


@app.exception_handler(RequestValidationError)
async def invalid_request(_request: Request, _error: RequestValidationError):
    error = manual_error(422, "invalid_ticket")
    return JSONResponse(status_code=error.status_code, content={"detail": error.detail})


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/ready")
def ready(request: Request) -> dict[str, str]:
    router = request.app.state.router
    if router is None:
        raise manual_error(503, "model_unavailable")
    return {"status": "ready", "model_version": router.model_version}


@app.post("/predict", response_model=Prediction)
def predict(ticket: Ticket, request: Request) -> dict:
    if not 1 <= len(ticket.text) <= 2_000:
        raise manual_error(422, "invalid_ticket")
    router = request.app.state.router
    if router is None:
        raise manual_error(503, "model_unavailable")
    try:
        return router.predict(ticket.text)
    except Exception as error:
        logger.error("Prediction failed (%s)", type(error).__name__)
        raise manual_error(503, "inference_failed") from None
