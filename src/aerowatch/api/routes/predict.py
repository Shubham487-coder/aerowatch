import logging
from typing import Annotated

from fastapi import APIRouter, Body, HTTPException, Query

from aerowatch.api.model_store import predict_engines
from aerowatch.api.routes.errors import ERRORS
from aerowatch.api.schemas import (
    PREDICT_EXAMPLES,
    Answer,
    APIResponse,
    EnginePrediction,
    PredictRequest,
)
from aerowatch.api.state import State

logger = logging.getLogger(__name__)
router = APIRouter()


def _check_size(request: PredictRequest, state: State) -> None:
    limits = state.settings
    if len(request.engines) > limits.max_engines:
        raise HTTPException(413, f"at most {limits.max_engines} engines per request")
    for engine in request.engines:
        if len(engine.flights) > limits.max_flights:
            raise HTTPException(413, f"at most {limits.max_flights} flights per engine")
        if any(len(f.t) > limits.max_moments for f in engine.flights):
            raise HTTPException(413, f"at most {limits.max_moments} moments per flight")


@router.post(
    "/predict",
    response_model=APIResponse[list[EnginePrediction]],
    responses=ERRORS,
    summary="Flights left for a batch of engines",
    description="Send each engine's flights so far (every 10th second, column by column). "
    "Each answer gives flights left after a flight: a best guess, a range that holds the true "
    "value 8 times out of 10, and a status. By default only each engine's newest flight is "
    "answered; `answer=all` answers every flight sent.",
)
async def predict(
    request: Annotated[PredictRequest, Body(openapi_examples=PREDICT_EXAMPLES)],
    state: State,
    answer: Annotated[
        Answer, Query(description="newest: each engine's newest flight; all: every flight")
    ] = "newest",
) -> APIResponse[list[EnginePrediction]]:
    _check_size(request, state)
    model = state.model  # one version for the whole request, even if a reload happens meanwhile
    answers = await state.run(predict_engines, request, model, state.settings, answer)
    logger.info(
        "predicted %d flights of %d engines with model version %s",
        len(answers),
        len(request.engines),
        model.version,
    )
    return APIResponse.ok(answers)
