import logging

from fastapi import APIRouter, HTTPException

from aerowatch.api.model_store import predict_engines
from aerowatch.api.schemas import APIResponse, EnginePrediction, PredictRequest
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
    summary="Flights left for a batch of engines",
    description="Send each engine's flights so far (every 10th second, column by column). "
    "Each engine gets flights left after its newest flight: a best guess, a range that holds "
    "the true value 8 times out of 10, and a status.",
)
async def predict(request: PredictRequest, state: State) -> APIResponse[list[EnginePrediction]]:
    _check_size(request, state)
    model = state.model  # one version for the whole request, even if a reload happens meanwhile
    answers = await state.run(predict_engines, request, model, state.settings)
    logger.info(
        "predicted %d engines with model version %s: %s",
        len(answers),
        model.version,
        {s: sum(a.status == s for a in answers) for s in sorted({a.status for a in answers})},
    )
    return APIResponse.ok(answers)
