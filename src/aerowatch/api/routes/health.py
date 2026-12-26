import time

from fastapi import APIRouter

from aerowatch.api.schemas import Alive, APIResponse, HealthStatus
from aerowatch.api.state import State

router = APIRouter()


@router.get(
    "/health/live",
    response_model=APIResponse[Alive],
    summary="Liveness: the process answers",
    description="For the Kubernetes liveness probe: restart the container if this fails.",
)
async def live() -> APIResponse[Alive]:
    return APIResponse.ok(Alive(status="alive"))


@router.get(
    "/health",
    response_model=APIResponse[HealthStatus],
    summary="Readiness: a model is loaded",
    description="The loaded model version and uptime. For the Kubernetes readiness probe: "
    "send traffic only when this answers.",
)
@router.get("/health/ready", response_model=APIResponse[HealthStatus], include_in_schema=False)
async def health(state: State) -> APIResponse[HealthStatus]:
    return APIResponse.ok(
        HealthStatus(
            status="ok",
            model_name=state.settings.model_name,
            model_alias=state.settings.model_alias,
            model_version=state.model.version,
            loaded_at=state.model.loaded_at,
            uptime_seconds=time.monotonic() - state.started_at,
        )
    )
