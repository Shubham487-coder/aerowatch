import time

from fastapi import APIRouter

from aerowatch.api.schemas import APIResponse, HealthStatus
from aerowatch.api.state import State

router = APIRouter()


@router.get(
    "/health",
    response_model=APIResponse[HealthStatus],
    summary="Health check",
    description="OK, the loaded model version and uptime. Used by Kubernetes probes.",
)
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
