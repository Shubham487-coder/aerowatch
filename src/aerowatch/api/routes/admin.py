import logging
import secrets
from typing import Annotated

from fastapi import APIRouter, HTTPException, Security
from fastapi.security import APIKeyHeader

from aerowatch.api.routes.errors import ADMIN_ERRORS
from aerowatch.api.schemas import APIResponse, ReloadResult
from aerowatch.api.state import State

logger = logging.getLogger(__name__)
router = APIRouter()

# shows as "Authorize" (a lock) in /docs; auto_error=False so our own envelope explains the problem
admin_token = APIKeyHeader(name="X-Admin-Token", auto_error=False, description="admin token")


def require_admin(state: State, token: Annotated[str | None, Security(admin_token)]) -> None:
    expected = state.settings.admin_token
    if expected is None:
        raise HTTPException(403, "reload is switched off: set AEROWATCH_ADMIN_TOKEN")
    if token is None or not secrets.compare_digest(token, expected.get_secret_value()):
        raise HTTPException(401, "missing or wrong X-Admin-Token header")


@router.post(
    "/admin/reload",
    response_model=APIResponse[ReloadResult],
    responses=ADMIN_ERRORS,
    summary="Reload the model from MLflow",
    description="Loads <model_name>@<alias> again without a restart (after a promotion). "
    "Needs the X-Admin-Token header. If loading fails, the old model stays in use.",
)
async def reload_model(
    state: State, _: Annotated[None, Security(require_admin)]
) -> APIResponse[ReloadResult]:
    previous = state.model.version
    state.model = await state.run(state.loader, state.settings)
    logger.info("model reloaded: version %s -> %s", previous, state.model.version)
    return APIResponse.ok(
        ReloadResult(previous_version=previous, model_version=state.model.version)
    )
