import logging
import secrets
from typing import Annotated

from fastapi import APIRouter, Header, HTTPException

from aerowatch.api.schemas import APIResponse, ReloadResult
from aerowatch.api.state import State

logger = logging.getLogger(__name__)
router = APIRouter()


def _require_token(state: State, token: str | None) -> None:
    expected = state.settings.admin_token
    if expected is None:
        raise HTTPException(403, "reload is switched off: set AEROWATCH_ADMIN_TOKEN")
    if token is None or not secrets.compare_digest(token, expected.get_secret_value()):
        raise HTTPException(401, "missing or wrong X-Admin-Token header")


@router.post(
    "/admin/reload",
    response_model=APIResponse[ReloadResult],
    summary="Reload the model from MLflow",
    description="Loads <model_name>@<alias> again without a restart (after a promotion). "
    "Needs the X-Admin-Token header.",
)
async def reload_model(
    state: State,
    x_admin_token: Annotated[str | None, Header()] = None,
) -> APIResponse[ReloadResult]:
    _require_token(state, x_admin_token)
    previous = state.model.version
    state.model = await state.run(state.loader, state.settings)
    logger.info("model reloaded: version %s -> %s", previous, state.model.version)
    return APIResponse.ok(
        ReloadResult(previous_version=previous, model_version=state.model.version)
    )
