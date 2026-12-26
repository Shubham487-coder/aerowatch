"""The error answers each endpoint can give, so /docs shows them with the envelope's shape."""

from typing import Any

from aerowatch.api.schemas import APIResponse

_ENVELOPE = {"model": APIResponse[None]}

ERRORS: dict[int | str, dict[str, Any]] = {
    400: _ENVELOPE | {"description": "Content-Length is not a whole number"},
    411: _ENVELOPE | {"description": "no Content-Length header"},
    413: _ENVELOPE | {"description": "request too large (size, engines, flights or moments)"},
    422: _ENVELOPE | {"description": "invalid request: the reason names the field and value"},
    500: _ENVELOPE | {"description": "internal error: quote the request id"},
}
ADMIN_ERRORS: dict[int | str, dict[str, Any]] = {
    401: _ENVELOPE | {"description": "missing or wrong X-Admin-Token"},
    403: _ENVELOPE | {"description": "reload is switched off (no admin token configured)"},
    500: ERRORS[500],
}
