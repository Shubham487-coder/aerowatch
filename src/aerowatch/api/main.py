"""The AeroWatch API: flights left for each engine, from the model in the MLflow registry.

Run locally:  uv run uvicorn aerowatch.api.main:build_app --factory --port 8800
(docs at http://127.0.0.1:8800/docs)
"""

import logging
import time
import uuid
from collections.abc import Awaitable, Callable

from fastapi import FastAPI, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import JSONResponse, RedirectResponse
from prometheus_fastapi_instrumentator import Instrumentator
from starlette.exceptions import HTTPException as StarletteHTTPException

from aerowatch import __version__
from aerowatch.api.log_setup import request_id, setup_logging
from aerowatch.api.model_store import Loader, load_from_registry
from aerowatch.api.routes import admin, health, predict
from aerowatch.api.schemas import APIResponse
from aerowatch.api.settings import Settings, get_settings
from aerowatch.api.state import lifespan_for

logger = logging.getLogger(__name__)


def _envelope(status_code: int, message: str) -> JSONResponse:
    body = APIResponse.failure(message, request_id=request_id.get())
    return JSONResponse(status_code=status_code, content=body.model_dump(mode="json"))


TAGS = [
    {"name": "Health", "description": "Is the API alive, and which model version is loaded?"},
    {"name": "RUL", "description": "Flights left for each engine, with an honest range."},
    {"name": "Admin", "description": "Reload the model after a promotion (needs the token)."},
]


def _too_large(request: Request, settings: Settings) -> JSONResponse | None:
    """Refuse a request body that is too big before reading it (it would cost memory first)."""
    if request.method != "POST":
        return None
    length = request.headers.get("content-length")
    if length is None:
        return _envelope(411, "send a Content-Length header")
    if not length.isdigit():
        return _envelope(400, "Content-Length must be a whole number of bytes")
    if int(length) > settings.max_request_mb * 1_000_000:
        return _envelope(413, f"request larger than {settings.max_request_mb:g} MB")
    return None


def create_app(settings: Settings | None = None, loader: Loader = load_from_registry) -> FastAPI:
    settings = settings or get_settings()
    app = FastAPI(
        title="AeroWatch",
        description="Flights left for each aircraft engine, with an honest range.",
        version=__version__,
        lifespan=lifespan_for(settings, loader),
        openapi_tags=TAGS,
    )
    app.add_middleware(GZipMiddleware, minimum_size=1000)  # smaller answers when asked for
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type", "X-Admin-Token", "X-Request-ID"],
    )

    @app.middleware("http")
    async def request_context(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        """Give every request an id, time it, and log one line for it.

        Unexpected errors are turned into the envelope here, while the request id is still
        known; the handler for Exception below is only a last safety net.
        """
        rid = request.headers.get("X-Request-ID") or uuid.uuid4().hex
        token = request_id.set(rid)
        start = time.perf_counter()
        try:
            refused = _too_large(request, settings)
            try:
                response = refused or await call_next(request)
            except Exception as error:
                logger.error(
                    "unhandled error on %s %s", request.method, request.url.path, exc_info=error
                )
                response = _envelope(500, "internal error; quote the request id when reporting it")
            duration_ms = (time.perf_counter() - start) * 1000
            response.headers["X-Request-ID"] = rid
            response.headers["X-Process-Time-Ms"] = f"{duration_ms:.2f}"
            logger.info(
                "%s %s -> %d (%.2f ms)",
                request.method,
                request.url.path,
                response.status_code,
                duration_ms,
            )
            return response
        finally:
            request_id.reset(token)

    @app.exception_handler(StarletteHTTPException)
    async def http_error(request: Request, error: StarletteHTTPException) -> JSONResponse:
        return _envelope(error.status_code, str(error.detail))

    @app.exception_handler(RequestValidationError)
    async def invalid_request(request: Request, error: RequestValidationError) -> JSONResponse:
        problems = [f"{'.'.join(str(p) for p in e['loc'])}: {e['msg']}" for e in error.errors()[:5]]
        return _envelope(422, "invalid request: " + "; ".join(problems))

    @app.exception_handler(Exception)
    async def unexpected_error(request: Request, error: Exception) -> JSONResponse:
        logger.error("unhandled error on %s %s", request.method, request.url.path, exc_info=error)
        return _envelope(500, "internal error; quote the request id when reporting it")

    for router, tag in (
        (health.router, "Health"),
        (predict.router, "RUL"),
        (admin.router, "Admin"),
    ):
        app.include_router(router, prefix="/api/v1", tags=[tag])
    Instrumentator().instrument(app).expose(app, endpoint="/metrics", include_in_schema=False)

    @app.get("/", include_in_schema=False)
    async def home() -> RedirectResponse:
        return RedirectResponse("/docs")

    return app


def build_app() -> FastAPI:
    """Entry point for uvicorn --factory: JSON logs and settings from the environment."""
    setup_logging()
    return create_app()
