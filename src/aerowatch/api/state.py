"""What the running API holds: the loaded model and the thread pool, created once at startup.

Endpoints get it with Depends(get_state). The model is swapped as a whole on /admin/reload, so a
request always uses one complete model version, never half of two.
"""

import asyncio
import logging
import time
from collections.abc import AsyncIterator, Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Annotated, TypeVar

from fastapi import Depends, FastAPI, Request

from aerowatch.api.model_store import LoadedModel, Loader
from aerowatch.api.settings import Settings

logger = logging.getLogger(__name__)
R = TypeVar("R")


@dataclass
class AppState:
    settings: Settings
    loader: Loader
    model: LoadedModel
    executor: ThreadPoolExecutor
    started_at: float = field(default_factory=time.monotonic)

    async def run(self, work: Callable[..., R], *args: object) -> R:
        """Run blocking work (model loading, inference) off the event loop."""
        return await asyncio.get_running_loop().run_in_executor(self.executor, work, *args)


def lifespan_for(settings: Settings, loader: Loader):  # type: ignore[no-untyped-def]
    """Startup: load the model once (fail fast if it cannot be found). Shutdown: free threads."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        executor = ThreadPoolExecutor(max_workers=settings.inference_workers)
        logger.info("loading %s@%s", settings.model_name, settings.model_alias)
        model = await asyncio.get_running_loop().run_in_executor(executor, loader, settings)
        logger.info("model version %s loaded; API ready", model.version)
        app.state.aerowatch = AppState(settings, loader, model, executor)
        yield
        executor.shutdown(wait=True)
        logger.info("API stopped")

    return lifespan


def get_state(request: Request) -> AppState:
    state: AppState = request.app.state.aerowatch
    return state


State = Annotated[AppState, Depends(get_state)]  # use as: state: State
