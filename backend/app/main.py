import sys
import logging
import os
import asyncio
import time
import uuid
from contextlib import asynccontextmanager
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from slowapi import _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.middleware import SlowAPIMiddleware
from prometheus_fastapi_instrumentator import Instrumentator

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
)

logger = logging.getLogger(__name__)

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.config import settings
from app.limiter import limiter
from search import init_es_index, init_reviews_index, preload_models
from cache import init_cache_index, init_review_cache_index
from db import run_migrations
from app.routes.chat import router as chat_router
from app.routes.health import router as health_router
from app.routes.cart import router as cart_router
from app.routes.addresses import router as addresses_router
from app.routes.products import router as products_router
from app.routes.auth import router as auth_router

# Postgres migrations must run before the app starts serving, and
# run_migrations() must stay sync (Alembic drives its own event loop
# internally — see db.py's docstring), so it runs here at import time,
# before uvicorn's event loop exists.
run_migrations()
# Data seeding (Postgres and Elasticsearch) is manual — see
# scripts/seed_postgres.py and scripts/seed_elasticsearch.py. Only index/
# schema creation happens automatically at boot, since ES seeding now
# reads from Postgres and can't safely run as a fast, no-dependency
# startup step the way the old HF-dataset-direct seed_products_if_empty()
# could (see #51's discussion for why this isn't wired into startup).


async def _init_with_retry(name: str, init_fn, attempts: int = 3, backoff_seconds: float = 2.0) -> None:
    """Search/cache infra (ES, Redis) is a soft dependency at startup: only
    search functionality needs it, and both already degrade gracefully at
    request time (see #49's partial-failure policy). Retries a few times in
    case the dependency is still warming up, then logs and moves on rather
    than crash-looping the whole API over it (#52) — /health reports the
    live status either way.
    """
    for attempt in range(1, attempts + 1):
        try:
            await init_fn()
            return
        except Exception as e:
            if attempt == attempts:
                logger.warning(
                    "%s failed after %d attempts, continuing without it: %s",
                    name, attempts, e,
                )
            else:
                logger.warning(
                    "%s failed (attempt %d/%d), retrying in %.0fs: %s",
                    name, attempt, attempts, backoff_seconds, e,
                )
                await asyncio.sleep(backoff_seconds)


async def _preload_models() -> None:
    """The embedding model and reranker load here, before the server accepts
    requests, so no user request waits for them (on Cloud Run, that was the
    first request after every scale-to-zero). A failure only logs: search then
    loads them on first use, as before."""
    if not settings.preload_models:
        return
    started = time.monotonic()
    try:
        await asyncio.to_thread(preload_models)  # blocking torch work, kept off the event loop
        logger.info("Search models preloaded in %.1fs", time.monotonic() - started)
    except Exception as e:
        logger.warning("Model preload failed, they will load on first search: %s", e)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Runs on uvicorn's actual event loop (unlike a module-level
    # asyncio.run() call, which would create connections bound to a
    # throwaway loop that closes before the app starts serving requests).
    await _init_with_retry("Elasticsearch products index init", init_es_index)
    await _init_with_retry("Elasticsearch reviews index init", init_reviews_index)
    await _init_with_retry("Redis cache index init", init_cache_index)
    await _init_with_retry("Redis review cache index init", init_review_cache_index)
    await _preload_models()
    yield


app = FastAPI(title="LangChain Conversation API", lifespan=lifespan)

app.state.limiter = limiter
# slowapi's documented usage; its handler is typed for RateLimitExceeded, not Exception.
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)  # type: ignore[arg-type]
app.add_middleware(SlowAPIMiddleware)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def attach_request_id(request: Request, call_next):
    request_id = str(uuid.uuid4())
    request.state.request_id = request_id
    response = await call_next(request)
    response.headers["X-Request-ID"] = request_id
    return response


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception):
    request_id = getattr(request.state, "request_id", "unknown")
    logger.exception("Unhandled error [request_id=%s] %s %s", request_id, request.method, request.url.path)
    return JSONResponse(
        status_code=500,
        content={"error": "Internal server error", "request_id": request_id},
        headers={"X-Request-ID": request_id},
    )


app.include_router(chat_router)
app.include_router(health_router)
app.include_router(cart_router)
app.include_router(addresses_router)
app.include_router(products_router)
app.include_router(auth_router)

Instrumentator().instrument(app).expose(app)


@app.get("/")
def root():
    return {"message": "LangChain Conversation Backend is running"}
