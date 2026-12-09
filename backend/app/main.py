from contextlib import asynccontextmanager
import redis
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import text

from backend.app.api.v1 import feedback, jobs
from backend.app.core.config import settings
from backend.app.db.models import engine, init_db
from backend.app.services.storage import storage


@asynccontextmanager
async def lifespan(_app: FastAPI):
    init_db()
    storage.ensure_bucket()
    yield


app = FastAPI(title=settings.APP_NAME, version="1.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(jobs.router, prefix="/api/v1")
app.include_router(feedback.router, prefix="/api/v1")


@app.get("/health", tags=["System"])
def health_check():
    db_ok = False
    redis_ok = False
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        db_ok = True
    except Exception:
        pass
    try:
        redis.Redis.from_url(settings.REDIS_URL).ping()
        redis_ok = True
    except Exception:
        pass

    return {
        "status": "ok" if (db_ok and redis_ok) else "degraded",
        "postgres": db_ok,
        "redis": redis_ok,
        "bucket": settings.S3_BUCKET,
    }