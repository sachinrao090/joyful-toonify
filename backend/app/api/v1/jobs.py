import asyncio
import json
import uuid
import redis.asyncio as aioredis
from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from sqlalchemy.orm import Session
from sse_starlette.sse import EventSourceResponse

from backend.app.core.config import settings
from backend.app.db.models import ToonifyJob, get_db
from backend.app.services.storage import storage
from backend.worker.tasks import process_toonify_job

router = APIRouter(prefix="/jobs", tags=["Jobs"])

VALID_MODES = {"portrait", "scene", "doodle"}
VALID_STYLES = {"jp_face", "hayao", "shinkai", "comic_sketch"}
VALID_BACKGROUNDS = {"none", "comic_burst", "halftone_pop", "pastel_clouds"}


def _serialize_job(job: ToonifyJob) -> dict:
    return {
        "job_id": job.id,
        "status": job.status,
        "stage": job.stage,
        "progress": job.progress,
        "mode": job.mode,
        "style": job.style,
        "background_preset": job.background_preset,
        "caption": job.caption,
        "urls": {
            "input": storage.presigned_url(job.input_key),
            "result": storage.presigned_url(job.result_key),
            "sticker": storage.presigned_url(job.sticker_key),
            "video": storage.presigned_url(job.video_key),
            "feature_map": storage.presigned_url(job.feature_map_key),
        },
        "timings_ms": job.timings_ms,
        "warnings": job.warnings or [],
        "error": job.error_message,
        "created_at": job.created_at.isoformat() if job.created_at else None,
    }


@router.post("", status_code=202)
async def create_job(
    file: UploadFile = File(...),
    mode: str = Form("portrait"),
    style: str = Form("jp_face"),
    background_preset: str = Form("none"),
    intensity: float = Form(1.0),
    preserve_color: bool = Form(True),
    upscale: bool = Form(True),
    caption: str = Form(""),
    auto_caption: bool = Form(False),
    export_sticker: bool = Form(False),
    generate_morph_video: bool = Form(False),
    debug_features: bool = Form(False),
    db: Session = Depends(get_db),
):
    if mode not in VALID_MODES:
        raise HTTPException(400, f"Invalid mode '{mode}'. Must be one of {sorted(VALID_MODES)}")
    if style not in VALID_STYLES:
        raise HTTPException(400, f"Invalid style '{style}'. Must be one of {sorted(VALID_STYLES)}")
    if background_preset not in VALID_BACKGROUNDS:
        raise HTTPException(
            400, f"Invalid background_preset '{background_preset}'. Must be one of {sorted(VALID_BACKGROUNDS)}"
        )

    raw_bytes = await file.read()
    max_bytes = settings.MAX_UPLOAD_MB * 1024 * 1024
    if not raw_bytes or len(raw_bytes) > max_bytes:
        raise HTTPException(413, f"File must be non-empty and under {settings.MAX_UPLOAD_MB} MB.")

    try:
        clean_png = storage.sanitize_image_bytes(raw_bytes)
    except Exception as exc:
        raise HTTPException(400, f"Unsupported or corrupt image file: {exc}") from exc

    job_id = str(uuid.uuid4())
    input_key = f"jobs/{job_id}/input.png"
    storage.upload_bytes(input_key, clean_png, content_type="image/png")

    job = ToonifyJob(
        id=job_id,
        status="queued",
        stage="queued",
        progress=0,
        mode=mode,
        style=style,
        background_preset=background_preset,
        caption=caption,
        input_key=input_key,
    )
    db.add(job)
    db.commit()

    params = {
        "mode": mode,
        "style": style,
        "background_preset": background_preset,
        "intensity": intensity,
        "preserve_color": preserve_color,
        "upscale": upscale,
        "caption": caption,
        "auto_caption": auto_caption,
        "export_sticker": export_sticker,
        "generate_morph_video": generate_morph_video,
        "debug_features": debug_features,
    }
    process_toonify_job.delay(job_id, params)

    return {
        "job_id": job_id,
        "status": "queued",
        "stream_url": f"/api/v1/jobs/{job_id}/stream",
        "status_url": f"/api/v1/jobs/{job_id}",
    }


@router.get("/{job_id}")
def get_job(job_id: str, db: Session = Depends(get_db)):
    job = db.get(ToonifyJob, job_id)
    if not job:
        raise HTTPException(404, "Job not found")
    return _serialize_job(job)


@router.get("/{job_id}/stream")
async def stream_job_progress(job_id: str, db: Session = Depends(get_db)):
    job = db.get(ToonifyJob, job_id)
    if not job:
        raise HTTPException(404, "Job not found")

    initial_status = job.status
    initial_payload = {
        "status": job.status,
        "stage": job.stage,
        "progress": job.progress,
        "timings_ms": job.timings_ms,
    }

    async def event_generator():
        yield {"event": "progress", "data": json.dumps(initial_payload)}
        if initial_status in ("completed", "failed"):
            return

        client = aioredis.from_url(settings.REDIS_URL, decode_responses=True)
        pubsub = client.pubsub()
        await pubsub.subscribe(f"job_progress:{job_id}")
        try:
            async for message in pubsub.listen():
                if message.get("type") != "message":
                    continue
                raw_data = message["data"]
                yield {"event": "progress", "data": raw_data}
                parsed = json.loads(raw_data)
                if parsed.get("status") in ("completed", "failed"):
                    break
                await asyncio.sleep(0.01)
        finally:
            await pubsub.unsubscribe(f"job_progress:{job_id}")
            await pubsub.close()
            await client.aclose()

    return EventSourceResponse(event_generator())