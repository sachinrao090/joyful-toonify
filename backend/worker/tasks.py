import json
import os
import tempfile
import cv2
import numpy as np
import redis
import torch

from backend.app.core.config import settings
from backend.app.db.models import SessionLocal, ToonifyJob
from backend.app.services.storage import storage
from backend.worker.celery_app import celery_app
from backend.worker.pipeline.captioner import ComicCaptionerService
from backend.worker.pipeline.engine import PipelineConfig, ToonifyEngine

_engine: ToonifyEngine | None = None
_captioner: ComicCaptionerService | None = None
_redis = redis.Redis.from_url(settings.REDIS_URL, decode_responses=True)


def _get_models() -> tuple[ToonifyEngine, ComicCaptionerService]:
    global _engine, _captioner
    if _engine is None:
        _engine = ToonifyEngine(weights_dir=settings.WEIGHTS_DIR)
        _captioner = ComicCaptionerService(
            weight_path=f"{settings.WEIGHTS_DIR}/captioner_gru.pth",
            vocab_path=f"{settings.WEIGHTS_DIR}/caption_vocab.json",
            rnn_type="gru",
        )
        # 1-frame GPU warmup so cuDNN kernels cache before the first live user request
        dummy = np.full((256, 256, 3), 180, dtype=np.uint8)
        _engine.animegan.stylize(dummy, style="jp_face")
        _engine.segmenter.apply_background(dummy, "none")
    assert _captioner is not None
    return _engine, _captioner


def _publish_event(job_id: str, payload: dict) -> None:
    _redis.publish(f"job_progress:{job_id}", json.dumps(payload))


def _encode_png(rgb: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    if not ok:
        raise RuntimeError("Failed to encode PNG output.")
    return buf.tobytes()


@celery_app.task(name="toonify.process_job")
def process_toonify_job(job_id: str, params: dict) -> dict:
    db = SessionLocal()
    try:
        job = db.get(ToonifyJob, job_id)
        if job is None:
            return {"error": f"Job {job_id} not found"}

        job.status = "processing"
        job.stage = "loading"
        job.progress = 10
        db.commit()
        _publish_event(job_id, {"status": "processing", "stage": "loading", "progress": 10})

        engine, captioner = _get_models()
        raw = storage.download_bytes(job.input_key)
        arr = np.frombuffer(raw, dtype=np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError("Uploaded file could not be decoded as an image.")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

        caption = (params.get("caption") or "").strip()
        if not caption and params.get("auto_caption", False):
            caption = captioner.generate(rgb, mode=params.get("mode", "portrait"))
            job.caption = caption

        def on_stage(stage: str, pct: int) -> None:
            job.stage = stage
            job.progress = pct
            db.commit()
            _publish_event(job_id, {"status": "processing", "stage": stage, "progress": pct})

        cfg = PipelineConfig(
            mode=params.get("mode", "portrait"),
            style=params.get("style", "jp_face"),
            background_preset=params.get("background_preset", "none"),
            intensity=float(params.get("intensity", 1.0)),
            preserve_color=bool(params.get("preserve_color", True)),
            upscale=bool(params.get("upscale", True)),
            caption=caption,
            export_sticker=bool(params.get("export_sticker", False)),
            generate_morph_video=bool(params.get("generate_morph_video", False)),
            debug_features=bool(params.get("debug_features", False)),
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            sticker_tmp = os.path.join(tmpdir, "sticker.webp") if cfg.export_sticker else None
            video_tmp = os.path.join(tmpdir, "morph.mp4") if cfg.generate_morph_video else None

            result = engine.run(
                rgb,
                cfg,
                sticker_out=sticker_tmp,
                video_out=video_tmp,
                on_stage=on_stage,
            )

            res_key = f"jobs/{job_id}/result.png"
            storage.upload_bytes(res_key, _encode_png(result.image_rgb), "image/png")
            job.result_key = res_key

            if result.sticker_path and os.path.exists(result.sticker_path):
                s_key = f"jobs/{job_id}/sticker.webp"
                storage.upload_file(s_key, result.sticker_path, "image/webp")
                job.sticker_key = s_key

            if result.video_path and os.path.exists(result.video_path):
                v_key = f"jobs/{job_id}/morph.mp4"
                storage.upload_file(v_key, result.video_path, "video/mp4")
                job.video_key = v_key

            if result.feature_map_rgb is not None:
                f_key = f"jobs/{job_id}/cnn_features.png"
                storage.upload_bytes(f_key, _encode_png(result.feature_map_rgb), "image/png")
                job.feature_map_key = f_key

        job.status = "completed"
        job.stage = "done"
        job.progress = 100
        job.timings_ms = result.timings_ms
        job.warnings = result.warnings
        db.commit()

        _publish_event(
            job_id,
            {
                "status": "completed",
                "stage": "done",
                "progress": 100,
                "timings_ms": result.timings_ms,
                "caption": job.caption,
            },
        )
        return {"job_id": job_id, "status": "completed", "timings_ms": result.timings_ms}

    except Exception as exc:
        if "job" in locals() and job is not None:
            job.status = "failed"
            job.stage = "error"
            job.error_message = str(exc)
            db.commit()
        _publish_event(job_id, {"status": "failed", "stage": "error", "error": str(exc)})
        raise
    finally:
        db.close()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()