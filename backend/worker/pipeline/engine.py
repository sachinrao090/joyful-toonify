import time
from dataclasses import dataclass, field
from typing import Callable, Optional
import cv2
import numpy as np

from .align import FaceAligner
from .animegan3 import AnimeGANv3Stylizer
from .composite import JoyfulCompositor
from .doodle import DoodleTranslator
from .segment import BackgroundSegmenter
from .upscale import TiledUpscaler
from .whitebox import WhiteboxCartoonizer


@dataclass
class PipelineConfig:
    mode: str = "portrait"              # portrait | scene | doodle
    style: str = "jp_face"              # jp_face | hayao | shinkai | comic_sketch
    background_preset: str = "none"     # none | comic_burst | halftone_pop | pastel_clouds
    intensity: float = 1.0
    preserve_color: bool = True
    upscale: bool = True
    caption: str = ""
    export_sticker: bool = False
    generate_morph_video: bool = False
    debug_features: bool = False
    max_input_dim: int = 1280


@dataclass
class PipelineResult:
    image_rgb: np.ndarray
    sticker_path: Optional[str] = None
    video_path: Optional[str] = None
    feature_map_rgb: Optional[np.ndarray] = None
    timings_ms: dict[str, float] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)


class ToonifyEngine:
    """Single-instance GPU pipeline registry reused across Celery tasks."""

    def __init__(self, weights_dir: str = "weights"):
        self.aligner = FaceAligner(model_path=f"{weights_dir}/face_landmarker.task")
        self.segmenter = BackgroundSegmenter(model_name="u2netp")
        self.animegan = AnimeGANv3Stylizer(weights_dir=weights_dir)
        self.whitebox = WhiteboxCartoonizer(weight_path=f"{weights_dir}/whitebox_cartoon.onnx")
        self.doodle = DoodleTranslator(weight_path=f"{weights_dir}/pix2pix_doodle.pth")
        self.upscaler = TiledUpscaler(weight_path=f"{weights_dir}/realesrgan_x2.onnx")
        self.compositor = JoyfulCompositor()

    def _safe_resize(self, rgb: np.ndarray, max_dim: int) -> np.ndarray:
        h, w, _ = rgb.shape
        if max(h, w) <= max_dim:
            return rgb
        scale = max_dim / float(max(h, w))
        return cv2.resize(rgb, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)

    def run(
        self,
        rgb: np.ndarray,
        cfg: PipelineConfig,
        sticker_out: Optional[str] = None,
        video_out: Optional[str] = None,
        on_stage: Optional[Callable[[str, int], None]] = None,
    ) -> PipelineResult:
        def notify(stage: str, pct: int) -> None:
            if on_stage:
                on_stage(stage, pct)

        timings: dict[str, float] = {}
        warnings: list[str] = []
        feat_grid: Optional[np.ndarray] = None
        alpha_mask: Optional[np.ndarray] = None

        t_total = time.perf_counter()
        orig = self._safe_resize(rgb, cfg.max_input_dim)
        working = orig.copy()

        # Layer 2: Background Swap / Alpha Mask
        if cfg.mode in ("portrait", "scene") and (
            cfg.background_preset != "none" or cfg.export_sticker
        ):
            notify("segment", 20)
            t0 = time.perf_counter()
            working, alpha_mask = self.segmenter.apply_background(working, cfg.background_preset)
            timings["segment_ms"] = round((time.perf_counter() - t0) * 1000, 1)

        # Layer 1 + Layer 3: Mode-Specific Generation
        if cfg.mode == "portrait":
            notify("align", 35)
            t0 = time.perf_counter()
            aligned_crops, meta = self.aligner.extract_all(working)
            timings["align_ms"] = round((time.perf_counter() - t0) * 1000, 1)
            if not meta.get("face_found"):
                warnings.append("No face detected; applied full-frame stylization fallback.")

            notify("stylize", 55)
            t0 = time.perf_counter()
            toon_crops = [
                self.animegan.stylize(
                    crop,
                    style=cfg.style,
                    intensity=cfg.intensity,
                    preserve_color=cfg.preserve_color,
                )
                for crop in aligned_crops
            ]
            bg_styled = self.animegan.stylize(
                working,
                style=cfg.style,
                intensity=cfg.intensity,
                preserve_color=cfg.preserve_color,
            )
            styled = self.aligner.paste_all(bg_styled, toon_crops, meta)
            timings["stylize_ms"] = round((time.perf_counter() - t0) * 1000, 1)

        elif cfg.mode == "scene":
            notify("stylize", 55)
            t0 = time.perf_counter()
            styled = self.whitebox.stylize(working, intensity=cfg.intensity)
            timings["stylize_ms"] = round((time.perf_counter() - t0) * 1000, 1)

        elif cfg.mode == "doodle":
            notify("stylize", 55)
            t0 = time.perf_counter()
            styled, feat_grid = self.doodle.translate(working, debug_features=cfg.debug_features)
            if not self.doodle.is_trained:
                warnings.append(
                    "Pix2Pix running with untrained weights; run training/train_pix2pix.py first."
                )
            timings["stylize_ms"] = round((time.perf_counter() - t0) * 1000, 1)
        else:
            raise ValueError(f"Unsupported mode: {cfg.mode}")

        # Layer 4: Super-Resolution
        if cfg.upscale and max(styled.shape[:2]) <= 1024:
            notify("upscale", 75)
            t0 = time.perf_counter()
            styled = self.upscaler.upscale(styled, scale=2)
            timings["upscale_ms"] = round((time.perf_counter() - t0) * 1000, 1)

        # Layer 5: Compositing, Sticker & Morph Video
        notify("composite", 90)
        t0 = time.perf_counter()
        final_img = self.compositor.add_comic_caption(styled, cfg.caption)

        saved_sticker: Optional[str] = None
        if cfg.export_sticker and sticker_out:
            if alpha_mask is None:
                _, alpha_mask = self.segmenter.apply_background(orig, "none")
            saved_sticker = self.compositor.export_whatsapp_sticker(
                final_img, alpha_mask, sticker_out
            )

        saved_video: Optional[str] = None
        if cfg.generate_morph_video and video_out:
            saved_video = self.compositor.render_morph_video(orig, final_img, video_out)

        timings["composite_ms"] = round((time.perf_counter() - t0) * 1000, 1)
        timings["total_ms"] = round((time.perf_counter() - t_total) * 1000, 1)
        notify("done", 100)

        return PipelineResult(
            image_rgb=final_img,
            sticker_path=saved_sticker,
            video_path=saved_video,
            feature_map_rgb=feat_grid,
            timings_ms=timings,
            warnings=warnings,
        )