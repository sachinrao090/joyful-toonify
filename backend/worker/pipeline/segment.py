import numpy as np
from PIL import Image
from rembg import new_session, remove


class BackgroundSegmenter:
    """Foreground segmentation and procedural comic/pastel backdrop compositing."""

    def __init__(self, model_name: str = "u2netp"):
        self.model_name = model_name
        self.session = None

    def _ensure_loaded(self) -> None:
        if self.session is None:
            self.session = new_session(
                self.model_name,
                providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
            )

    def get_foreground_rgba(self, rgb: np.ndarray) -> np.ndarray:
        self._ensure_loaded()
        pil_out = remove(Image.fromarray(rgb), session=self.session)
        return np.array(pil_out.convert("RGBA"))

    def _make_backdrop(self, h: int, w: int, preset: str) -> np.ndarray:
        y, x = np.ogrid[:h, :w]
        cx, cy = w / 2.0, h / 2.0

        if preset == "comic_burst":
            angles = np.arctan2(y - cy, x - cx)
            rays = (np.sin(angles * 16) > 0).astype(np.uint8)
            bg = np.zeros((h, w, 3), dtype=np.uint8)
            bg[rays == 1] = [255, 223, 51]
            bg[rays == 0] = [255, 111, 60]
            return bg

        if preset == "halftone_pop":
            bg = np.full((h, w, 3), [56, 189, 248], dtype=np.uint8)
            yy, xx = np.mgrid[:h, :w]
            dots = ((xx % 20 - 10) ** 2 + (yy % 20 - 10) ** 2) < 28
            bg[dots] = [254, 240, 138]
            return bg

        dist = np.sqrt((x - cx) ** 2 + (y - cy) ** 2)
        norm = np.clip(dist / max(cx, cy), 0.0, 1.0)[..., None]
        center_col = np.array([255, 245, 214], dtype=np.float32)
        edge_col = np.array([135, 206, 250], dtype=np.float32)
        return (center_col * (1.0 - norm) + edge_col * norm).astype(np.uint8)

    def apply_background(self, rgb: np.ndarray, preset: str) -> tuple[np.ndarray, np.ndarray]:
        rgba = self.get_foreground_rgba(rgb)
        alpha = rgba[:, :, 3]
        if not preset or preset == "none":
            return rgb, alpha

        h, w, _ = rgb.shape
        bg = self._make_backdrop(h, w, preset)
        a_norm = (alpha.astype(np.float32) / 255.0)[..., None]
        comp = rgba[:, :, :3].astype(np.float32) * a_norm + bg.astype(np.float32) * (1.0 - a_norm)
        return np.clip(comp, 0, 255).astype(np.uint8), alpha