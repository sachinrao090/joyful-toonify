import os
import subprocess
import tempfile
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


class JoyfulCompositor:
    """Comic caption banners, WhatsApp/Telegram die-cut stickers, and H.264 morph videos."""

    def add_comic_caption(self, rgb: np.ndarray, caption: str) -> np.ndarray:
        if not caption or not caption.strip():
            return rgb
        pil_img = Image.fromarray(rgb)
        draw = ImageDraw.Draw(pil_img)
        w, h = pil_img.size
        bar_h = max(56, h // 11)

        draw.rectangle([(0, h - bar_h), (w, h)], fill=(255, 230, 40), outline=(0, 0, 0), width=4)
        try:
            font = ImageFont.truetype(
                "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
                size=max(18, bar_h // 2),
            )
        except OSError:
            font = ImageFont.load_default()

        bbox = draw.textbbox((0, 0), caption, font=font)
        tw = bbox[2] - bbox[0]
        th = bbox[3] - bbox[1]
        draw.text(
            ((w - tw) // 2, h - bar_h + (bar_h - th) // 2 - 2),
            caption,
            fill=(15, 15, 15),
            font=font,
        )
        return np.array(pil_img)

    def export_whatsapp_sticker(
        self, rgb: np.ndarray, alpha_mask: np.ndarray, out_path: str
    ) -> str:
        h, w, _ = rgb.shape
        mask = cv2.resize(alpha_mask, (w, h), interpolation=cv2.INTER_LINEAR)
        k = max(15, (min(w, h) // 24) | 1)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        dilated = cv2.dilate(mask, kernel, iterations=1)

        sticker_rgba = np.zeros((h, w, 4), dtype=np.uint8)
        sticker_rgba[:, :, :3] = 255
        sticker_rgba[:, :, 3] = dilated
        fg_a = (mask.astype(np.float32) / 255.0)[..., None]
        sticker_rgba[:, :, :3] = (
            rgb.astype(np.float32) * fg_a + 255.0 * (1.0 - fg_a)
        ).astype(np.uint8)

        Image.fromarray(sticker_rgba).resize((512, 512), Image.Resampling.LANCZOS).save(
            out_path, format="WEBP", lossless=False, quality=90
        )
        return out_path

    def render_morph_video(
        self, orig_rgb: np.ndarray, styled_rgb: np.ndarray, out_mp4: str, fps: int = 24
    ) -> str:
        h, w, _ = styled_rgb.shape
        even_w, even_h = (w // 2) * 2, (h // 2) * 2
        orig_r = cv2.resize(orig_rgb, (even_w, even_h), interpolation=cv2.INTER_AREA)
        styl_r = cv2.resize(styled_rgb, (even_w, even_h), interpolation=cv2.INTER_AREA)

        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
            raw_mp4 = tmp.name

        fourcc = cv2.VideoWriter.fourcc(*"mp4v")
        writer = cv2.VideoWriter(raw_mp4, fourcc, fps, (even_w, even_h))
        for i in range(fps * 3):
            t = float(np.clip((i - fps * 0.5) / (fps * 2.0), 0.0, 1.0))
            alpha = t * t * (3.0 - 2.0 * t)
            frame = cv2.addWeighted(orig_r, 1.0 - alpha, styl_r, alpha, 0)
            writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
        writer.release()

        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-i",
                raw_mp4,
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                out_mp4,
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=True,
        )
        os.remove(raw_mp4)
        return out_mp4