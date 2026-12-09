import os
import cv2
import numpy as np
import onnxruntime as ort


class TiledUpscaler:
    """2x ONNX Real-ESRGAN upscaler with 256px tiling and Lanczos+unsharp fallback."""

    def __init__(self, weight_path: str = "weights/realesrgan_x2.onnx", tile_size: int = 256):
        self.tile_size = tile_size
        self.session = None
        if os.path.exists(weight_path):
            self.session = ort.InferenceSession(
                weight_path, providers=["CUDAExecutionProvider", "CPUExecutionProvider"]
            )

    def upscale(self, rgb: np.ndarray, scale: int = 2) -> np.ndarray:
        h, w, _ = rgb.shape
        if self.session is None:
            up = cv2.resize(rgb, (w * scale, h * scale), interpolation=cv2.INTER_LANCZOS4)
            blur = cv2.GaussianBlur(up, (0, 0), sigmaX=1.2)
            return cv2.addWeighted(up, 1.35, blur, -0.35, 0)

        output = np.zeros((h * scale, w * scale, 3), dtype=np.uint8)
        inp_name = self.session.get_inputs()[0].name
        for y in range(0, h, self.tile_size):
            for x in range(0, w, self.tile_size):
                tile = rgb[y : min(y + self.tile_size, h), x : min(x + self.tile_size, w)]
                tensor = np.transpose(tile.astype(np.float32) / 255.0, (2, 0, 1))[None, ...]
                pred = np.asarray(self.session.run(None, {inp_name: tensor})[0])[0]
                pred_img = np.clip(np.transpose(pred, (1, 2, 0)) * 255.0, 0, 255).astype(np.uint8)
                output[
                    y * scale : (y + tile.shape[0]) * scale,
                    x * scale : (x + tile.shape[1]) * scale,
                ] = pred_img
        return output