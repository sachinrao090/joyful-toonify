import os
import cv2
import numpy as np
import onnxruntime as ort


class WhiteboxCartoonizer:
    """Full-scene cartoonizer using ONNX White-box GAN or Surface/Structure/Edge decomposition."""

    def __init__(self, weight_path: str = "weights/whitebox_cartoon.onnx"):
        self.weight_path = weight_path
        self.session = None
        if os.path.exists(weight_path):
            self.session = ort.InferenceSession(
                weight_path, providers=["CUDAExecutionProvider", "CPUExecutionProvider"]
            )

    def _whitebox_representation(self, rgb: np.ndarray) -> np.ndarray:
        h, w, _ = rgb.shape
        small = cv2.pyrDown(rgb)
        for _ in range(4):
            small = cv2.bilateralFilter(small, d=9, sigmaColor=25, sigmaSpace=12)
        surface = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)

        div = 24
        quantized = (surface // div) * div + div // 2

        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        gray = cv2.medianBlur(gray, 5)
        edges = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, blockSize=9, C=5
        )
        edges_rgb = cv2.cvtColor(edges, cv2.COLOR_GRAY2RGB)
        return cv2.bitwise_and(quantized, edges_rgb)

    def stylize(self, rgb: np.ndarray, intensity: float = 1.0) -> np.ndarray:
        if self.session is not None:
            h, w, _ = rgb.shape
            th, tw = max(64, (h // 8) * 8), max(64, (w // 8) * 8)
            bgr = cv2.resize(rgb, (tw, th))[:, :, ::-1].astype(np.float32) / 127.5 - 1.0
            inp = self.session.get_inputs()[0]
            is_nchw = len(inp.shape) == 4 and inp.shape[1] == 3
            tensor = np.transpose(bgr, (2, 0, 1))[None, ...] if is_nchw else bgr[None, ...]
            out = np.asarray(self.session.run(None, {inp.name: tensor})[0])[0]
            if is_nchw:
                out = np.transpose(out, (1, 2, 0))
            styled = np.clip((out + 1.0) * 127.5, 0, 255).astype(np.uint8)[:, :, ::-1]
            styled = cv2.resize(styled, (w, h), interpolation=cv2.INTER_LANCZOS4)
        else:
            styled = self._whitebox_representation(rgb)

        alpha = float(np.clip(intensity, 0.0, 1.0))
        if alpha < 1.0:
            styled = cv2.addWeighted(rgb, 1.0 - alpha, styled, alpha, 0)
        return styled