import os
import cv2
import numpy as np
import onnxruntime as ort

STYLE_FILES = {
    "jp_face": "AnimeGANv3_JP_face.onnx",
    "hayao": "AnimeGANv3_Hayao_36.onnx",
    "shinkai": "AnimeGANv3_Shinkai_37.onnx",
    "comic_sketch": "AnimeGANv3_PortraitSketch.onnx",
}


class AnimeGANv3Stylizer:
    """ONNX Runtime GPU stylizer for AnimeGANv3 portrait styles."""

    def __init__(self, weights_dir: str = "weights"):
        self.weights_dir = weights_dir
        self.sessions: dict[str, ort.InferenceSession] = {}
        self.providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]

    def _get_session(self, style: str) -> ort.InferenceSession:
        key = style.lower()
        if key not in STYLE_FILES:
            raise ValueError(f"Unknown style '{style}'. Choose from: {list(STYLE_FILES)}")
        if key not in self.sessions:
            path = os.path.join(self.weights_dir, STYLE_FILES[key])
            if not os.path.exists(path):
                raise FileNotFoundError(
                    f"Missing ONNX model: {path}. Run scripts/download_weights.py first."
                )
            opts = ort.SessionOptions()
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            self.sessions[key] = ort.InferenceSession(
                path, sess_options=opts, providers=self.providers
            )
        return self.sessions[key]

    def stylize(
        self,
        rgb: np.ndarray,
        style: str = "jp_face",
        intensity: float = 1.0,
        preserve_color: bool = False,
    ) -> np.ndarray:
        sess = self._get_session(style)
        inp = sess.get_inputs()[0]
        inp_shape = inp.shape
        is_nchw = len(inp_shape) == 4 and inp_shape[1] == 3

        h, w, _ = rgb.shape
        if is_nchw and isinstance(inp_shape[2], int) and isinstance(inp_shape[3], int):
            th, tw = inp_shape[2], inp_shape[3]
        elif (not is_nchw) and isinstance(inp_shape[1], int) and isinstance(inp_shape[2], int):
            th, tw = inp_shape[1], inp_shape[2]
        else:
            th, tw = max(64, (h // 8) * 8), max(64, (w // 8) * 8)

        resized = cv2.resize(rgb, (tw, th), interpolation=cv2.INTER_AREA)
        img = resized.astype(np.float32) / 127.5 - 1.0
        tensor = np.transpose(img, (2, 0, 1))[None, ...] if is_nchw else img[None, ...]

        out = np.asarray(sess.run(None, {inp.name: tensor})[0])[0]
        if is_nchw:
            out = np.transpose(out, (1, 2, 0))
        styled = np.clip((out + 1.0) * 127.5, 0, 255).astype(np.uint8)
        styled = cv2.resize(styled, (w, h), interpolation=cv2.INTER_LANCZOS4)

        if preserve_color:
            orig_lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
            sty_lab = cv2.cvtColor(styled, cv2.COLOR_RGB2LAB)
            merged = np.stack([sty_lab[:, :, 0], orig_lab[:, :, 1], orig_lab[:, :, 2]], axis=-1)
            styled = cv2.cvtColor(merged, cv2.COLOR_LAB2RGB)

        alpha = float(np.clip(intensity, 0.0, 1.0))
        if alpha < 1.0:
            styled = cv2.addWeighted(rgb, 1.0 - alpha, styled, alpha, 0)
        return styled