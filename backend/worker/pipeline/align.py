import os
import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision


class FaceAligner:
    """Multi-face affine eye-line aligner using MediaPipe Tasks FaceLandmarker."""

    LEFT_EYE_IDX = (33, 133)
    RIGHT_EYE_IDX = (362, 263)

    def __init__(
        self,
        model_path: str = "weights/face_landmarker.task",
        target_size: int = 512,
        max_faces: int = 5,
    ):
        self.target_size = target_size
        self.landmarker = None
        if os.path.exists(model_path):
            options = mp_vision.FaceLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=model_path),
                running_mode=mp_vision.RunningMode.IMAGE,
                num_faces=max_faces,
            )
            self.landmarker = mp_vision.FaceLandmarker.create_from_options(options)

    def extract_all(self, rgb: np.ndarray) -> tuple[list[np.ndarray], dict]:
        """Returns (list_of_aligned_512_crops, metadata) for all detected faces."""
        h, w, _ = rgb.shape
        if self.landmarker is None:
            resized = cv2.resize(rgb, (self.target_size, self.target_size), interpolation=cv2.INTER_AREA)
            return [resized], {"face_found": False, "matrices": [], "orig_size": (w, h)}

        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        result = self.landmarker.detect(mp_img)
        if not result.face_landmarks:
            resized = cv2.resize(rgb, (self.target_size, self.target_size), interpolation=cv2.INTER_AREA)
            return [resized], {"face_found": False, "matrices": [], "orig_size": (w, h)}

        crops: list[np.ndarray] = []
        matrices: list[np.ndarray] = []

        for landmarks in result.face_landmarks:
            pts = np.array([[lm.x * w, lm.y * h] for lm in landmarks], dtype=np.float32)
            left_eye = pts[list(self.LEFT_EYE_IDX)].mean(axis=0)
            right_eye = pts[list(self.RIGHT_EYE_IDX)].mean(axis=0)
            dy = float(right_eye[1] - left_eye[1])
            dx = float(right_eye[0] - left_eye[0])
            angle_deg = float(np.degrees(np.arctan2(dy, dx)))
            eye_dist = float(np.hypot(dx, dy))

            x_min, y_min = pts.min(axis=0)
            x_max, y_max = pts.max(axis=0)
            face_span = max(float(x_max - x_min), float(y_max - y_min), eye_dist * 2.4)
            crop_size = face_span * 1.75
            scale = self.target_size / max(crop_size, 1.0)

            cx = float((x_min + x_max) * 0.5)
            cy = float(y_min + (y_max - y_min) * 0.44)

            M = cv2.getRotationMatrix2D((cx, cy), angle_deg, scale)
            M[0, 2] += (self.target_size * 0.5) - cx
            M[1, 2] += (self.target_size * 0.5) - cy

            aligned = cv2.warpAffine(
                rgb,
                M,
                (self.target_size, self.target_size),
                flags=cv2.INTER_LANCZOS4,
                borderMode=cv2.BORDER_REFLECT_101,
            )
            crops.append(aligned)
            matrices.append(M)

        return crops, {"face_found": True, "matrices": matrices, "orig_size": (w, h)}

    def paste_all(
        self, orig_rgb: np.ndarray, stylized_crops: list[np.ndarray], meta: dict
    ) -> np.ndarray:
        """Inverse-warps and blends every aligned cartoon face back into the frame."""
        w, h = meta["orig_size"]
        if not meta.get("face_found"):
            return cv2.resize(stylized_crops[0], (w, h), interpolation=cv2.INTER_LANCZOS4)

        s = self.target_size
        base_mask = np.zeros((s, s), dtype=np.float32)
        cv2.ellipse(base_mask, (s // 2, s // 2), (int(s * 0.42), int(s * 0.44)), 0, 0, 360, 1.0, -1)
        base_mask = cv2.GaussianBlur(base_mask, (41, 41), 0)

        canvas = orig_rgb.astype(np.float32)
        for crop, M in zip(stylized_crops, meta["matrices"]):
            M_inv = cv2.invertAffineTransform(M)
            warped_face = cv2.warpAffine(
                crop, M_inv, (w, h), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REPLICATE
            )
            warped_mask = cv2.warpAffine(
                base_mask,
                M_inv,
                (w, h),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0.0,
            )[..., None]
            canvas = warped_face.astype(np.float32) * warped_mask + canvas * (1.0 - warped_mask)

        return np.clip(canvas, 0, 255).astype(np.uint8)