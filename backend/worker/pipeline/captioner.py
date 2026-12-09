import json
import os
import cv2
import numpy as np
import torch

from training.train_captioner import ComicCaptionDecoder


class ComicCaptionerService:
    """Generates punchy comic captions from image visual cues using trained GRU/LSTM."""

    def __init__(
        self,
        weight_path: str = "weights/captioner_gru.pth",
        vocab_path: str = "weights/caption_vocab.json",
        rnn_type: str = "gru",
    ):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = None
        self.vocab: dict[str, int] = {}
        self.inv_vocab: dict[int, str] = {}

        if os.path.exists(weight_path) and os.path.exists(vocab_path):
            with open(vocab_path, encoding="utf-8") as f:
                self.vocab = json.load(f)
            self.inv_vocab = {idx: tok for tok, idx in self.vocab.items()}
            self.model = ComicCaptionDecoder(
                vocab_size=len(self.vocab), rnn_type=rnn_type
            ).to(self.device)
            self.model.load_state_dict(
                torch.load(weight_path, map_location=self.device, weights_only=True)
            )
            self.model.eval()

    def _extract_visual_signature(self, rgb: np.ndarray, mode: str) -> torch.Tensor:
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        mean_v = float(hsv[:, :, 2].mean()) / 255.0
        mean_s = float(hsv[:, :, 1].mean()) / 255.0

        if mode == "doodle":
            cid = 4
        elif mode == "scene":
            cid = 3
        elif mean_s > 0.45:
            cid = 2
        elif mean_v < 0.45:
            cid = 1
        else:
            cid = 0

        feat = torch.zeros(16, dtype=torch.float32)
        feat[cid * 3 : cid * 3 + 3] = 1.0
        feat[15] = mean_v
        return feat.unsqueeze(0).to(self.device)

    @torch.inference_mode()
    def generate(self, rgb: np.ndarray, mode: str = "portrait", temperature: float = 0.8) -> str:
        if self.model is None:
            return "JOYFUL TOONIFY STUDIO!"

        vis = self._extract_visual_signature(rgb, mode)
        tok = torch.tensor([[self.vocab["<bos>"]]], dtype=torch.long, device=self.device)
        words: list[str] = []

        for _ in range(12):
            logits = self.model(vis, tok)[:, -1, :] / max(temperature, 0.1)
            probs = torch.softmax(logits, dim=-1)
            nxt = int(torch.multinomial(probs, num_samples=1).item())
            if nxt in (self.vocab["<eos>"], self.vocab["<pad>"]):
                break
            words.append(self.inv_vocab.get(nxt, ""))
            tok = torch.cat([tok, torch.tensor([[nxt]], device=self.device)], dim=1)

        return (" ".join(words).strip() or "JOYFUL TOONIFY STUDIO!").upper()