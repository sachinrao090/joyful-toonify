import os
import numpy as np
import onnxruntime as ort
from backend.app.services.bandit import EpsilonGreedyBandit
from backend.worker.pipeline.captioner import ComicCaptionerService
from backend.worker.pipeline.doodle import DoodleTranslator


def test_pix2pix_checkpoint_and_features():
    assert os.path.exists("weights/pix2pix_doodle.pth"), "Train Pix2Pix first"
    translator = DoodleTranslator("weights/pix2pix_doodle.pth")
    assert translator.is_trained
    dummy = np.full((256, 256, 3), 255, dtype=np.uint8)
    out, feat = translator.translate(dummy, debug_features=True)
    assert out.shape == (256, 256, 3)
    assert feat is not None and feat.ndim == 3


def test_pix2pix_onnx_inference():
    assert os.path.exists("weights/pix2pix_doodle.onnx"), "Export ONNX first"
    sess = ort.InferenceSession(
        "weights/pix2pix_doodle.onnx",
        providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
    )
    inp = sess.get_inputs()[0].name
    out = sess.run(None, {inp: np.zeros((1, 3, 256, 256), dtype=np.float32)})[0]
    assert out.shape == (1, 3, 256, 256)


def test_comic_captioner_generates_text():
    svc = ComicCaptionerService()
    assert svc.model is not None, "Train captioner first"
    caption = svc.generate(np.full((256, 256, 3), 200, dtype=np.uint8), mode="portrait")
    assert isinstance(caption, str) and len(caption) > 5


def test_epsilon_greedy_bandit_converges():
    bandit = EpsilonGreedyBandit(epsilon=0.1, state_path="")
    for _ in range(30):
        bandit.update("hayao", "download")
        bandit.update("comic_sketch", "regenerate")
    top = bandit.ranked_recommendations()[0]
    assert top["style"] == "hayao" and top["q_value"] > 0.9