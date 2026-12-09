import os
import sys
import time
import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn

sys.path.insert(0, os.getcwd())
from backend.worker.pipeline.doodle import Pix2PixGenerator


class ExportablePix2Pix(nn.Module):
    """Thin wrapper ensuring a single clean tensor output for ONNX export."""

    def __init__(self, gen: Pix2PixGenerator):
        super().__init__()
        self.gen = gen

    def forward(self, sketch: torch.Tensor) -> torch.Tensor:
        return self.gen(sketch, return_features=False)


def main() -> None:
    pth_path = "weights/pix2pix_doodle.pth"
    onnx_path = "weights/pix2pix_doodle.onnx"
    if not os.path.exists(pth_path):
        raise FileNotFoundError(f"Run training/train_pix2pix.py first to create {pth_path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gen = Pix2PixGenerator()
    gen.load_state_dict(torch.load(pth_path, map_location="cpu", weights_only=True))
    gen.eval()
    wrapper = ExportablePix2Pix(gen).eval()

    dummy_cpu = torch.randn(1, 3, 256, 256, dtype=torch.float32)
    print(f"[EXPORT] Exporting {pth_path} -> {onnx_path} (opset 18, dynamo=True)...")
    torch.onnx.export(
        wrapper,
        (dummy_cpu,),
        onnx_path,
        input_names=["sketch"],
        output_names=["cartoon"],
        opset_version=18,
        dynamo=True,
        external_data=False,
    )
    onnx.checker.check_model(onnx_path)
    size_mb = os.path.getsize(onnx_path) / 1e6
    print(f"[OK] ONNX graph validated ({size_mb:.1f} MB)")

    # Parity & Latency Benchmark (PyTorch CUDA vs ONNX Runtime CUDA)
    wrapper_gpu = wrapper.to(device).eval()
    dummy_gpu = dummy_cpu.to(device)
    dummy_np = dummy_cpu.numpy()

    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    ort_sess = ort.InferenceSession(
        onnx_path, sess_options=opts, providers=["CUDAExecutionProvider", "CPUExecutionProvider"]
    )
    inp_name = ort_sess.get_inputs()[0].name

    with torch.inference_mode():
        pt_out = wrapper_gpu(dummy_gpu).cpu().numpy()
    ort_out = np.asarray(ort_sess.run(None, {inp_name: dummy_np})[0])

    max_diff = float(np.abs(pt_out - ort_out).max())
    mean_diff = float(np.abs(pt_out - ort_out).mean())
    print(f"[PARITY] Max abs diff: {max_diff:.6f} | Mean abs diff: {mean_diff:.6f}")

    # Warmup
    for _ in range(10):
        with torch.inference_mode():
            _ = wrapper_gpu(dummy_gpu)
        _ = ort_sess.run(None, {inp_name: dummy_np})
    if device.type == "cuda":
        torch.cuda.synchronize()

    # Timed 50-iteration benchmark
    runs = 50
    t0 = time.perf_counter()
    for _ in range(runs):
        with torch.inference_mode():
            _ = wrapper_gpu(dummy_gpu)
    if device.type == "cuda":
        torch.cuda.synchronize()
    pt_ms = (time.perf_counter() - t0) * 1000 / runs

    t0 = time.perf_counter()
    for _ in range(runs):
        _ = ort_sess.run(None, {inp_name: dummy_np})
    ort_ms = (time.perf_counter() - t0) * 1000 / runs

    print("\n=== Benchmark: PyTorch vs. ONNX Runtime GPU (256x256 Pix2Pix) ===")
    print(f"  PyTorch CUDA      : {pt_ms:.2f} ms / image")
    print(f"  ONNX Runtime CUDA : {ort_ms:.2f} ms / image  ({pt_ms / max(ort_ms, 1e-6):.2f}x speedup)")
    print(f"  Active ORT EPs    : {ort_sess.get_providers()}")


if __name__ == "__main__":
    main()