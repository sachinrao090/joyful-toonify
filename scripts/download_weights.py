import os
import urllib.request

os.makedirs("weights", exist_ok=True)

WEIGHTS = {
    "weights/face_landmarker.task": (
        "https://storage.googleapis.com/mediapipe-models/"
        "face_landmarker/face_landmarker/float16/1/face_landmarker.task"
    ),
    "weights/AnimeGANv3_Hayao_36.onnx": (
        "https://github.com/TachibanaYoshino/AnimeGANv3/"
        "releases/download/v1.1.0/AnimeGANv3_Hayao_36.onnx"
    ),
    "weights/AnimeGANv3_Shinkai_37.onnx": (
        "https://github.com/TachibanaYoshino/AnimeGANv3/"
        "releases/download/v1.1.0/AnimeGANv3_Shinkai_37.onnx"
    ),
    "weights/AnimeGANv3_JP_face.onnx": (
        "https://huggingface.co/vumichien/AnimeGANv3_JP_face/"
        "resolve/main/AnimeGANv3_JP_face.onnx"
    ),
    "weights/AnimeGANv3_PortraitSketch.onnx": (
        "https://huggingface.co/vumichien/AnimeGANv3_PortraitSketch/"
        "resolve/main/AnimeGANv3_PortraitSketch.onnx"
    ),
}


def main() -> None:
    for dest, url in WEIGHTS.items():
        if os.path.exists(dest) and os.path.getsize(dest) > 100_000:
            print(f"[SKIP] {dest} ({os.path.getsize(dest) / 1e6:.2f} MB)")
            continue
        print(f"[FETCH] {dest} ...")
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req) as resp, open(dest, "wb") as f:
            f.write(resp.read())
        size_mb = os.path.getsize(dest) / 1e6
        if size_mb <= 0.1:
            raise RuntimeError(f"Downloaded file too small ({size_mb:.3f} MB): {url}")
        print(f"[OK]   {dest} ({size_mb:.2f} MB)")


if __name__ == "__main__":
    main()