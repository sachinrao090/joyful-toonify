import json
import os
import httpx

API_BASE = "http://localhost:8000"


def main() -> None:
    sample = "samples/test.jpg"
    if not os.path.exists(sample):
        raise FileNotFoundError(f"Place a test image at {sample} first.")

    with httpx.Client(timeout=60.0) as client:
        # 1. Health Check
        health = client.get(f"{API_BASE}/health").json()
        print("[1/5] Health:", health)
        assert health["status"] == "ok", f"Backend unhealthy: {health}"

        # 2. Submit Async Portrait Job (Auto-Caption + Sticker)
        with open(sample, "rb") as f:
            resp = client.post(
                f"{API_BASE}/api/v1/jobs",
                files={"file": ("test.jpg", f, "image/jpeg")},
                data={
                    "mode": "portrait",
                    "style": "hayao",
                    "background_preset": "comic_burst",
                    "preserve_color": "true",
                    "upscale": "true",
                    "auto_caption": "true",
                    "export_sticker": "true",
                },
            )
        resp.raise_for_status()
        job_info = resp.json()
        job_id = job_info["job_id"]
        print(f"[2/5] Queued Job: {job_id}")

        # 3. Stream Live SSE Progress
        print("[3/5] Streaming SSE Progress:")
        with client.stream("GET", f"{API_BASE}/api/v1/jobs/{job_id}/stream") as stream:
            for line in stream.iter_lines():
                if line.startswith("data:"):
                    evt = json.loads(line.removeprefix("data:").strip())
                    print("      ->", evt)
                    if evt.get("status") in ("completed", "failed"):
                        break

        # 4. Fetch Completed Job & Verify MinIO Presigned URLs
        final = client.get(f"{API_BASE}/api/v1/jobs/{job_id}").json()
        assert final["status"] == "completed", f"Job failed: {final}"
        print(f"[4/5] Completed in {final['timings_ms']['total_ms']} ms | Auto-Caption: \"{final['caption']}\"")

        res_img = client.get(final["urls"]["result"])
        assert res_img.status_code == 200 and len(res_img.content) > 10_000
        with open("outputs/api_result.png", "wb") as f:
            f.write(res_img.content)

        if final["urls"]["sticker"]:
            stk = client.get(final["urls"]["sticker"])
            assert stk.status_code == 200
            with open("outputs/api_sticker.webp", "wb") as f:
                f.write(stk.content)
        print("      Saved outputs/api_result.png and outputs/api_sticker.webp from MinIO!")

        # 5. RL Bandit Feedback & Recommendations
        fb = client.post(
            f"{API_BASE}/api/v1/feedback",
            json={"job_id": job_id, "style": "hayao", "event": "download"},
        ).json()
        recs = client.get(f"{API_BASE}/api/v1/recommendations").json()
        print("[5/5] Bandit Update:", fb, "| Top Rec:", recs["recommended_style"])


if __name__ == "__main__":
    main()