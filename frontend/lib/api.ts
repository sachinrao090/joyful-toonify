export const API_BASE =
  process.env.NEXT_PUBLIC_API_BASE || "http://localhost:8000";

export type StudioMode = "portrait" | "scene" | "doodle";
export type StyleOption = "jp_face" | "hayao" | "shinkai" | "comic_sketch";
export type BackgroundPreset =
  | "none"
  | "comic_burst"
  | "halftone_pop"
  | "pastel_clouds";

export interface JobUrls {
  input: string | null;
  result: string | null;
  sticker: string | null;
  video: string | null;
  feature_map: string | null;
}

export interface JobDetail {
  job_id: string;
  status: string;
  stage: string;
  progress: number;
  mode: StudioMode;
  style: StyleOption;
  background_preset: BackgroundPreset;
  caption: string;
  urls: JobUrls;
  timings_ms: Record<string, number> | null;
  warnings: string[];
  error: string | null;
  created_at: string | null;
}

export interface RecommendationResponse {
  recommended_style: string;
  policy_mode: "explore" | "exploit";
  rankings: Array<{
    style: string;
    q_value: number;
    pulls: number;
  }>;
}

export async function createToonifyJob(formData: FormData): Promise<{
  job_id: string;
  status: string;
  stream_url: string;
  status_url: string;
}> {
  const res = await fetch(`${API_BASE}/api/v1/jobs`, {
    method: "POST",
    body: formData,
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(err.detail || "Failed to submit job");
  }
  return res.json();
}

export async function fetchJobDetail(jobId: string): Promise<JobDetail> {
  const res = await fetch(`${API_BASE}/api/v1/jobs/${jobId}`, {
    cache: "no-store",
  });
  if (!res.ok) {
    throw new Error("Failed to fetch job details");
  }
  return res.json();
}

export async function fetchRecommendations(): Promise<RecommendationResponse> {
  const res = await fetch(`${API_BASE}/api/v1/recommendations`, {
    cache: "no-store",
  });
  if (!res.ok) {
    throw new Error("Failed to load recommendations");
  }
  return res.json();
}

export async function submitFeedback(
  jobId: string | null,
  style: string,
  event: "download" | "share" | "like" | "regenerate"
): Promise<void> {
  await fetch(`${API_BASE}/api/v1/feedback`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ job_id: jobId, style, event }),
  });
}