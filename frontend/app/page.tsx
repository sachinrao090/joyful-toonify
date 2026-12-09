"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import {
  Download,
  Film,
  Heart,
  Image as ImageIcon,
  Layers,
  Pencil,
  QrCode,
  RefreshCw,
  Share2,
  Sparkles,
  Sticker,
  Upload,
} from "lucide-react";

import BeforeAfterSlider from "@/components/BeforeAfterSlider";
import DoodleCanvas from "@/components/DoodleCanvas";
import QrModal from "@/components/QrModal";
import {
  API_BASE,
  BackgroundPreset,
  JobDetail,
  RecommendationResponse,
  StudioMode,
  StyleOption,
  createToonifyJob,
  fetchJobDetail,
  fetchRecommendations,
  submitFeedback,
} from "@/lib/api";

const STYLES: Array<{ id: StyleOption; label: string; desc: string }> = [
  { id: "hayao", label: "Hayao (Ghibli)", desc: "Warm cel-shading, sharp beards & glasses" },
  { id: "jp_face", label: "JP Anime Face", desc: "Crisp modern anime portrait styling" },
  { id: "shinkai", label: "Shinkai Glow", desc: "Vibrant cinematic sky & contrast" },
  { id: "comic_sketch", label: "Comic Sketch", desc: "Bold hand-inked pencil portrait" },
];

const BACKGROUNDS: Array<{ id: BackgroundPreset; label: string }> = [
  { id: "none", label: "Keep Original" },
  { id: "comic_burst", label: "Comic Burst" },
  { id: "halftone_pop", label: "Halftone Pop" },
  { id: "pastel_clouds", label: "Pastel Sky" },
];

export default function StudioPage() {
  const [mode, setMode] = useState<StudioMode>("portrait");
  const [style, setStyle] = useState<StyleOption>("hayao");
  const [bgPreset, setBgPreset] = useState<BackgroundPreset>("comic_burst");
  const [intensity, setIntensity] = useState(1.0);
  const [preserveColor, setPreserveColor] = useState(true);
  const [upscale, setUpscale] = useState(true);
  const [autoCaption, setAutoCaption] = useState(true);
  const [caption, setCaption] = useState("");
  const [exportSticker, setExportSticker] = useState(true);
  const [generateVideo, setGenerateVideo] = useState(false);
  const [debugFeatures, setDebugFeatures] = useState(true);

  const [file, setFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);

  const [isRunning, setIsRunning] = useState(false);
  const [stage, setStage] = useState("idle");
  const [progress, setProgress] = useState(0);
  const [jobDetail, setJobDetail] = useState<JobDetail | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [showXray, setShowXray] = useState(false);
  const [qrUrl, setQrUrl] = useState<string | null>(null);

  const [recs, setRecs] = useState<RecommendationResponse | null>(null);
  const [feedbackToast, setFeedbackToast] = useState<string | null>(null);
  const eventSourceRef = useRef<EventSource | null>(null);

  const loadRecommendations = useCallback(async () => {
    try {
      const data = await fetchRecommendations();
      setRecs(data);
    } catch {
      // Backend might be restarting
    }
  }, []);

  useEffect(() => {
    loadRecommendations();
    return () => {
      eventSourceRef.current?.close();
    };
  }, [loadRecommendations]);

  const handleFileChange = (selected: File | null) => {
    if (!selected) return;
    setFile(selected);
    setPreviewUrl(URL.createObjectURL(selected));
    setJobDetail(null);
    setErrorMsg(null);
  };

  const handleDoodleExport = useCallback((doodleFile: File, dataUrl: string) => {
    setFile(doodleFile);
    setPreviewUrl(dataUrl);
  }, []);

  const handleRun = async () => {
    if (!file) {
      setErrorMsg("Upload a photo or draw on the Doodle canvas first.");
      return;
    }

    eventSourceRef.current?.close();
    setIsRunning(true);
    setErrorMsg(null);
    setStage("uploading");
    setProgress(5);

    try {
      const fd = new FormData();
      fd.append("file", file);
      fd.append("mode", mode);
      fd.append("style", style);
      fd.append("background_preset", mode === "doodle" ? "none" : bgPreset);
      fd.append("intensity", String(intensity));
      fd.append("preserve_color", String(preserveColor));
      fd.append("upscale", String(mode === "doodle" ? false : upscale));
      fd.append("caption", caption);
      fd.append("auto_caption", String(autoCaption));
      fd.append("export_sticker", String(mode === "doodle" ? false : exportSticker));
      fd.append("generate_morph_video", String(mode === "doodle" ? false : generateVideo));
      fd.append("debug_features", String(mode === "doodle" ? debugFeatures : false));

      const queued = await createToonifyJob(fd);
      setStage("queued");
      setProgress(10);

      const es = new EventSource(`${API_BASE}${queued.stream_url}`);
      eventSourceRef.current = es;

      es.addEventListener("progress", async (evt) => {
        try {
          const payload = JSON.parse((evt as MessageEvent).data);
          setStage(payload.stage || payload.status);
          if (typeof payload.progress === "number") {
            setProgress(payload.progress);
          }

          if (payload.status === "completed") {
            es.close();
            const full = await fetchJobDetail(queued.job_id);
            setJobDetail(full);
            setIsRunning(false);
          } else if (payload.status === "failed") {
            es.close();
            setErrorMsg(payload.error || "Processing failed on GPU worker.");
            setIsRunning(false);
          }
        } catch {
          // Ignore malformed SSE chunks
        }
      });

      es.onerror = async () => {
        es.close();
        try {
          const full = await fetchJobDetail(queued.job_id);
          if (full.status === "completed") {
            setJobDetail(full);
          } else if (full.status === "failed") {
            setErrorMsg(full.error || "Worker error");
          }
        } finally {
          setIsRunning(false);
        }
      };
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Request failed");
      setIsRunning(false);
    }
  };

  const handleFeedback = async (
    event: "download" | "share" | "like" | "regenerate"
  ) => {
    const activeStyle = mode === "scene" ? "scene_whitebox" : style;
    await submitFeedback(jobDetail?.job_id ?? null, activeStyle, event);
    await loadRecommendations();
    setFeedbackToast(`RL Bandit updated (${activeStyle}: ${event})`);
    setTimeout(() => setFeedbackToast(null), 2600);
    if (event === "regenerate") {
      handleRun();
    }
  };

  return (
    <main className="min-h-screen bg-slate-950 text-slate-100">
      {/* Top Navbar */}
      <header className="border-b border-slate-800/80 bg-slate-950/90 backdrop-blur sticky top-0 z-30">
        <div className="mx-auto flex max-w-7xl items-center justify-between px-6 py-4">
          <div className="flex items-center gap-3">
            <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-amber-400 text-slate-950 font-black text-lg">
              JT
            </div>
            <div>
              <h1 className="text-lg font-extrabold tracking-tight text-white">
                Joyful Toonify Studio
              </h1>
              <p className="text-xs text-slate-400">
                RTX 5060 GPU Pipeline · AnimeGANv3 · Pix2Pix · GRU Captioner · RL Bandit
              </p>
            </div>
          </div>

          {recs && (
            <div className="hidden md:flex items-center gap-2 rounded-full border border-amber-400/30 bg-amber-400/10 px-4 py-1.5 text-xs">
              <Sparkles className="h-3.5 w-3.5 text-amber-400" />
              <span className="text-slate-300">Bandit Pick:</span>
              <span className="font-bold text-amber-300 uppercase">
                {recs.recommended_style}
              </span>
              <span className="text-slate-500">({recs.policy_mode})</span>
            </div>
          )}
        </div>
      </header>

      <div className="mx-auto grid max-w-7xl grid-cols-1 gap-6 px-6 py-8 lg:grid-cols-12">
        {/* Left Control Column */}
        <section className="space-y-5 lg:col-span-5">
          {/* Mode Tabs */}
          <div className="grid grid-cols-3 gap-2 rounded-2xl border border-slate-800 bg-slate-900 p-1.5">
            {(
              [
                { id: "portrait", label: "Portrait", icon: ImageIcon },
                { id: "scene", label: "Group / Scene", icon: Layers },
                { id: "doodle", label: "Doodle Pad", icon: Pencil },
              ] as const
            ).map(({ id, label, icon: Icon }) => (
              <button
                key={id}
                type="button"
                onClick={() => {
                  setMode(id);
                  setJobDetail(null);
                  setErrorMsg(null);
                }}
                className={`flex items-center justify-center gap-1.5 rounded-xl py-2.5 text-xs font-bold transition ${
                  mode === id
                    ? "bg-amber-400 text-slate-950 shadow"
                    : "text-slate-400 hover:bg-slate-800 hover:text-white"
                }`}
              >
                <Icon className="h-4 w-4" /> {label}
              </button>
            ))}
          </div>

          {/* Input Zone: File Upload OR Doodle Canvas */}
          <div className="rounded-2xl border border-slate-800 bg-slate-900/60 p-4">
            {mode === "doodle" ? (
              <DoodleCanvas onExportFile={handleDoodleExport} />
            ) : (
              <label className="flex cursor-pointer flex-col items-center justify-center rounded-xl border-2 border-dashed border-slate-700 bg-slate-950/60 p-6 text-center transition hover:border-amber-400/70">
                <Upload className="h-7 w-7 text-amber-400 mb-2" />
                <span className="text-sm font-semibold text-white">
                  {file ? file.name : "Click to upload a selfie or group photo"}
                </span>
                <span className="mt-1 text-xs text-slate-400">
                  PNG, JPG, WEBP up to 15 MB · EXIF stripped automatically
                </span>
                <input
                  type="file"
                  accept="image/*"
                  className="hidden"
                  onChange={(e) => handleFileChange(e.target.files?.[0] || null)}
                />
              </label>
            )}
          </div>

          {/* Style Picker (Portrait Mode) */}
          {mode === "portrait" && (
            <div className="rounded-2xl border border-slate-800 bg-slate-900/60 p-4 space-y-3">
              <div className="flex items-center justify-between">
                <h2 className="text-xs font-bold uppercase tracking-wider text-slate-400">
                  Cartoon Style
                </h2>
                <span className="text-[11px] text-slate-500">Ranked by RL Bandit</span>
              </div>
              <div className="grid grid-cols-2 gap-2">
                {STYLES.map((s) => {
                  const isTop = recs?.recommended_style === s.id;
                  const stat = recs?.rankings.find((r) => r.style === s.id);
                  return (
                    <button
                      key={s.id}
                      type="button"
                      onClick={() => setStyle(s.id)}
                      className={`relative rounded-xl border p-3 text-left transition ${
                        style === s.id
                          ? "border-amber-400 bg-amber-400/10"
                          : "border-slate-800 bg-slate-950/60 hover:border-slate-700"
                      }`}
                    >
                      {isTop && (
                        <span className="absolute right-2 top-2 rounded-full bg-amber-400 px-1.5 py-0.5 text-[10px] font-black text-slate-950">
                          TOP
                        </span>
                      )}
                      <div className="text-xs font-bold text-white">{s.label}</div>
                      <div className="mt-0.5 text-[11px] text-slate-400">{s.desc}</div>
                      {stat && stat.pulls > 0 && (
                        <div className="mt-1.5 text-[10px] font-mono text-amber-300/80">
                          Q={stat.q_value.toFixed(2)} ({stat.pulls})
                        </div>
                      )}
                    </button>
                  );
                })}
              </div>
            </div>
          )}

          {/* Pipeline Options */}
          <div className="rounded-2xl border border-slate-800 bg-slate-900/60 p-4 space-y-4">
            {mode !== "doodle" && (
              <>
                <div>
                  <label className="text-xs font-bold uppercase tracking-wider text-slate-400">
                    Backdrop Preset
                  </label>
                  <div className="mt-2 grid grid-cols-2 gap-2">
                    {BACKGROUNDS.map((bg) => (
                      <button
                        key={bg.id}
                        type="button"
                        onClick={() => setBgPreset(bg.id)}
                        className={`rounded-lg border py-2 text-xs font-semibold transition ${
                          bgPreset === bg.id
                            ? "border-amber-400 bg-amber-400/15 text-amber-300"
                            : "border-slate-800 bg-slate-950/60 text-slate-300 hover:border-slate-700"
                        }`}
                      >
                        {bg.label}
                      </button>
                    ))}
                  </div>
                </div>

                <div>
                  <div className="flex justify-between text-xs">
                    <span className="text-slate-400">Style Intensity</span>
                    <span className="font-mono text-amber-300">
                      {Math.round(intensity * 100)}%
                    </span>
                  </div>
                  <input
                    type="range"
                    min={0.2}
                    max={1.0}
                    step={0.05}
                    value={intensity}
                    onChange={(e) => setIntensity(Number(e.target.value))}
                    className="mt-1 w-full accent-amber-400"
                  />
                </div>
              </>
            )}

            {/* Caption */}
            <div className="space-y-2">
              <div className="flex items-center justify-between">
                <label className="text-xs font-bold uppercase tracking-wider text-slate-400">
                  Comic Caption
                </label>
                <label className="flex items-center gap-1.5 text-xs text-slate-300 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={autoCaption}
                    onChange={(e) => setAutoCaption(e.target.checked)}
                    className="accent-amber-400"
                  />
                  Auto-Caption (GRU)
                </label>
              </div>
              <input
                type="text"
                value={caption}
                onChange={(e) => setCaption(e.target.value)}
                placeholder={
                  autoCaption
                    ? "Leave blank to auto-generate with GRU..."
                    : "Enter custom comic caption..."
                }
                className="w-full rounded-xl border border-slate-800 bg-slate-950 px-3 py-2 text-xs text-white placeholder:text-slate-500 focus:border-amber-400 focus:outline-none"
              />
            </div>

            {/* Checkboxes */}
            <div className="grid grid-cols-2 gap-2 pt-1 text-xs text-slate-300">
              {mode !== "doodle" ? (
                <>
                  <label className="flex items-center gap-2 cursor-pointer">
                    <input
                      type="checkbox"
                      checked={preserveColor}
                      onChange={(e) => setPreserveColor(e.target.checked)}
                      className="accent-amber-400"
                    />
                    Preserve Skin/Beard
                  </label>
                  <label className="flex items-center gap-2 cursor-pointer">
                    <input
                      type="checkbox"
                      checked={upscale}
                      onChange={(e) => setUpscale(e.target.checked)}
                      className="accent-amber-400"
                    />
                    2× Super-Res
                  </label>
                  <label className="flex items-center gap-2 cursor-pointer">
                    <input
                      type="checkbox"
                      checked={exportSticker}
                      onChange={(e) => setExportSticker(e.target.checked)}
                      className="accent-amber-400"
                    />
                    WhatsApp Sticker
                  </label>
                  <label className="flex items-center gap-2 cursor-pointer">
                    <input
                      type="checkbox"
                      checked={generateVideo}
                      onChange={(e) => setGenerateVideo(e.target.checked)}
                      className="accent-amber-400"
                    />
                    3s Morph Video
                  </label>
                </>
              ) : (
                <label className="col-span-2 flex items-center gap-2 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={debugFeatures}
                    onChange={(e) => setDebugFeatures(e.target.checked)}
                    className="accent-amber-400"
                  />
                  Show Conv1 feature maps
                </label>
              )}
            </div>

            {/* Submit Button */}
            <button
              type="button"
              disabled={isRunning || !file}
              onClick={handleRun}
              className="flex w-full items-center justify-center gap-2 rounded-xl bg-amber-400 py-3 text-sm font-black text-slate-950 shadow-lg transition hover:bg-amber-300 disabled:cursor-not-allowed disabled:opacity-50"
            >
              <Sparkles className="h-4 w-4" />
              {isRunning ? `Processing (${stage} · ${progress}%)` : "Toonify Now"}
            </button>
          </div>
        </section>

        {/* Right Output Column */}
        <section className="space-y-5 lg:col-span-7">
          {/* Live Progress Bar */}
          {isRunning && (
            <div className="rounded-2xl border border-amber-400/30 bg-slate-900 p-4">
              <div className="flex items-center justify-between text-xs font-semibold">
                <span className="uppercase tracking-wider text-amber-300">
                  Stage: {stage}
                </span>
                <span className="font-mono text-white">{progress}%</span>
              </div>
              <div className="mt-2 h-2.5 w-full overflow-hidden rounded-full bg-slate-800">
                <div
                  className="h-full rounded-full bg-amber-400 transition-all duration-300"
                  style={{ width: `${progress}%` }}
                />
              </div>
            </div>
          )}

          {errorMsg && (
            <div className="rounded-xl border border-red-500/40 bg-red-500/10 p-4 text-xs text-red-300">
              {errorMsg}
            </div>
          )}

          {feedbackToast && (
            <div className="rounded-xl border border-emerald-500/40 bg-emerald-500/10 px-4 py-2.5 text-xs font-semibold text-emerald-300">
              {feedbackToast}
            </div>
          )}

          {/* Main Result Stage */}
          <div className="rounded-2xl border border-slate-800 bg-slate-900/50 p-5 min-h-[460px] flex flex-col justify-center">
            {jobDetail?.urls.result && jobDetail.urls.input ? (
              <div className="space-y-4">
                <BeforeAfterSlider
                  beforeUrl={jobDetail.urls.input}
                  afterUrl={jobDetail.urls.result}
                />

                {/* Timings & Caption Badges */}
                <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                  <div className="flex flex-wrap gap-2">
                    {jobDetail.timings_ms?.total_ms && (
                      <span className="rounded-full bg-emerald-500/15 px-3 py-1 font-mono text-emerald-300 border border-emerald-500/30">
                        ⚡ {jobDetail.timings_ms.total_ms} ms total
                      </span>
                    )}
                    {jobDetail.caption && (
                      <span className="rounded-full bg-amber-400/15 px-3 py-1 text-amber-300 border border-amber-400/30">
                        “{jobDetail.caption}”
                      </span>
                    )}
                  </div>
                </div>

                {/* Action & RL Feedback Bar */}
                <div className="flex flex-wrap gap-2 pt-1">
                  <a
                    href={jobDetail.urls.result}
                    download={`toonify_${jobDetail.job_id}.png`}
                    target="_blank"
                    rel="noreferrer"
                    onClick={() => handleFeedback("download")}
                    className="flex items-center gap-1.5 rounded-xl bg-amber-400 px-4 py-2 text-xs font-bold text-slate-950 hover:bg-amber-300"
                  >
                    <Download className="h-4 w-4" /> Download PNG
                  </a>

                  {jobDetail.urls.sticker && (
                    <a
                      href={jobDetail.urls.sticker}
                      download={`sticker_${jobDetail.job_id}.webp`}
                      target="_blank"
                      rel="noreferrer"
                      onClick={() => handleFeedback("download")}
                      className="flex items-center gap-1.5 rounded-xl bg-slate-800 px-3.5 py-2 text-xs font-semibold text-white hover:bg-slate-700"
                    >
                      <Sticker className="h-4 w-4 text-amber-400" /> Sticker (.webp)
                    </a>
                  )}

                  <button
                    type="button"
                    onClick={() => {
                      handleFeedback("share");
                      setQrUrl(jobDetail.urls.result);
                    }}
                    className="flex items-center gap-1.5 rounded-xl bg-slate-800 px-3.5 py-2 text-xs font-semibold text-white hover:bg-slate-700"
                  >
                    <QrCode className="h-4 w-4 text-amber-400" /> QR Share
                  </button>

                  <button
                    type="button"
                    onClick={() => handleFeedback("like")}
                    className="flex items-center gap-1.5 rounded-xl bg-slate-800 px-3.5 py-2 text-xs font-semibold text-pink-300 hover:bg-slate-700"
                  >
                    <Heart className="h-4 w-4" /> Like (+0.5)
                  </button>

                  <button
                    type="button"
                    onClick={() => handleFeedback("regenerate")}
                    className="flex items-center gap-1.5 rounded-xl bg-slate-800 px-3.5 py-2 text-xs font-semibold text-slate-300 hover:bg-slate-700"
                  >
                    <RefreshCw className="h-4 w-4" /> Regenerate (-0.2)
                  </button>
                </div>

                {/* Optional Morph Video Player */}
                {jobDetail.urls.video && (
                  <div className="rounded-xl border border-slate-800 bg-slate-950 p-3 space-y-2">
                    <div className="flex items-center gap-2 text-xs font-bold text-slate-300">
                      <Film className="h-4 w-4 text-amber-400" /> 3-Second Morph Reveal (.mp4)
                    </div>
                    <video
                      src={jobDetail.urls.video}
                      controls
                      loop
                      muted
                      playsInline
                      className="w-full max-h-[300px] rounded-lg"
                    />
                  </div>
                )}

                {/* Optional Layer-1 CNN Feature Map X-Ray Drawer */}
                {jobDetail.urls.feature_map && (
                  <div className="rounded-xl border border-indigo-500/30 bg-indigo-950/20 p-3">
                    <button
                      type="button"
                      onClick={() => setShowXray((v) => !v)}
                      className="flex w-full items-center justify-between text-xs font-bold text-indigo-300"
                    >
                      <span className="flex items-center gap-2">
                        <Share2 className="h-4 w-4" /> Layer-1 CNN Feature Map X-Ray (16 Channels)
                      </span>
                      <span>{showXray ? "Hide ▲" : "Inspect ▼"}</span>
                    </button>
                    {showXray && (
                      <img
                        src={jobDetail.urls.feature_map}
                        alt="CNN Layer 1 Feature Maps"
                        className="mt-3 w-full max-w-[420px] mx-auto rounded-xl border border-indigo-500/40"
                      />
                    )}
                  </div>
                )}
              </div>
            ) : previewUrl ? (
              <div className="text-center space-y-3">
                <img
                  src={previewUrl}
                  alt="Preview"
                  className="mx-auto max-h-[420px] rounded-xl border border-slate-800 object-contain"
                />
                <p className="text-xs text-slate-400">
                  Ready — click <strong className="text-amber-300">Toonify Now</strong> to run on your RTX 5060.
                </p>
              </div>
            ) : (
              <div className="text-center space-y-2 py-16">
                <Sparkles className="mx-auto h-10 w-10 text-slate-700" />
                <p className="text-sm font-semibold text-slate-300">
                  Upload a photo or switch to Doodle Pad to begin
                </p>
                <p className="text-xs text-slate-500">
                  Your Before/After slider, WhatsApp sticker, Morph video, and CNN X-Ray appear here.
                </p>
              </div>
            )}
          </div>
        </section>
      </div>

      <QrModal url={qrUrl} onClose={() => setQrUrl(null)} />
    </main>
  );
}