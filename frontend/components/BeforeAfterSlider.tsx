"use client";

import { useState } from "react";

interface BeforeAfterSliderProps {
  beforeUrl: string;
  afterUrl: string;
}

export default function BeforeAfterSlider({
  beforeUrl,
  afterUrl,
}: BeforeAfterSliderProps) {
  const [split, setSplit] = useState(50);

  return (
    <div className="relative w-full overflow-hidden rounded-2xl border border-slate-800 bg-slate-950 select-none">
      {/* After (Toonified) full base image */}
      <img
        src={afterUrl}
        alt="Toonified Result"
        className="block w-full max-h-[540px] object-contain mx-auto"
      />

      {/* Before (Original) clipped overlay */}
      <div
        className="absolute inset-0 overflow-hidden"
        style={{ clipPath: `inset(0 ${100 - split}% 0 0)` }}
      >
        <img
          src={beforeUrl}
          alt="Original Input"
          className="block w-full h-full max-h-[540px] object-contain mx-auto"
        />
      </div>

      {/* Divider line */}
      <div
        className="pointer-events-none absolute top-0 bottom-0 w-0.5 bg-amber-400 shadow-[0_0_12px_rgba(251,191,36,0.9)]"
        style={{ left: `${split}%` }}
      >
        <div className="absolute top-1/2 -translate-x-1/2 -translate-y-1/2 h-9 w-9 rounded-full bg-amber-400 text-slate-950 font-bold text-xs flex items-center justify-center shadow-lg">
          ↔
        </div>
      </div>

      {/* Labels */}
      <span className="pointer-events-none absolute top-3 left-3 rounded-full bg-slate-950/75 px-3 py-1 text-xs font-semibold text-slate-200 backdrop-blur">
        Original
      </span>
      <span className="pointer-events-none absolute top-3 right-3 rounded-full bg-amber-400/90 px-3 py-1 text-xs font-semibold text-slate-950 backdrop-blur">
        Toonified
      </span>

      {/* Invisible range input for smooth mouse & touch dragging */}
      <input
        type="range"
        min={0}
        max={100}
        value={split}
        onChange={(e) => setSplit(Number(e.target.value))}
        aria-label="Compare before and after"
        className="absolute inset-0 h-full w-full cursor-ew-resize opacity-0"
      />
    </div>
  );
}