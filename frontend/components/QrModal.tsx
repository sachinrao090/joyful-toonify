"use client";

import { QRCodeSVG } from "qrcode.react";
import { X } from "lucide-react";

interface QrModalProps {
  url: string | null;
  onClose: () => void;
}

export default function QrModal({ url, onClose }: QrModalProps) {
  if (!url) return null;

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/75 p-4 backdrop-blur-sm">
      <div className="relative w-full max-w-sm rounded-2xl border border-slate-800 bg-slate-900 p-6 text-center shadow-2xl">
        <button
          type="button"
          onClick={onClose}
          className="absolute right-4 top-4 rounded-lg p-1 text-slate-400 hover:bg-slate-800 hover:text-white"
        >
          <X className="h-5 w-5" />
        </button>

        <h3 className="text-lg font-bold text-white">Share Toonified Result</h3>
        <p className="mt-1 text-xs text-slate-400">
          Scan to open the 24-hour signed download link
        </p>

        <div className="my-5 inline-block rounded-2xl bg-white p-4">
          <QRCodeSVG value={url} size={200} />
        </div>

        <a
          href={url}
          target="_blank"
          rel="noreferrer"
          className="block w-full rounded-xl bg-amber-400 py-2.5 text-sm font-bold text-slate-950 hover:bg-amber-300"
        >
          Open Direct Link
        </a>
      </div>
    </div>
  );
}