# Joyful Toonify

Portrait stylization, sketch-to-image translation, comic captioning, and bandit style ranking trained and run on PyTorch and ONNX.
Served through a Next.js UI, FastAPI backend, Celery workers, Redis, PostgreSQL, and S3 storage.

## Overview

This project combines a few deep learning tasks into one local studio app:

- **Portrait & scene stylization:** Uses ONNX stylization models, face/scene alignment, backdrop presets, sticker/morph exports, and a before/after comparison slider.
- **Sketch-to-toon (Doodle Pad):** Uses a Pix2Pix U-Net (and ONNX export) to turn rough drawings into stylized images, plus optional first-layer feature map inspection.
- **Comic captioning:** Sequence captioner experiments (LSTM vs. GRU) to generate short captions for outputs.
- **Style selection:** An epsilon-greedy multi-armed bandit that updates style scores from user feedback (likes, downloads, regenerations).

## Project Layout

```text
joyful-toonify/
├── backend/          # FastAPI app, database models, bandit logic, Celery worker & vision pipeline
├── training/         # Training scripts for Pix2Pix and sequence captioning
├── scripts/          # Smoke tests and utility scripts
├── tests/            # Pipeline tests
├── frontend/         # Next.js App Router UI (doodle canvas, comparison slider, share modal)
├── docker-compose.yml
└── pyproject.toml
```

## Running Locally

### 1. Start backing services

```bash
docker compose up -d
```

This brings up Redis, PostgreSQL, and S3-compatible storage (MinIO/Silo). Check `.env` or `backend/app/core/config.py` for local connection defaults.

### 2. Python environment & worker

Create and activate your environment (Conda or `venv`), install dependencies from `pyproject.toml`, and place trained/exported model weights under `weights/` (ignored by git).

Start the API server:

```bash
uvicorn backend.app.main:app --reload --port 8000
```

Start a Celery worker in a separate terminal:

```bash
celery -A backend.worker.celery_app worker --loglevel=info --pool=solo
```

### 3. Frontend

```bash
cd frontend
npm install
npm run dev
```

Open `http://localhost:3000` (or the port Next.js prints if `3000` is in use).

## Notes

- Large files (`weights/`, `datasets/`, `runs/`, `outputs/`, `samples/`, `node_modules/`, `.next/`) are excluded via `.gitignore`.
- Run `pytest -v` from the repo root to run the pipeline test suite.