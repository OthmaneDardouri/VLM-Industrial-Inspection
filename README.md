# Vision-Language QA System for Industrial Inspection

This project is a credible demo implementation of a vision-language QA system for industrial inspection.
It combines:
- CLIP embeddings for image-text retrieval
- BLIP-2 for multimodal question answering
- FastAPI for inference APIs
- A lightweight frontend for upload, retrieval, and QA
- Docker support for deployment

## Features
- Upload industrial inspection images
- Build an embedding index with CLIP
- Retrieve the most relevant image for a natural-language query
- Ask grounded questions about a selected image using BLIP-2
- Return a simple heatmap-style relevance overlay based on CLIP patch similarity

## Project structure
- `backend/`: FastAPI application and ML pipeline
- `frontend/`: static demo UI
- `data/`: image storage and generated artifacts
- `scripts/`: utility scripts

## Quick start

### 1. Create environment
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r backend/requirements.txt
```

### 2. Run API
```bash
uvicorn backend.main:app --reload --host 0.0.0.0 --port 8000
```

### 3. Open frontend
Serve the frontend with any static server, for example:
```bash
cd frontend
python -m http.server 8080
```
Then open `http://localhost:8080`.

## Notes
- The first run downloads Hugging Face models.
- BLIP-2 models are heavy; use a GPU for practical inference.
- For a laptop demo, switch to a smaller caption/VQA model if needed.
