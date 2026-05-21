# AI Inference API

A production-style REST API that performs real-time image classification using PyTorch and FastAPI — built to mirror real-world AI inference pipelines.

## Tech Stack
- **PyTorch** — Deep learning framework
- **ResNet50** — Pretrained ImageNet model (Microsoft Research)
- **FastAPI** — High-performance REST API framework
- **Uvicorn** — ASGI server
- **Pillow** — Image preprocessing

## Features
- Upload any image and receive top-5 AI predictions with confidence scores
- Auto-generated interactive API docs at `/docs`
- Health check endpoint
- Production-ready error handling

## Setup

```bash
# Clone the repo
git clone https://github.com/falcon-140/ai-inference-api
cd ai-inference-api

# Create virtual environment
python -m venv venv
venv\Scripts\activate  # Windows

# Install dependencies
pip install -r requirements.txt

# Run the server
uvicorn main:app --reload
```

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/` | Root check |
| GET | `/health` | Model status |
| POST | `/predict` | Upload image → get predictions |

## Example Response

```json
{
  "filename": "dog.jpg",
  "predictions": [
    { "rank": 1, "label": "golden retriever", "confidence": 94.3 },
    { "rank": 2, "label": "Labrador retriever", "confidence": 3.1 },
    { "rank": 3, "label": "cocker spaniel", "confidence": 1.2 }
  ]
}
```

## What This Demonstrates
- Building and deploying AI inference pipelines
- REST API design with FastAPI
- Image preprocessing with PyTorch transforms
- Working with pretrained deep learning models