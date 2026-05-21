from fastapi import FastAPI, File, UploadFile
from fastapi.responses import JSONResponse
import torch
import torchvision.transforms as transforms
from torchvision import models
from PIL import Image
import io
import json
from torchvision.models import ResNet50_Weights

# Initialize app
app = FastAPI(
    title="AI Inference API",
    description="A REST API that runs image classification using PyTorch",
    version="1.0.0"
)

# Load pretrained model once at startup
print("Loading model...")
model = models.resnet50(weights=ResNet50_Weights.DEFAULT)
model.eval()
print("Model loaded!")

# Load ImageNet class labels
LABELS_URL = "https://raw.githubusercontent.com/anishathalye/imagenet-simple-labels/master/imagenet-simple-labels.json"
import urllib.request
with urllib.request.urlopen(LABELS_URL) as url:
    LABELS = json.loads(url.read().decode())

# Image preprocessing pipeline
transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

@app.get("/")
def root():
    return {"message": "AI Inference API is running!"}

@app.get("/health")
def health():
    return {"status": "healthy", "model": "ResNet50", "framework": "PyTorch"}

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    try:
        # Read and process image
        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert("RGB")
        tensor = transform(image).unsqueeze(0)

        # Run inference
        with torch.no_grad():
            outputs = model(tensor)
            probabilities = torch.nn.functional.softmax(outputs[0], dim=0)

        # Get top 5 predictions
        top5_prob, top5_idx = torch.topk(probabilities, 5)
        predictions = [
            {
                "rank": i + 1,
                "label": LABELS[idx.item()],
                "confidence": round(prob.item() * 100, 2)
            }
            for i, (prob, idx) in enumerate(zip(top5_prob, top5_idx))
        ]

        return JSONResponse({
            "filename": file.filename,
            "predictions": predictions
        })

    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)