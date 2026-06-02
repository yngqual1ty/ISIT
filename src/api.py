from __future__ import annotations

from io import BytesIO
from pathlib import Path

if __package__ is None or __package__ == "":
    import sys

    sys.path.append(str(Path(__file__).resolve().parents[1]))

import torch
from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image
from torchvision import transforms

from src.config import DEFAULT_IMAGE_SIZE, DEFAULT_TOPK
from src.model import load_checkpoint


app = FastAPI(title="SignatureGuard API")
CHECKPOINT_PATH = Path("models/best.pt")


def _build_preprocess(image_size: int):
    return transforms.Compose([
        transforms.Resize(int(image_size * 1.14)),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    if not CHECKPOINT_PATH.exists():
        raise HTTPException(status_code=503, detail="Model checkpoint is missing. Train the model first.")

    try:
        image = Image.open(BytesIO(await file.read())).convert("RGB")
    except Exception as error:  # noqa: BLE001
        raise HTTPException(status_code=400, detail="Invalid image file") from error

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, class_names, checkpoint = load_checkpoint(CHECKPOINT_PATH, device=device)
    image_size = int(checkpoint.get("image_size", DEFAULT_IMAGE_SIZE))
    preprocess = _build_preprocess(image_size)

    input_tensor = preprocess(image).unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(input_tensor)
        probabilities = torch.softmax(logits, dim=1)[0]
        top_probabilities, top_indices = probabilities.topk(min(DEFAULT_TOPK, probabilities.shape[0]))

    return {
        "filename": file.filename,
        "predictions": [
            {"verification_label": class_names[index], "confidence": float(probability)}
            for probability, index in zip(top_probabilities.tolist(), top_indices.tolist(), strict=False)
        ],
    }
