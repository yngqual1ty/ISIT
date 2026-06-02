from __future__ import annotations

import argparse
from pathlib import Path

if __package__ is None or __package__ == "":
    import sys

    sys.path.append(str(Path(__file__).resolve().parents[1]))

from PIL import Image
import torch
from torchvision import transforms

from src.config import DEFAULT_IMAGE_SIZE, DEFAULT_TOPK
from src.model import load_checkpoint


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predict whether a signature is genuine or forged")
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, default=Path("models/best.pt"))
    parser.add_argument("--topk", type=int, default=DEFAULT_TOPK)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def preprocess(image: Image.Image, image_size: int):
    transform = transforms.Compose([
        transforms.Resize(int(image_size * 1.14)),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    return transform(image.convert("RGB")).unsqueeze(0)


@torch.no_grad()
def predict_image(image_path: Path, checkpoint_path: Path, topk: int, device: str):
    model, class_names, checkpoint = load_checkpoint(checkpoint_path, device=device)
    image_size = int(checkpoint.get("image_size", DEFAULT_IMAGE_SIZE))
    image = Image.open(image_path)
    input_tensor = preprocess(image, image_size).to(device)

    logits = model(input_tensor)
    probabilities = torch.softmax(logits, dim=1)[0]
    top_probabilities, top_indices = probabilities.topk(min(topk, probabilities.shape[0]))

    results = [
        {
            "verification_label": class_names[index],
            "confidence": float(probability),
        }
        for probability, index in zip(top_probabilities.tolist(), top_indices.tolist(), strict=False)
    ]
    return results


def main() -> None:
    args = parse_args()
    results = predict_image(args.image, args.checkpoint, args.topk, args.device)
    for index, item in enumerate(results, start=1):
        print(f"{index}. {item['verification_label']} -> {item['confidence']:.4f}")


if __name__ == "__main__":
    main()
