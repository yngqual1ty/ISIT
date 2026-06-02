from __future__ import annotations

from pathlib import Path

if __package__ is None or __package__ == "":
    import sys

    sys.path.append(str(Path(__file__).resolve().parents[1]))

import gradio as gr
from PIL import Image
import torch
from torchvision import transforms

from src.config import DEFAULT_IMAGE_SIZE, DEFAULT_TOPK
from src.model import load_checkpoint


CHECKPOINT_PATH = Path("models/best.pt")


def _make_preprocess(image_size: int):
    return transforms.Compose([
        transforms.Resize(int(image_size * 1.14)),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])


def build_predictor(checkpoint_path: Path):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, class_names, checkpoint = load_checkpoint(checkpoint_path, device=device)
    image_size = int(checkpoint.get("image_size", DEFAULT_IMAGE_SIZE))
    preprocess = _make_preprocess(image_size)

    @torch.no_grad()
    def predict(image: Image.Image):
        if image is None:
            return "Загрузите изображение.", []

        input_tensor = preprocess(image.convert("RGB")).unsqueeze(0).to(device)
        logits = model(input_tensor)
        probabilities = torch.softmax(logits, dim=1)[0]
        top_probabilities, top_indices = probabilities.topk(min(DEFAULT_TOPK, probabilities.shape[0]))

        top_results = [
            {"class": class_names[index], "confidence": float(probability)}
            for probability, index in zip(top_probabilities.tolist(), top_indices.tolist(), strict=False)
        ]
        best_label = top_results[0]["class"]
        best_confidence = top_results[0]["confidence"]
        return f"{best_label}: {best_confidence:.4f}", top_results

    return predict


def main() -> None:
    checkpoint_path = CHECKPOINT_PATH
    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}. Train the model first with python src/train.py"
        )

    predict = build_predictor(checkpoint_path)
    demo = gr.Interface(
        fn=predict,
        inputs=gr.Image(type="pil", label="Изображение подписи"),
        outputs=[gr.Textbox(label="Результат проверки"), gr.JSON(label="Top-5")],
        title="SignatureGuard",
        description="Загрузка изображения подписи и получение top-5 предсказаний genuine/forged.",
    )
    demo.launch()


if __name__ == "__main__":
    main()
