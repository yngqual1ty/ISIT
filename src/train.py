from __future__ import annotations

import argparse
import json
from pathlib import Path

if __package__ is None or __package__ == "":
    import sys

    sys.path.append(str(Path(__file__).resolve().parents[1]))

import torch
from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau

from src.config import DEFAULT_BATCH_SIZE, DEFAULT_EPOCHS, DEFAULT_IMAGE_SIZE, DEFAULT_LR, DEFAULT_MODEL_NAME, default_checkpoint_path, default_classes_path
from src.data import load_data_bundle
from src.model import build_model, save_checkpoint, load_checkpoint


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        predictions = logits.argmax(dim=1)
        correct += (predictions == labels).sum().item()
        total += labels.size(0)

    return running_loss / max(total, 1), correct / max(total, 1)


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)
        logits = model(images)
        loss = criterion(logits, labels)

        running_loss += loss.item() * images.size(0)
        predictions = logits.argmax(dim=1)
        correct += (predictions == labels).sum().item()
        total += labels.size(0)

    return running_loss / max(total, 1), correct / max(total, 1)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train packaging quality classifier")
    parser.add_argument("--data-root", type=Path, default=Path("data/raw"), help="Path to the dataset root")
    parser.add_argument("--output-dir", type=Path, default=Path("models"), help="Directory for checkpoints")
    parser.add_argument("--runs-dir", type=Path, default=Path("runs"), help="Directory for training artifacts")
    parser.add_argument("--model-name", type=str, default=DEFAULT_MODEL_NAME, choices=["efficientnet_b0", "resnet18", "mobilenet_v3_small"])
    parser.add_argument("--image-size", type=int, default=DEFAULT_IMAGE_SIZE)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--lr", type=float, default=DEFAULT_LR)
    parser.add_argument("--val-split", type=float, default=0.15)
    parser.add_argument("--test-split", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--num-workers", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)

    data_bundle = load_data_bundle(
        data_root=args.data_root,
        image_size=args.image_size,
        batch_size=args.batch_size,
        val_split=args.val_split,
        test_split=args.test_split,
        seed=args.seed,
        num_workers=args.num_workers,
    )

    model = build_model(num_classes=len(data_bundle.class_names), model_name=args.model_name, pretrained=True).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=2)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.runs_dir.mkdir(parents=True, exist_ok=True)

    best_val_accuracy = 0.0
    best_checkpoint = default_checkpoint_path(args.output_dir)
    history: list[dict[str, float]] = []

    for epoch in range(1, args.epochs + 1):
        train_loss, train_accuracy = train_one_epoch(model, data_bundle.train_loader, criterion, optimizer, device)
        val_loss, val_accuracy = evaluate(model, data_bundle.val_loader, criterion, device)
        scheduler.step(val_accuracy)

        history.append(
            {
                "epoch": float(epoch),
                "train_loss": float(train_loss),
                "train_accuracy": float(train_accuracy),
                "val_loss": float(val_loss),
                "val_accuracy": float(val_accuracy),
            }
        )

        print(
            f"Epoch {epoch}/{args.epochs} | "
            f"train_loss={train_loss:.4f} train_acc={train_accuracy:.4f} | "
            f"val_loss={val_loss:.4f} val_acc={val_accuracy:.4f}"
        )

        if val_accuracy >= best_val_accuracy:
            best_val_accuracy = val_accuracy
            save_checkpoint(
                best_checkpoint,
                model,
                data_bundle.class_names,
                model_name=args.model_name,
                image_size=args.image_size,
                metadata={
                    "best_val_accuracy": best_val_accuracy,
                    "history": history,
                    "data_root": str(args.data_root.resolve()),
                    "epochs": args.epochs,
                    "batch_size": args.batch_size,
                    "learning_rate": args.lr,
                },
            )

    classes_path = default_classes_path(args.output_dir)
    classes_path.write_text(json.dumps(data_bundle.class_names, ensure_ascii=False, indent=2), encoding="utf-8")

    metrics_path = args.runs_dir / "metrics.json"
    metrics_path.write_text(
        json.dumps(
            {
                "best_val_accuracy": best_val_accuracy,
                "history": history,
                "classes": data_bundle.class_names,
                "checkpoint": str(best_checkpoint.resolve()),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    if data_bundle.test_loader is not None:
        best_model, _, _ = load_checkpoint(best_checkpoint, device=device)
        test_loss, test_accuracy = evaluate(best_model, data_bundle.test_loader, criterion, device)
        print(f"Test loss={test_loss:.4f} test_acc={test_accuracy:.4f}")

    print(f"Best checkpoint saved to: {best_checkpoint}")
    print(f"Classes saved to: {classes_path}")


if __name__ == "__main__":
    main()
