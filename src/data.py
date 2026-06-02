from __future__ import annotations

import csv
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from PIL import Image, UnidentifiedImageError
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms

from .config import DEFAULT_BATCH_SIZE, DEFAULT_IMAGE_SIZE, DEFAULT_TEST_SPLIT, DEFAULT_VAL_SPLIT


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


@dataclass(frozen=True)
class DataBundle:
    train_loader: DataLoader
    val_loader: DataLoader
    test_loader: DataLoader | None
    class_names: list[str]


def _is_image_file(path: Path | str) -> bool:
    path = Path(path)
    return path.suffix.lower() in IMAGE_EXTENSIONS


def _is_readable_image(path: Path | str) -> bool:
    path = Path(path)
    if not _is_image_file(path):
        return False
    try:
        with Image.open(path) as image:
            image.verify()
        return True
    except UnidentifiedImageError:
        return False


def _has_class_dirs(root: Path) -> bool:
    class_dirs = [
        child
        for child in root.iterdir()
        if child.is_dir() and any(descendant.is_file() and _is_image_file(descendant) for descendant in child.rglob("*"))
    ]
    return len(class_dirs) >= 2


def _find_imagefolder_root(root: Path) -> Path | None:
    candidates = [root]
    for child in root.iterdir():
        if not child.is_dir():
            continue
        candidates.append(child)
        for grandchild in child.iterdir():
            if grandchild.is_dir():
                candidates.append(grandchild)

    for candidate in candidates:
        if _has_class_dirs(candidate):
            return candidate
    return None


def _split_indices(size: int, val_split: float, test_split: float, seed: int) -> tuple[list[int], list[int], list[int]]:
    indices = list(range(size))
    rng = random.Random(seed)
    rng.shuffle(indices)

    test_size = int(size * test_split)
    val_size = int(size * val_split)
    train_size = max(size - val_size - test_size, 1)

    train_indices = indices[:train_size]
    val_indices = indices[train_size:train_size + val_size]
    test_indices = indices[train_size + val_size:train_size + val_size + test_size]
    return train_indices, val_indices, test_indices


class CsvImageDataset(Dataset):
    def __init__(
        self,
        csv_path: Path,
        images_root: Path,
        transform=None,
        delimiter: str = ",",
        filename_column: str = "filename",
        label_column: str = "label",
        class_names: Iterable[str] | None = None,
    ) -> None:
        self.csv_path = csv_path
        self.images_root = images_root
        self.transform = transform
        self.filename_column = filename_column
        self.label_column = label_column

        with csv_path.open("r", encoding="utf-8-sig", newline="") as file_obj:
            reader = csv.DictReader(file_obj, delimiter=delimiter)
            rows = list(reader)

        if not rows:
            raise ValueError(f"CSV dataset is empty: {csv_path}")

        if class_names is None:
            labels = sorted({row[label_column] for row in rows})
        else:
            labels = list(class_names)

        self.class_names = labels
        self.class_to_idx = {label: index for index, label in enumerate(self.class_names)}
        self.samples: list[tuple[Path, int]] = []

        for row in rows:
            if filename_column not in row:
                raise KeyError(f"Missing filename column '{filename_column}' in {csv_path}")
            if label_column not in row:
                raise KeyError(f"Missing label column '{label_column}' in {csv_path}")
            image_path = (images_root / row[filename_column]).resolve()
            if not image_path.exists():
                candidate = (csv_path.parent / row[filename_column]).resolve()
                if candidate.exists():
                    image_path = candidate
            if not image_path.exists():
                raise FileNotFoundError(f"Image not found for row: {row[filename_column]}")
            if not _is_readable_image(image_path):
                continue
            self.samples.append((image_path, self.class_to_idx[row[label_column]]))

        if not self.samples:
            raise ValueError(f"No readable images found in CSV dataset: {csv_path}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        image_path, label = self.samples[index]
        image = Image.open(image_path).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return image, label


def build_transforms(image_size: int, train: bool) -> transforms.Compose:
    if train:
        return transforms.Compose([
            transforms.RandomResizedCrop(image_size, scale=(0.7, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15, hue=0.02),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
    return transforms.Compose([
        transforms.Resize(int(image_size * 1.14)),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])


def _imagefolder_datasets(root: Path, image_size: int):
    train_transform = build_transforms(image_size, train=True)
    eval_transform = build_transforms(image_size, train=False)

    imagefolder_root = _find_imagefolder_root(root)
    if imagefolder_root is not None:
        root = imagefolder_root

    train_dir = root / "train"
    val_dir = root / "val"
    test_dir = root / "test"

    if train_dir.exists() and train_dir.is_dir() and _has_class_dirs(train_dir):
        train_dataset = datasets.ImageFolder(train_dir, transform=train_transform, is_valid_file=_is_readable_image)
        val_dataset = datasets.ImageFolder(val_dir, transform=eval_transform, is_valid_file=_is_readable_image) if val_dir.exists() and _has_class_dirs(val_dir) else None
        test_dataset = datasets.ImageFolder(test_dir, transform=eval_transform, is_valid_file=_is_readable_image) if test_dir.exists() and _has_class_dirs(test_dir) else None
        return train_dataset, val_dataset, test_dataset, train_dataset.classes, val_dataset is not None

    if _has_class_dirs(root):
        train_dataset = datasets.ImageFolder(root, transform=train_transform, is_valid_file=_is_readable_image)
        eval_dataset = datasets.ImageFolder(root, transform=eval_transform, is_valid_file=_is_readable_image)
        return train_dataset, eval_dataset, None, train_dataset.classes, False

    return None


def _csv_datasets(root: Path, image_size: int):
    csv_candidates = [root / "labels.csv", root / "metadata.csv", root / "annotations.csv", root / "assignments_07-02-2022.tsv"]
    csv_path = next((candidate for candidate in csv_candidates if candidate.exists()), None)
    if csv_path is None:
        return None

    delimiter = "\t" if csv_path.suffix.lower() == ".tsv" else ","
    with csv_path.open("r", encoding="utf-8-sig", newline="") as file_obj:
        reader = csv.DictReader(file_obj, delimiter=delimiter)
        fieldnames = reader.fieldnames or []
    if "filename" not in fieldnames or "label" not in fieldnames:
        return None

    image_root = root / "images"
    if not image_root.exists():
        image_root = root

    train_transform = build_transforms(image_size, train=True)
    eval_transform = build_transforms(image_size, train=False)
    base_dataset = CsvImageDataset(csv_path=csv_path, images_root=image_root, transform=train_transform, delimiter=delimiter)
    eval_dataset = CsvImageDataset(
        csv_path=csv_path,
        images_root=image_root,
        transform=eval_transform,
        delimiter=delimiter,
        class_names=base_dataset.class_names,
    )
    return base_dataset, eval_dataset, None, base_dataset.class_names, False


def load_data_bundle(
    data_root: Path,
    image_size: int = DEFAULT_IMAGE_SIZE,
    batch_size: int = DEFAULT_BATCH_SIZE,
    val_split: float = DEFAULT_VAL_SPLIT,
    test_split: float = DEFAULT_TEST_SPLIT,
    seed: int = 42,
    num_workers: int = 0,
) -> DataBundle:
    data_root = data_root.expanduser().resolve()
    if not data_root.exists():
        raise FileNotFoundError(
            f"Data root not found: {data_root}. "
            "Create data/raw and place the signature dataset there as ImageFolder folders, train/val/test, or labels.csv/tsv."
        )

    if not any(data_root.iterdir()):
        raise ValueError(
            f"Data root is empty: {data_root}. "
            "Add genuine/forged folders, data/real-data/fake folders, train/val/test folders, or labels.csv before training."
        )

    imagefolder_result = _imagefolder_datasets(data_root, image_size)
    if imagefolder_result is not None:
        train_dataset, val_dataset_or_eval_dataset, test_dataset, class_names, has_explicit_val = imagefolder_result
        if has_explicit_val:
            train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers)
            val_loader = DataLoader(val_dataset_or_eval_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
            test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers) if test_dataset is not None else None
            return DataBundle(train_loader=train_loader, val_loader=val_loader, test_loader=test_loader, class_names=list(class_names))

        train_indices, val_indices, test_indices = _split_indices(len(train_dataset), val_split, test_split, seed)
        train_loader = DataLoader(Subset(train_dataset, train_indices), batch_size=batch_size, shuffle=True, num_workers=num_workers)
        val_loader = DataLoader(Subset(val_dataset_or_eval_dataset, val_indices), batch_size=batch_size, shuffle=False, num_workers=num_workers)
        test_loader = DataLoader(Subset(val_dataset_or_eval_dataset, test_indices), batch_size=batch_size, shuffle=False, num_workers=num_workers) if test_indices else None
        return DataBundle(train_loader=train_loader, val_loader=val_loader, test_loader=test_loader, class_names=list(class_names))

    csv_result = _csv_datasets(data_root, image_size)
    if csv_result is not None:
        train_dataset, eval_dataset, test_dataset, class_names, has_explicit_val = csv_result
        train_indices, val_indices, test_indices = _split_indices(len(train_dataset), val_split, test_split, seed)
        train_loader = DataLoader(Subset(train_dataset, train_indices), batch_size=batch_size, shuffle=True, num_workers=num_workers)
        val_loader = DataLoader(Subset(eval_dataset, val_indices), batch_size=batch_size, shuffle=False, num_workers=num_workers)
        test_loader = DataLoader(Subset(eval_dataset, test_indices), batch_size=batch_size, shuffle=False, num_workers=num_workers) if test_indices else None
        return DataBundle(train_loader=train_loader, val_loader=val_loader, test_loader=test_loader, class_names=list(class_names))

    raise ValueError(
        "Не удалось распознать структуру датасета. "
        "Нужна либо структура ImageFolder с папками genuine/forged, либо data/real и data/fake, либо labels.csv / metadata.csv / tsv с колонками filename,label."
    )
