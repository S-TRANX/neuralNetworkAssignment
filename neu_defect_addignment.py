from __future__ import annotations

import argparse
import copy
import json
import math
import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.optim import Adam, SGD
from torch.optim.lr_scheduler import StepLR
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms
from torchvision.transforms import InterpolationMode

try:
    import optuna
except ImportError:
    optuna = None


CLASS_SHORT_NAMES = {
    "rolled-in_scale": "RS",
    "patches": "Pa",
    "crazing": "Cr",
    "pitted_surface": "PS",
    "inclusion": "In",
    "scratches": "Sc",
}


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@dataclass
class DatasetBundle:
    train: Dataset
    val: Dataset
    test: Dataset
    class_names: List[str]
    train_counts: Dict[str, int]
    val_counts: Dict[str, int]
    test_counts: Dict[str, int]
    original_image_dimensions: Tuple[int, int]


class PathImageFolder(datasets.ImageFolder):
    def __getitem__(self, index: int) -> Tuple[torch.Tensor, int, str]:
        image, target = super().__getitem__(index)
        path, _ = self.samples[index]
        return image, target, path


class TransformSubset(Dataset):
    def __init__(self, dataset: PathImageFolder, indices: Sequence[int], transform=None) -> None:
        self.dataset = dataset
        self.indices = list(indices)
        self.transform = transform
        self.classes = dataset.classes
        self.class_to_idx = dataset.class_to_idx
        self.samples = [dataset.samples[idx] for idx in self.indices]

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, int, str]:
        dataset_index = self.indices[index]
        path, target = self.dataset.samples[dataset_index]
        image = self.dataset.loader(path)
        if self.transform is not None:
            image = self.transform(image)
        return image, target, path


def make_transforms(augment: bool = False) -> transforms.Compose:
    ops = [transforms.Grayscale(num_output_channels=1)]
    if augment:
        ops.extend(
            [
                transforms.RandomHorizontalFlip(),
                transforms.RandomRotation(15, interpolation=InterpolationMode.BILINEAR),
                transforms.RandomCrop(180),
                transforms.Resize((200, 200), interpolation=InterpolationMode.BILINEAR),
            ]
        )
    else:
        ops.append(transforms.Resize((200, 200), interpolation=InterpolationMode.BILINEAR))
    ops.extend(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.5,), std=(0.5,)),
        ]
    )
    return transforms.Compose(ops)


def class_counts_from_samples(samples: Sequence[Tuple[str, int]], class_names: Sequence[str]) -> Dict[str, int]:
    counts = Counter()
    for _, label in samples:
        counts[class_names[label]] += 1
    return dict(sorted(counts.items()))


def stratified_split_indices(
    samples: Sequence[Tuple[str, int]],
    val_fraction: float = 0.5,
    seed: int = 42,
) -> Tuple[List[int], List[int]]:
    grouped: Dict[int, List[int]] = defaultdict(list)
    for idx, (_, label) in enumerate(samples):
        grouped[label].append(idx)

    rng = random.Random(seed)
    val_indices: List[int] = []
    test_indices: List[int] = []
    for class_indices in grouped.values():
        shuffled = class_indices[:]
        rng.shuffle(shuffled)
        split_idx = int(len(shuffled) * val_fraction)
        val_indices.extend(shuffled[:split_idx])
        test_indices.extend(shuffled[split_idx:])
    return sorted(val_indices), sorted(test_indices)


def image_dimensions_from_folder(folder: Path) -> Tuple[int, int]:
    sample_path = next(folder.rglob("*.jpg"))
    with Image.open(sample_path) as image:
        return image.size


def load_datasets(
    root: str | Path = "dataset/NEU-DET",
    augment_train: bool = False,
    val_fraction_from_validation: float = 0.5,
    seed: int = 42,
) -> DatasetBundle:
    root = Path(root)
    train_dir = root / "train" / "images"
    validation_dir = root / "validation" / "images"

    original_dimensions = image_dimensions_from_folder(train_dir)

    train_full = PathImageFolder(train_dir, transform=make_transforms(augment_train))
    validation_full = PathImageFolder(validation_dir, transform=make_transforms(False))

    val_indices, test_indices = stratified_split_indices(
        validation_full.samples,
        val_fraction=val_fraction_from_validation,
        seed=seed,
    )

    train_ds = train_full
    val_ds = TransformSubset(validation_full, val_indices, transform=make_transforms(False))
    test_ds = TransformSubset(validation_full, test_indices, transform=make_transforms(False))

    return DatasetBundle(
        train=train_ds,
        val=val_ds,
        test=test_ds,
        class_names=train_full.classes,
        train_counts=class_counts_from_samples(train_full.samples, train_full.classes),
        val_counts=class_counts_from_samples(val_ds.samples, train_full.classes),
        test_counts=class_counts_from_samples(test_ds.samples, train_full.classes),
        original_image_dimensions=original_dimensions,
    )


def make_dataloaders(
    bundle: DatasetBundle,
    batch_size: int,
    num_workers: int = 0,
) -> Dict[str, DataLoader]:
    return {
        "train": DataLoader(bundle.train, batch_size=batch_size, shuffle=True, num_workers=num_workers),
        "val": DataLoader(bundle.val, batch_size=batch_size, shuffle=False, num_workers=num_workers),
        "test": DataLoader(bundle.test, batch_size=batch_size, shuffle=False, num_workers=num_workers),
    }


def unpack_batch(batch) -> Tuple[torch.Tensor, torch.Tensor, Optional[Sequence[str]]]:
    if len(batch) == 3:
        inputs, targets, paths = batch
        return inputs, targets, paths
    inputs, targets = batch
    return inputs, targets, None


class TwoLayerNet(nn.Module):
    def __init__(
        self,
        input_dim: int = 200 * 200,
        hidden_dim: int = 128,
        num_classes: int = 6,
        activation: str = "relu",
        stability: Optional[str] = None,
    ) -> None:
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.activation_name = activation
        self.bn = nn.BatchNorm1d(hidden_dim) if stability == "batchnorm" else None
        self.dropout = nn.Dropout(0.3) if stability == "dropout" else None
        self.fc2 = nn.Linear(hidden_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.view(x.size(0), -1)
        x = self.fc1(x)
        if self.activation_name == "relu":
            x = torch.relu(x)
        elif self.activation_name == "sigmoid":
            x = torch.sigmoid(x)
        else:
            raise ValueError(f"Unsupported activation: {self.activation_name}")
        if self.bn is not None:
            x = self.bn(x)
        if self.dropout is not None:
            x = self.dropout(x)
        return self.fc2(x)


class DefectCNN(nn.Module):
    def __init__(
        self,
        num_classes: int = 6,
        use_batchnorm: bool = False,
        dropout: float = 0.0,
        input_size: Tuple[int, int, int] = (1, 200, 200),
    ) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(1, 16, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(16) if use_batchnorm else None
        self.pool1 = nn.MaxPool2d(2)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(32) if use_batchnorm else None
        self.pool2 = nn.MaxPool2d(2)
        self.flatten = nn.Flatten()
        flat_dim = self._infer_flatten_dim(input_size)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else None
        self.fc = nn.Linear(flat_dim, num_classes)

    def _infer_flatten_dim(self, input_size: Tuple[int, int, int]) -> int:
        with torch.no_grad():
            x = torch.zeros(1, *input_size)
            x = self.pool1(torch.relu(self.conv1(x)))
            x = self.pool2(torch.relu(self.conv2(x)))
            return int(np.prod(x.shape[1:]))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        if self.bn1 is not None:
            x = self.bn1(x)
        x = torch.relu(x)
        x = self.pool1(x)
        x = self.conv2(x)
        if self.bn2 is not None:
            x = self.bn2(x)
        x = torch.relu(x)
        x = self.pool2(x)
        x = self.flatten(x)
        if self.dropout is not None:
            x = self.dropout(x)
        return self.fc(x)


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: Optional[torch.optim.Optimizer],
    device: torch.device,
) -> Dict[str, float]:
    training = optimizer is not None
    model.train(training)

    total_loss = 0.0
    total_correct = 0
    total_examples = 0

    for batch in loader:
        inputs, targets, _ = unpack_batch(batch)
        inputs = inputs.to(device)
        targets = targets.to(device)

        if training:
            optimizer.zero_grad()

        logits = model(inputs)
        loss = criterion(logits, targets)

        if training:
            loss.backward()
            optimizer.step()

        batch_size = targets.size(0)
        total_loss += loss.item() * batch_size
        total_correct += (logits.argmax(dim=1) == targets).sum().item()
        total_examples += batch_size

    return {
        "loss": total_loss / total_examples,
        "accuracy": total_correct / total_examples,
    }


def train_model(
    model: nn.Module,
    loaders: Dict[str, DataLoader],
    epochs: int,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    scheduler: Optional[StepLR] = None,
) -> Dict[str, List[float]]:
    criterion = nn.CrossEntropyLoss()
    model.to(device)

    history = {
        "train_loss": [],
        "train_accuracy": [],
        "val_loss": [],
        "val_accuracy": [],
        "learning_rate": [],
    }

    best_state = None
    best_val_loss = math.inf

    for _ in range(epochs):
        train_metrics = run_epoch(model, loaders["train"], criterion, optimizer, device)
        val_metrics = run_epoch(model, loaders["val"], criterion, None, device)

        history["train_loss"].append(train_metrics["loss"])
        history["train_accuracy"].append(train_metrics["accuracy"])
        history["val_loss"].append(val_metrics["loss"])
        history["val_accuracy"].append(val_metrics["accuracy"])
        history["learning_rate"].append(optimizer.param_groups[0]["lr"])

        if val_metrics["loss"] < best_val_loss:
            best_val_loss = val_metrics["loss"]
            best_state = copy.deepcopy(model.state_dict())

        if scheduler is not None:
            scheduler.step()

    if best_state is not None:
        model.load_state_dict(best_state)

    return history


@torch.no_grad()
def predict(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    model.eval()
    all_preds: List[int] = []
    all_targets: List[int] = []
    all_paths: List[str] = []
    for batch in loader:
        inputs, targets, paths = unpack_batch(batch)
        logits = model(inputs.to(device))
        preds = logits.argmax(dim=1).cpu().numpy()
        all_preds.extend(preds.tolist())
        all_targets.extend(targets.numpy().tolist())
        if paths is not None:
            all_paths.extend(list(paths))
    return np.array(all_targets), np.array(all_preds), all_paths


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int) -> np.ndarray:
    matrix = np.zeros((num_classes, num_classes), dtype=np.int64)
    for true, pred in zip(y_true, y_pred):
        matrix[true, pred] += 1
    return matrix


def classification_report_from_confusion(
    cm: np.ndarray,
    class_names: Sequence[str],
) -> Dict[str, Dict[str, float]]:
    report: Dict[str, Dict[str, float]] = {}
    for i, class_name in enumerate(class_names):
        tp = cm[i, i]
        fp = cm[:, i].sum() - tp
        fn = cm[i, :].sum() - tp
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        report[class_name] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }
    return report


def save_json(data: Dict, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2)


def save_pickle_checkpoint(payload: Dict[str, object], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, output_path)


def plot_curves(
    histories: Dict[str, Dict[str, List[float]]],
    metric_key: str,
    output_path: Path,
    title: str,
    ylabel: str,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(8, 5))
    for label, history in histories.items():
        plt.plot(history[metric_key], marker="o", label=label)
    plt.title(title)
    plt.xlabel("Epoch")
    plt.ylabel(ylabel)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def export_misclassified_examples(
    example_records: Sequence[Dict[str, object]],
    output_path: Path,
    title: str,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if not example_records:
        return

    output_path.parent.mkdir(parents=True, exist_ok=True)
    cols = min(3, len(example_records))
    rows = math.ceil(len(example_records) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 4 * rows))
    axes_array = np.array(axes).reshape(-1)

    for ax, record in zip(axes_array, example_records):
        with Image.open(record["path"]) as image:
            ax.imshow(image, cmap="gray")
        ax.set_title(f"T: {record['true']}\nP: {record['pred']}")
        ax.axis("off")

    for ax in axes_array[len(example_records):]:
        ax.axis("off")

    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def estimate_optimizer_memory_bytes(model: nn.Module, optimizer_name: str) -> int:
    param_count = sum(param.numel() for param in model.parameters())
    bytes_per_tensor = 4
    parameter_memory = param_count * bytes_per_tensor
    gradient_memory = param_count * bytes_per_tensor
    if optimizer_name == "sgd":
        state_memory = 0
    elif optimizer_name == "sgd_momentum":
        state_memory = param_count * bytes_per_tensor
    elif optimizer_name == "adam":
        state_memory = 2 * param_count * bytes_per_tensor
    else:
        raise ValueError(f"Unknown optimizer name: {optimizer_name}")
    return parameter_memory + gradient_memory + state_memory


def bytes_to_megabytes(num_bytes: int) -> float:
    return num_bytes / (1024 ** 2)
