#!/usr/bin/env python3
"""Fit the notebook-style 1-D CNN and score partitioned archive spectra.

The CNN uses the same fixed synthetic and archive partitions as the RF and LR.
Each spectrum is standardized independently as in the CNN notebook. The
notebook's three convolution/pooling blocks are retained, but pooling is
reduced to a factor of two because the shared wavelength band has only 47 bins.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from train_RF import (
    ARCHIVE_DIRECTORY,
    ARCHIVE_PARTITIONS,
    DEFAULT_LOWER_MICRON,
    DEFAULT_UPPER_MICRON,
    PROJECT_ROOT,
    SYNTHETIC_DATA,
    SYNTHETIC_MANIFEST,
    SYNTHETIC_PARAMETERS,
    SYNTHETIC_SEED,
    SEED_TAG,
    load_synthetic,
    load_synthetic_partitions,
    positive_class_probabilities,
    prepare_synthetic_features,
    print_archive_statistics,
    print_comparison_statistics,
    print_synthetic_statistics,
    report_metrics,
    score_archive,
    write_synthetic_results,
)


MODEL_NAME = "convolutional_neural_network"
RANDOM_SEED = 1
KERNEL_SIZE = 7
POOL_SIZE = 2
DEFAULT_EPOCHS = 12
DEFAULT_LEARNING_RATE = 2e-3
DEFAULT_BATCH_SIZE = 64


def select_device() -> torch.device:
    "Choose CUDA, Apple MPS, or CPU according to device availability."
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def standardize_spectra(features: np.ndarray) -> np.ndarray:
    """Apply the CNN notebook's per-spectrum mean/std normalization."""
    features = np.asarray(features, dtype=np.float64)
    if features.ndim != 2:
        raise ValueError("Spectral features must be a two-dimensional array")
    if not np.isfinite(features).all():
        raise ValueError("Spectral features contain non-finite values")
    centered = features - features.mean(axis=1, keepdims=True)
    standardized = centered / (features.std(axis=1, keepdims=True) + 1e-10)
    return standardized.astype(np.float32)


def make_model() -> nn.Sequential:
    "Build the one-dimensional convolutional classifier used for two-class spectrum prediction."
    return nn.Sequential(
        nn.Conv1d(1, 8, kernel_size=KERNEL_SIZE, padding=KERNEL_SIZE // 2),
        nn.ReLU(),
        nn.MaxPool1d(POOL_SIZE),
        nn.Conv1d(8, 16, kernel_size=KERNEL_SIZE, padding=KERNEL_SIZE // 2),
        nn.ReLU(),
        nn.MaxPool1d(POOL_SIZE),
        nn.Conv1d(16, 32, kernel_size=KERNEL_SIZE, padding=KERNEL_SIZE // 2),
        nn.ReLU(),
        nn.MaxPool1d(POOL_SIZE),
        nn.AdaptiveAvgPool1d(1),
        nn.Flatten(),
        nn.Linear(32, 2),
    )


def set_random_seed() -> None:
    "Seed PyTorch and enable deterministic cuDNN behavior for reproducible training."
    torch.manual_seed(RANDOM_SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(RANDOM_SEED)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def make_loader(
    features: np.ndarray,
    labels: np.ndarray,
    batch_size: int,
    shuffle: bool,
) -> DataLoader:
    "Wrap spectra and labels in a DataLoader, adding a channel dimension and optionally shuffling with a seeded generator."
    dataset = TensorDataset(
        torch.from_numpy(np.asarray(features, dtype=np.float32)).unsqueeze(1),
        torch.from_numpy(np.asarray(labels, dtype=np.int64)),
    )
    generator = torch.Generator().manual_seed(RANDOM_SEED) if shuffle else None
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        generator=generator,
    )


def train_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
) -> float:
    "Run one optimization epoch and return the sample-weighted mean training loss."
    model.train()
    total_loss = 0.0
    total_samples = 0
    for features, labels in loader:
        features = features.to(device)
        labels = labels.to(device)
        optimizer.zero_grad()
        loss = criterion(model(features), labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * labels.size(0)
        total_samples += labels.size(0)
    return total_loss / total_samples


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float]:
    "Evaluate the model without gradients and return mean loss and classification accuracy."
    model.eval()
    total_loss = 0.0
    correct = 0
    total_samples = 0
    with torch.inference_mode():
        for features, labels in loader:
            features = features.to(device)
            labels = labels.to(device)
            logits = model(features)
            total_loss += criterion(logits, labels).item() * labels.size(0)
            correct += int((logits.argmax(dim=1) == labels).sum().item())
            total_samples += labels.size(0)
    return total_loss / total_samples, correct / total_samples


def train_with_validation(
    train_features: np.ndarray,
    train_labels: np.ndarray,
    validation_features: np.ndarray,
    validation_labels: np.ndarray,
    epochs: int,
    learning_rate: float,
    batch_size: int,
    device: torch.device,
) -> tuple[nn.Sequential, list[dict[str, float]], int]:
    "Train across epochs, record validation metrics, restore the best-accuracy checkpoint, and return its history."
    set_random_seed()
    model = make_model().to(device)
    train_loader = make_loader(train_features, train_labels, batch_size, shuffle=True)
    validation_loader = make_loader(
        validation_features, validation_labels, batch_size=256, shuffle=False
    )
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    history = []
    best_accuracy = -1.0
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None

    for epoch in range(1, epochs + 1):
        train_loss = train_epoch(model, train_loader, optimizer, criterion, device)
        validation_loss, validation_accuracy = evaluate(
            model, validation_loader, criterion, device
        )
        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "validation_loss": validation_loss,
            "validation_accuracy": validation_accuracy,
        })
        print(
            f"[Epoch {epoch}/{epochs}] train loss: {train_loss:.4f} - "
            f"validation loss: {validation_loss:.4f} - "
            f"validation accuracy: {validation_accuracy:.1%}"
        )
        if validation_accuracy > best_accuracy:
            best_accuracy = validation_accuracy
            best_epoch = epoch
            best_state = {
                name: value.detach().cpu().clone()
                for name, value in model.state_dict().items()
            }

    if best_state is None:
        raise RuntimeError("CNN training did not produce a validation checkpoint")
    model.load_state_dict(best_state)
    print(
        f"Restored best validation checkpoint: epoch {best_epoch}, "
        f"accuracy {best_accuracy:.1%}"
    )
    return model, history, best_epoch


def fit_final_model(
    features: np.ndarray,
    labels: np.ndarray,
    epochs: int,
    learning_rate: float,
    batch_size: int,
    device: torch.device,
) -> nn.Sequential:
    "Train a fresh classifier on all supplied data for the requested number of epochs."
    set_random_seed()
    model = make_model().to(device)
    loader = make_loader(features, labels, batch_size, shuffle=True)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    for _ in range(epochs):
        train_epoch(model, loader, optimizer, criterion, device)
    return model


class CNNPredictor:
    """Expose the fitted PyTorch model through the shared classifier interface."""

    classes_ = np.array([0, 1], dtype=np.int8)

    def __init__(
        self, model: nn.Module, device: torch.device, batch_size: int = 256
    ) -> None:
        "Store the fitted model, inference device, and prediction batch size."
        self.model = model
        self.device = device
        self.batch_size = batch_size

    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        "Return the fitted CNN's class probabilities for each input spectrum."
        features = np.asarray(features, dtype=np.float32)
        if features.ndim != 2:
            raise ValueError("CNN prediction features must be a two-dimensional array")
        probabilities = []
        self.model.eval()
        with torch.inference_mode():
            for start in range(0, features.shape[0], self.batch_size):
                batch = torch.from_numpy(features[start:start + self.batch_size])
                logits = self.model(batch.unsqueeze(1).to(self.device))
                probabilities.append(torch.softmax(logits, dim=1).cpu().numpy())
        if not probabilities:
            return np.empty((0, 2), dtype=np.float32)
        return np.concatenate(probabilities, axis=0)


def main() -> None:
    "Train and evaluate the CNN on synthetic spectra, score archive spectra, and save the fitted model and result tables."
    parser = argparse.ArgumentParser(
        description="Evaluate the synthetic CNN and score partitioned archive spectra."
    )
    parser.add_argument("--data", type=Path, default=SYNTHETIC_DATA)
    parser.add_argument("--parameters", type=Path, default=SYNTHETIC_PARAMETERS)
    parser.add_argument("--manifest", type=Path, default=SYNTHETIC_MANIFEST)
    parser.add_argument("--partitions", type=Path, default=ARCHIVE_PARTITIONS)
    parser.add_argument("--archive-dir", type=Path, default=ARCHIVE_DIRECTORY)
    parser.add_argument("--lower-micron", type=float, default=DEFAULT_LOWER_MICRON)
    parser.add_argument("--upper-micron", type=float, default=DEFAULT_UPPER_MICRON)
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--learning-rate", type=float, default=DEFAULT_LEARNING_RATE)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument(
        "--synthetic-output",
        type=Path,
        default=PROJECT_ROOT / "ExoSyn" / f"synthetic_cnn_results_{SEED_TAG}.csv",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "ExoData" / "archival_cnn_results.csv",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=PROJECT_ROOT / "ExoSyn" / f"synthetic_cnn_model_{SEED_TAG}.pt",
    )
    args = parser.parse_args()
    if args.lower_micron >= args.upper_micron:
        parser.error("--lower-micron must be less than --upper-micron")
    if args.epochs < 1:
        parser.error("--epochs must be at least one")
    if args.learning_rate <= 0:
        parser.error("--learning-rate must be positive")
    if args.batch_size < 1:
        parser.error("--batch-size must be at least one")

    spectra_ppm, labels, row_ids, planet_types, wavelength_um, data_stats = (
        load_synthetic(args.data, args.parameters)
    )
    features, common_grid_um, valid_band = prepare_synthetic_features(
        spectra_ppm, wavelength_um, args.lower_micron, args.upper_micron
    )
    features = standardize_spectra(features)
    data_stats["band_invalid_rows"] = int((~valid_band).sum())
    labels = labels[valid_band]
    row_ids = row_ids[valid_band]
    planet_types = planet_types[valid_band]
    manifest, indexes = load_synthetic_partitions(
        args.manifest, row_ids, labels, planet_types
    )

    print_synthetic_statistics(data_stats, labels, row_ids, manifest, indexes)
    print(
        f"Model wavelength band: {common_grid_um[0]:.4f}-"
        f"{common_grid_um[-1]:.4f} um ({common_grid_um.size} bins)"
    )
    device = select_device()
    print(f"Using device: {device}")
    validation_model, history, best_epoch = train_with_validation(
        features[indexes["train"]],
        labels[indexes["train"]],
        features[indexes["validation"]],
        labels[indexes["validation"]],
        args.epochs,
        args.learning_rate,
        args.batch_size,
        device,
    )

    train_probabilities = positive_class_probabilities(
        CNNPredictor(validation_model, device), features[indexes["train"]]
    )
    validation_probabilities = positive_class_probabilities(
        CNNPredictor(validation_model, device), features[indexes["validation"]]
    )
    report_metrics(
        "Synthetic validation metrics (CNN fit on train; best validation checkpoint)",
        labels[indexes["validation"]],
        (validation_probabilities >= 0.5).astype(np.int8),
        validation_probabilities,
    )

    final_fit_indexes = np.concatenate((indexes["train"], indexes["validation"]))
    final_model = fit_final_model(
        features[final_fit_indexes],
        labels[final_fit_indexes],
        best_epoch,
        args.learning_rate,
        args.batch_size,
        device,
    )
    final_predictor = CNNPredictor(final_model, device)
    test_probabilities = positive_class_probabilities(
        final_predictor, features[indexes["test"]]
    )
    report_metrics(
        "Independent synthetic test metrics (CNN fit on train + validation)",
        labels[indexes["test"]],
        (test_probabilities >= 0.5).astype(np.int8),
        test_probabilities,
    )
    print(
        f"Final CNN refit: {best_epoch} epoch(s) on "
        f"{len(final_fit_indexes)} train + validation spectra"
    )
    print(
        f"Best validation epoch: {best_epoch}; "
        f"training loss at checkpoint: {history[best_epoch - 1]['train_loss']:.4f}"
    )

    synthetic_results = write_synthetic_results(
        args.synthetic_output,
        row_ids,
        planet_types,
        labels,
        indexes,
        {
            "train": train_probabilities,
            "validation": validation_probabilities,
            "test": test_probabilities,
        },
        common_grid_um,
        model_name=MODEL_NAME,
    )
    print(
        f"Saved {len(synthetic_results)} synthetic per-spectrum results "
        f"({int(synthetic_results['evaluation_eligible'].sum())} held-out, "
        f"{int((~synthetic_results['evaluation_eligible']).sum())} training/in-sample) "
        f"to {args.synthetic_output}"
    )

    args.model.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": {
                name: value.detach().cpu()
                for name, value in final_model.state_dict().items()
            },
            "model": MODEL_NAME,
            "torch_version": torch.__version__,
            "random_seed": RANDOM_SEED,
            "synthetic_data_seed": SYNTHETIC_SEED,
            "best_validation_epoch": best_epoch,
            "epochs_requested": args.epochs,
            "learning_rate": args.learning_rate,
            "batch_size": args.batch_size,
            "training_partitions": "synthetic train+validation",
            "input_standardization": "per-spectrum mean/std with 1e-10 epsilon",
            "kernel_size": KERNEL_SIZE,
            "pool_size": POOL_SIZE,
            "wavelength_um": common_grid_um,
        },
        args.model,
    )
    print(f"Saved final synthetic-trained CNN checkpoint: {args.model}")

    archive_results = score_archive(
        final_predictor,
        args.partitions,
        args.archive_dir,
        common_grid_um,
        args.output,
        model_name=MODEL_NAME,
        feature_transform=standardize_spectra,
    )
    print_archive_statistics(archive_results)
    print(f"Saved per-spectrum archival CNN results: {args.output}")
    print_comparison_statistics(synthetic_results, archive_results)


if __name__ == "__main__":
    main()
