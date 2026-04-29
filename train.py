# SignSense Training Pipeline
# Implements: data loading, model training, logging, and checkpointing
# See design.md for full specification

import logging
import os
import random

import numpy as np
import torch
import torch.nn as nn
from torch import Tensor
from torch.utils.data import DataLoader, TensorDataset

logger = logging.getLogger(__name__)


class SignSenseModel(nn.Module):
    """LSTM-based model for ASL sign classification from hand landmark sequences.

    Accepts input tensors of shape (batch_size, 30, 63) where each frame contains
    21 hand landmarks × 3 coordinates (x, y, z). Outputs raw logits of shape
    (batch_size, num_classes).
    """

    def __init__(
        self,
        input_size: int = 63,
        hidden_size: int = 128,
        num_layers: int = 2,
        num_classes: int = 10,
    ):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
        )
        self.fc = nn.Linear(hidden_size, num_classes)

    def forward(self, x: Tensor) -> Tensor:
        # x shape: (batch_size, 30, 63)
        lstm_out, _ = self.lstm(x)
        # Take the last time step's hidden state
        last_hidden = lstm_out[:, -1, :]
        # Pass through fully connected layer to get logits
        logits = self.fc(last_hidden)
        # logits shape: (batch_size, num_classes)
        return logits


EXPECTED_SHAPE = (30, 63)


def load_data(
    data_dir: str,
) -> tuple[torch.Tensor, torch.Tensor, list[str]]:
    """Load landmark sequences from .npy files organised in label subdirectories.

    Directory layout expected::

        data_dir/
        ├── hello/
        │   ├── sample_001.npy   # shape (30, 63)
        │   └── ...
        └── thank_you/
            └── ...

    Each subdirectory name is treated as the class label.

    Args:
        data_dir: Root directory containing one subdirectory per class.

    Returns:
        A tuple of (samples, labels, label_names) where:
        - samples: float32 tensor of shape (N, 30, 63)
        - labels: int64 tensor of shape (N,) with label indices
        - label_names: sorted list of class label strings

    Raises:
        ValueError: If no valid .npy files are found.
    """
    samples: list[np.ndarray] = []
    labels: list[int] = []

    # Build sorted label-to-index mapping from subdirectory names
    subdirs = sorted(
        entry
        for entry in os.listdir(data_dir)
        if os.path.isdir(os.path.join(data_dir, entry))
    )
    label_to_index: dict[str, int] = {name: idx for idx, name in enumerate(subdirs)}

    for label_name, label_idx in label_to_index.items():
        label_dir = os.path.join(data_dir, label_name)
        for filename in sorted(os.listdir(label_dir)):
            if not filename.endswith(".npy"):
                continue
            filepath = os.path.join(label_dir, filename)
            try:
                data = np.load(filepath)
            except Exception:
                logger.error(
                    "Failed to load file %s, skipping",
                    filepath,
                )
                continue

            if data.shape != EXPECTED_SHAPE:
                logger.error(
                    "Invalid shape in %s: got %s, expected %s — skipping",
                    filepath,
                    data.shape,
                    EXPECTED_SHAPE,
                )
                continue

            samples.append(data)
            labels.append(label_idx)

    if not samples:
        raise ValueError(
            f"No valid .npy files with shape {EXPECTED_SHAPE} found in {data_dir}"
        )

    samples_tensor = torch.tensor(np.array(samples), dtype=torch.float32)
    labels_tensor = torch.tensor(labels, dtype=torch.int64)
    label_names = list(label_to_index.keys())

    return samples_tensor, labels_tensor, label_names


def split_data(
    samples: torch.Tensor,
    labels: torch.Tensor,
    train_ratio: float = 0.8,
    seed: int = 42,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Split samples and labels into training and validation sets.

    Uses a seeded random shuffle for reproducibility.

    Args:
        samples: Tensor of shape (N, 30, 63).
        labels: Tensor of shape (N,).
        train_ratio: Fraction of data used for training (default 0.8).
        seed: Random seed for reproducibility.

    Returns:
        (train_samples, train_labels, val_samples, val_labels)
    """
    n = len(samples)
    indices = list(range(n))
    random.seed(seed)
    random.shuffle(indices)

    split_idx = int(n * train_ratio)
    train_indices = indices[:split_idx]
    val_indices = indices[split_idx:]

    return (
        samples[train_indices],
        labels[train_indices],
        samples[val_indices],
        labels[val_indices],
    )


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
) -> tuple[float, float]:
    """Run one training epoch.

    Args:
        model: The SignSenseModel.
        loader: DataLoader for training data.
        optimizer: Optimizer instance.
        criterion: Loss function.

    Returns:
        (average_loss, accuracy) for the epoch.
    """
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0

    for batch_samples, batch_labels in loader:
        optimizer.zero_grad()
        outputs = model(batch_samples)
        loss = criterion(outputs, batch_labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * batch_samples.size(0)
        preds = outputs.argmax(dim=1)
        correct += (preds == batch_labels).sum().item()
        total += batch_samples.size(0)

    avg_loss = total_loss / total if total > 0 else 0.0
    accuracy = correct / total if total > 0 else 0.0
    return avg_loss, accuracy


def validate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
) -> tuple[float, float]:
    """Run a validation pass.

    Args:
        model: The SignSenseModel.
        loader: DataLoader for validation data.
        criterion: Loss function.

    Returns:
        (average_loss, accuracy) for the validation set.
    """
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for batch_samples, batch_labels in loader:
            outputs = model(batch_samples)
            loss = criterion(outputs, batch_labels)

            total_loss += loss.item() * batch_samples.size(0)
            preds = outputs.argmax(dim=1)
            correct += (preds == batch_labels).sum().item()
            total += batch_samples.size(0)

    avg_loss = total_loss / total if total > 0 else 0.0
    accuracy = correct / total if total > 0 else 0.0
    return avg_loss, accuracy


def main() -> None:
    """Orchestrate the full training pipeline.

    1. Configure logging to logs/training_SignSense.log
    2. Load data from data/
    3. Split into train/val sets
    4. Create DataLoaders
    5. Instantiate model, optimizer, criterion
    6. Training loop with logging and checkpoint placeholder
    """
    # --- Logging setup ---
    os.makedirs("logs", exist_ok=True)
    file_handler = logging.FileHandler("logs/training_SignSense.log")
    file_handler.setLevel(logging.INFO)
    formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    logger.setLevel(logging.INFO)

    logger.info("Starting SignSense training pipeline")

    # --- Data loading ---
    samples, labels, label_names = load_data("data")
    num_classes = len(label_names)
    logger.info(
        "Loaded %d samples across %d classes: %s",
        len(samples),
        num_classes,
        label_names,
    )

    # --- Train/validation split ---
    train_samples, train_labels, val_samples, val_labels = split_data(
        samples, labels
    )
    logger.info(
        "Split data: %d training, %d validation",
        len(train_samples),
        len(val_samples),
    )

    # --- DataLoaders ---
    train_dataset = TensorDataset(train_samples, train_labels)
    val_dataset = TensorDataset(val_samples, val_labels)
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)

    # --- Model, optimizer, criterion ---
    model = SignSenseModel(num_classes=num_classes)
    optimizer = torch.optim.Adam(model.parameters())
    criterion = nn.CrossEntropyLoss()

    # --- Training loop ---
    num_epochs = 50
    best_val_acc = 0.0

    for epoch in range(1, num_epochs + 1):
        train_loss, train_acc = train_one_epoch(
            model, train_loader, optimizer, criterion
        )
        logger.info(
            "Epoch %d - train_loss: %.4f, train_acc: %.4f",
            epoch,
            train_loss,
            train_acc,
        )

        val_loss, val_acc = validate(model, val_loader, criterion)
        logger.info(
            "Epoch %d - val_loss: %.4f, val_acc: %.4f",
            epoch,
            val_loss,
            val_acc,
        )

        # Checkpoint saving placeholder (fully wired in Task 2.8)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), "SignSense_best.pth")
            logger.info(
                "New best model saved (val_acc: %.4f)",
                best_val_acc,
            )

    logger.info("Training complete. Best validation accuracy: %.4f", best_val_acc)


if __name__ == "__main__":
    main()
