
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "dataset"
MODEL_DIR = ROOT / "checkpoints"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

BATCH_SIZE = 16
EPOCHS = 30
LEARNING_RATE = 0.001


class ActionCNN(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.temporal_features = nn.Sequential(
            nn.Conv1d(99, 32, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.Conv1d(32, 32, kernel_size=5, padding=2),
            nn.ReLU(),
        )
        self.classifier = nn.Linear(64, num_classes)

    def forward(self, clips):
        features = self.temporal_features(clips.transpose(1, 2))
        average = features.mean(dim=-1)
        peak = features.amax(dim=-1)
        return self.classifier(torch.cat((average, peak), dim=-1))


def main():
    torch.manual_seed(42)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    print("Device:", device)

    # Load dataset
    X_train = np.load(DATA_DIR / "X_train.npy")
    y_train = np.load(DATA_DIR / "y_train.npy")
    X_val = np.load(DATA_DIR / "X_val.npy")
    y_val = np.load(DATA_DIR / "y_val.npy")

    train_dataset = TensorDataset(
        torch.tensor(X_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.long)
    )
    val_dataset = TensorDataset(
        torch.tensor(X_val, dtype=torch.float32),
        torch.tensor(y_val, dtype=torch.long)
    )

    train_loader = DataLoader(
        train_dataset, batch_size=BATCH_SIZE, shuffle=True
    )
    val_loader = DataLoader(
        val_dataset, batch_size=BATCH_SIZE
    )

    # Create temporal CNN
    labels = json.loads((DATA_DIR / "labels.json").read_text(encoding="utf-8"))
    class_totals = np.bincount(y_val, minlength=len(labels))
    if np.any(class_totals == 0):
        raise ValueError("Validation must contain at least one window per class.")
    model = ActionCNN(num_classes=len(labels)).to(device)

    train_totals = np.bincount(y_train, minlength=len(labels))
    if np.any(train_totals == 0):
        raise ValueError("Training must contain at least one window per class.")
    class_weights = len(y_train) / (len(labels) * train_totals)
    train_criterion = nn.CrossEntropyLoss(
        weight=torch.tensor(class_weights, dtype=torch.float32, device=device)
    )
    validation_criterion = nn.CrossEntropyLoss()
    for name, index in labels.items():
        print(f"{name}: {train_totals[index]} training windows, weight {class_weights[index]:.3f}")
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    best_balanced_acc = -1.0

    for epoch in range(EPOCHS):

        # Training
        model.train()
        train_loss = 0.0
        train_correct = 0

        for X, y in train_loader:
            X, y = X.to(device), y.to(device)

            optimizer.zero_grad()

            logits = model(X)
            loss = train_criterion(logits, y)

            loss.backward()
            optimizer.step()

            train_loss += loss.item() * len(y)
            train_correct += (
                logits.argmax(dim=1) == y
            ).sum().item()

        # Validation
        model.eval()
        val_loss = 0.0
        confusion = np.zeros((len(labels), len(labels)), dtype=np.int64)

        with torch.no_grad():
            for X, y in val_loader:
                X, y = X.to(device), y.to(device)

                logits = model(X)
                loss = validation_criterion(logits, y)

                val_loss += loss.item() * len(y)
                predictions = logits.argmax(dim=1)
                np.add.at(confusion, (y.cpu().numpy(), predictions.cpu().numpy()), 1)

        train_loss /= len(train_dataset)
        val_loss /= len(val_dataset)

        train_acc = train_correct / len(train_dataset)
        val_acc = confusion.trace() / len(val_dataset)
        balanced_acc = (confusion.diagonal() / class_totals).mean()

        print(
            f"Epoch {epoch + 1:02d}/{EPOCHS} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Train Acc: {train_acc:.3f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Acc: {val_acc:.3f} | Balanced Val Acc: {balanced_acc:.3f}"
        )

        if balanced_acc > best_balanced_acc:
            best_balanced_acc = balanced_acc
            best_val_acc = val_acc
            best_confusion = confusion.copy()
            best_epoch = epoch + 1
            torch.save(model.state_dict(), MODEL_DIR / "temporal_cnn_weighted.pth")

    print("\nTraining completed.")
    print(f"Selected epoch: {best_epoch}")
    print(f"Balanced validation accuracy: {best_balanced_acc:.1%}")
    print(f"Overall validation accuracy at selected epoch: {best_val_acc:.1%}")
    for name, index in labels.items():
        print(f"{name}: {best_confusion[index, index]}/{class_totals[index]} correct")
    print(f"Crouch predicted as walk: {best_confusion[labels['crouch'], labels['walk']]}")


if __name__ == "__main__":
    main()
