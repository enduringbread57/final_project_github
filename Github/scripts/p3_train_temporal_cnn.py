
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
    crouch_id = labels["crouch"]
    walk_id = labels["walk"]
    model = ActionCNN(num_classes=len(labels)).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    best_val_acc = -1.0

    for epoch in range(EPOCHS):

        # Training
        model.train()
        train_loss = 0.0
        train_correct = 0

        for X, y in train_loader:
            X, y = X.to(device), y.to(device)

            optimizer.zero_grad()

            logits = model(X)
            loss = criterion(logits, y)

            loss.backward()
            optimizer.step()

            train_loss += loss.item() * len(y)
            train_correct += (
                logits.argmax(dim=1) == y
            ).sum().item()

        # Validation
        model.eval()
        val_loss = 0.0
        val_correct = 0
        crouch_correct = 0
        crouch_as_walk = 0

        with torch.no_grad():
            for X, y in val_loader:
                X, y = X.to(device), y.to(device)

                logits = model(X)
                loss = criterion(logits, y)

                val_loss += loss.item() * len(y)
                predictions = logits.argmax(dim=1)
                val_correct += (predictions == y).sum().item()
                actual_crouch = y == crouch_id
                crouch_correct += (actual_crouch & (predictions == crouch_id)).sum().item()
                crouch_as_walk += (actual_crouch & (predictions == walk_id)).sum().item()

        train_loss /= len(train_dataset)
        val_loss /= len(val_dataset)

        train_acc = train_correct / len(train_dataset)
        val_acc = val_correct / len(val_dataset)

        print(
            f"Epoch {epoch + 1:02d}/{EPOCHS} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Train Acc: {train_acc:.3f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Acc: {val_acc:.3f}"
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_crouch_correct = crouch_correct
            best_crouch_as_walk = crouch_as_walk

            torch.save(
                model.state_dict(),
                MODEL_DIR / "temporal_cnn.pth"
            )

    print("\nTraining completed.")
    print(f"Best validation accuracy: {best_val_acc:.1%}")
    crouch_total = int(np.count_nonzero(y_val == crouch_id))
    print(f"Crouch correctly predicted at best epoch: {best_crouch_correct}/{crouch_total}")
    print(f"Crouch predicted as walk at best epoch: {best_crouch_as_walk}/{crouch_total}")


if __name__ == "__main__":
    main()
