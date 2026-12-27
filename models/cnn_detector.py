import os
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report

CLASS_LABELS = [
    "Normal\nTransient",
    "Time-Delay\nAttack",
    "Sensor\nFDIA",
    "Capacitor\nAging",
]

class InverterCNN1D(nn.Module):
    """
    Lightweight 1D-CNN for real-time cyber-physical anomaly classification
    on 6-channel, 100 ms (100-sample @ 1 kHz) microgrid inverter windows.
    """

    def __init__(self, in_channels=6, num_classes=4):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(in_channels, 32, kernel_size=7, padding=3),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(2),  # 100 -> 50

            nn.Conv1d(32, 64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(2),  # 50 -> 25

            nn.Conv1d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),  # 25 -> 1
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.2),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))

def train_and_evaluate():
    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Load dataset generated on Day 3: X shape (N, 6, 100), y shape (N,)
    data = np.load("data/inverter_dataset.npz")
    X = data["X"]
    y = data["y"]

    # 2. Split by episode (4 windows per episode) to prevent data leakage
    windows_per_ep = 4
    num_episodes = len(X) // windows_per_ep
    ep_indices = np.random.permutation(num_episodes)
    split_ep = int(0.8 * num_episodes)

    train_eps = ep_indices[:split_ep]
    test_eps = ep_indices[split_ep:]

    train_idx = np.concatenate([np.arange(e * windows_per_ep, (e + 1) * windows_per_ep) for e in train_eps])
    test_idx = np.concatenate([np.arange(e * windows_per_ep, (e + 1) * windows_per_ep) for e in test_eps])

    X_train, y_train = X[train_idx], y[train_idx]
    X_test, y_test = X[test_idx], y[test_idx]

    # 3. Compute per-channel mean & std strictly from training set
    mean = X_train.mean(axis=(0, 2), keepdims=True)
    std = X_train.std(axis=(0, 2), keepdims=True) + 1e-6

    X_train_norm = (X_train - mean) / std
    X_test_norm = (X_test - mean) / std

    train_loader = DataLoader(
        TensorDataset(torch.tensor(X_train_norm), torch.tensor(y_train)),
        batch_size=32,
        shuffle=True,
    )

    # 4. Initialize model, loss, and optimizer
    model = InverterCNN1D(in_channels=6, num_classes=4).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)

    epochs = 35
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss, correct, total = 0.0, 0, 0
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            logits = model(bx)
            loss = criterion(logits, by)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * bx.size(0)
            correct += (logits.argmax(dim=1) == by).sum().item()
            total += bx.size(0)

        if epoch % 5 == 0 or epoch == 1:
            print(f"Epoch {epoch:02d}/{epochs} | Train Loss: {total_loss/total:.4f} | Train Acc: {100*correct/total:.2f}%")

    # 5. Evaluate on unseen test episodes
    model.eval()
    with torch.no_grad():
        logits_test = model(torch.tensor(X_test_norm).to(device))
        preds = logits_test.argmax(dim=1).cpu().numpy()

    test_acc = 100.0 * (preds == y_test).mean()
    print(f"\nTest Accuracy (Unseen Episodes): {test_acc:.2f}%\n")
    print(classification_report(y_test, preds, target_names=[c.replace("\n", " ") for c in CLASS_LABELS]))

    # 6. Save model weights + normalization stats for closed-loop inference
    os.makedirs("models", exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "mean": mean.astype(np.float32),
            "std": std.astype(np.float32),
        },
        "models/detector_bundle.pt",
    )
    print("Saved trained model bundle to models/detector_bundle.pt")

    # 7. Plot & save GitHub Visual #2: Confusion Matrix
    cm = confusion_matrix(y_test, preds, normalize="true") * 100.0
    fig, ax = plt.subplots(figsize=(7, 5.8))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues", vmin=0, vmax=100)
    plt.colorbar(im, ax=ax, label="Classification Rate (%)")

    ax.set(
        xticks=np.arange(4),
        yticks=np.arange(4),
        xticklabels=CLASS_LABELS,
        yticklabels=CLASS_LABELS,
        ylabel="True Physical / Cyber State",
        xlabel="1D-CNN Predicted Class",
        title=f"PyTorch 1D-CNN Anomaly Confusion Matrix (Test Acc: {test_acc:.1f}%)",
    )

    for i in range(4):
        for j in range(4):
            color = "white" if cm[i, j] > 55 else "black"
            ax.text(j, i, f"{cm[i, j]:.1f}%", ha="center", va="center", color=color, fontweight="bold")

    plt.tight_layout()
    os.makedirs("results", exist_ok=True)
    plt.savefig("results/confusion_matrix.png", dpi=150)
    print("Saved GitHub visual to results/confusion_matrix.png")
    plt.show()

if __name__ == "__main__":
    train_and_evaluate()
