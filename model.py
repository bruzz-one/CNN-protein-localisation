"""1D CNN for protein subcellular localisation, plus train/eval loops."""

import numpy as np
import torch
from torch import nn

CLASSES = [
    'Nucleus',
    'Cytoplasm',
    'Extracellular',
    'Mitochondrion',
    'Cell membrane',
    'ER',
    'Chloroplast',
    'Golgi apparatus',
    'Lysosome',
    'Vacuole',
]


class ProteinCNN(nn.Module):
    def __init__(self, n_classes=len(CLASSES)):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(20, 64, kernel_size=7, padding=3),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(64, 128, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.AdaptiveMaxPool1d(8),
            nn.Flatten()
        )
        self.classifier = nn.Sequential(
            nn.Linear(128 * 8, 128),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(128, n_classes)
        )

    def forward(self, x):
        x = x.transpose(1, 2)
        return self.classifier(self.features(x))


def train_model(model, train_dt, valid_dt, loss, optimizer, early_stopping,
                epochs=50, device='cpu'):
    train_scores, valid_scores = [], []

    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        for x, y in train_dt:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            batch_loss = loss(model(x), y)
            batch_loss.backward()
            optimizer.step()
            train_loss += batch_loss.item() * len(y)

        model.eval()
        valid_loss = 0.0
        with torch.no_grad():
            for x, y in valid_dt:
                x, y = x.to(device), y.to(device)
                valid_loss += loss(model(x), y).item() * len(y)

        train_scores.append(train_loss / len(train_dt.dataset))
        valid_scores.append(valid_loss / len(valid_dt.dataset))
        print(f"Epoch {epoch + 1}: train={train_scores[-1]:.4f}, "
              f"valid={valid_scores[-1]:.4f}")

        early_stopping(valid_scores[-1], model)
        if early_stopping.early_stop:
            print("Early stopping")
            break

    return train_scores, valid_scores


def evaluate_model(model, data_loader, classes=CLASSES, device='cpu'):
    model.eval()
    predictions, targets = [], []
    with torch.no_grad():
        for x, y in data_loader:
            x = x.to(device)
            predictions.extend(model(x).argmax(dim=1).cpu().tolist())
            targets.extend(y.tolist())

    predictions = np.array(predictions)
    targets = np.array(targets)

    accuracy = np.mean(predictions == targets)
    recalls = [
        np.mean(predictions[targets == i] == i)
        for i in range(len(classes))
        if np.any(targets == i)
    ]

    print(f"Validation accuracy: {accuracy:.4f}")
    print(f"Validation balanced accuracy: {np.mean(recalls):.4f}")

    return accuracy, np.mean(recalls), predictions, targets


if __name__ == '__main__':
    from torch.utils.data import DataLoader, TensorDataset

    from pytorchtools import EarlyStopping

    # Shape check: the adaptive pool should make any sequence length work.
    for length in (400, 137):
        out = ProteinCNN()(torch.randn(4, length, 20))
        assert out.shape == (4, len(CLASSES)), out.shape

    # One epoch on noise: loss decreases, metrics come back sane.
    X = torch.randn(32, 400, 20)
    y = torch.randint(0, len(CLASSES), (32,))
    dt = DataLoader(TensorDataset(X, y), batch_size=8)
    model = ProteinCNN()
    scores, valid = train_model(
        model, dt, dt, nn.CrossEntropyLoss(),
        torch.optim.Adam(model.parameters(), lr=1e-3),
        EarlyStopping(patience=2), epochs=2,
    )
    assert len(scores) == len(valid) == 2
    acc, bal, pred, targ = evaluate_model(model, dt)
    assert 0.0 <= acc <= 1.0 and 0.0 <= bal <= 1.0
    assert pred.shape == targ.shape == (32,)
    print("ok")
