from pathlib import Path
import csv
import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import precision_recall_fscore_support, ConfusionMatrixDisplay
import matplotlib.pyplot as plt

data = load_iris()
def split(ids, n):
    return train_test_split(ids, test_size=n, stratify=data.target[ids], random_state=42)

train, remaining = split(np.arange(150), 60)
val, test = split(remaining, 30)
assert len(set(train) | set(val) | set(test)) == 150
scaler = StandardScaler().fit(data.data[train])
features = scaler.transform(data.data)
rates = [0.001, 0.005, 0.008]

# %% Train with identical initial weights and batch order
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

out = Path('runs')
out.mkdir(exist_ok=True)
x = torch.tensor(features, dtype=torch.float32)
y = torch.tensor(data.target, dtype=torch.long)
loss_fn = nn.CrossEntropyLoss()

def fit(rate):
    torch.manual_seed(53)
    layers = []
    for width in [4, 50, 50, 50, 50]:
        layers.extend([nn.Linear(width, 50), nn.ReLU()])
    model = nn.Sequential(*layers, nn.Linear(50, 3))
    batches = DataLoader(TensorDataset(x[train], y[train]), batch_size=16, shuffle=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=rate)
    history = []
    for epoch in range(10):
        model.train()
        for xb, yb in batches:
            optimizer.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            history.append([loss_fn(model(x[idx]), y[idx]).item() for idx in (train, val)])
    return model, np.array(history)

models = {rate: fit(rate) for rate in rates}
fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharey=True)
for ax, (rate, (_, history)) in zip(axes, models.items()):
    ax.plot(range(1, 11), history)
    ax.set(title=f'Adam LR {rate}', xlabel='Epoch')
    ax.legend(['Train', 'Validation'])
axes[0].set_ylabel('Cross-entropy')
fig.tight_layout()
fig.savefig(out / 'loss.png')
plt.show()

# %% Evaluate all predeclared settings
fig, axes = plt.subplots(1, 3, figsize=(13, 4))
with (out / 'metrics.csv').open('w', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(['lr', 'accuracy', 'weighted_precision', 'weighted_recall', 'weighted_f1'])
    for ax, (rate, (model, _)) in zip(axes, models.items()):
        with torch.no_grad():
            pred = model(x[test]).argmax(1).numpy()
        truth = data.target[test]
        p, r, f1, _ = precision_recall_fscore_support(truth, pred, average='weighted', zero_division=0)
        writer.writerow([rate, (pred == truth).mean(), p, r, f1])
        ConfusionMatrixDisplay.from_predictions(truth, pred, display_labels=data.target_names,
                                                ax=ax, colorbar=False, cmap='Blues')
        ax.set_title(f'Adam LR {rate}')
fig.tight_layout()
fig.savefig(out / 'confusion.png')
plt.show()
print((out / 'metrics.csv').read_text())
