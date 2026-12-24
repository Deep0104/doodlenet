"""Train a small CNN on Google's Quick, Draw! bitmaps and export it to ONNX."""
import json
import urllib.request
from pathlib import Path

import numpy as np
import torch
from torch import nn

CLASSES = ["apple", "bicycle", "car", "cat", "clock", "fish", "house", "star", "tree", "umbrella"]
PER_CLASS = 12000
EPOCHS = 10
ROOT = Path(__file__).parent.parent
DATA = ROOT / "training" / "data"
URL = "https://storage.googleapis.com/quickdraw_dataset/full/numpy_bitmap/{}.npy"


def load_class(name):
    # The full files are large, so request only the first PER_CLASS drawings.
    path = DATA / f"{name}.bin"
    if not path.exists():
        def get(start, end):
            request = urllib.request.Request(URL.format(name), headers={"Range": f"bytes={start}-{end}"})
            with urllib.request.urlopen(request) as response:
                return response.read()
        head = get(0, 11)
        offset = 10 + int.from_bytes(head[8:10], "little")  # .npy v1 header length
        path.write_bytes(get(offset, offset + PER_CLASS * 784 - 1))
    return np.frombuffer(path.read_bytes(), dtype=np.uint8).reshape(-1, 784)


class Net(nn.Module):
    def __init__(self, classes):
        super().__init__()
        def block(a, b):
            return nn.Sequential(nn.Conv2d(a, b, 3, padding=1), nn.BatchNorm2d(b), nn.ReLU(), nn.MaxPool2d(2))
        self.body = nn.Sequential(block(1, 32), block(32, 64), block(64, 128))
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(0.3), nn.Linear(128 * 9, 128), nn.ReLU(),
                                  nn.Linear(128, classes))

    def forward(self, x):
        return self.head(self.body(x))


def augment(x):
    # Small random rotation, scale and shift.
    n = len(x)
    angle = (torch.rand(n, device=x.device) - 0.5) * 0.4
    scale = 1 + (torch.rand(n, device=x.device) - 0.5) * 0.2
    theta = torch.zeros(n, 2, 3, device=x.device)
    theta[:, 0, 0] = theta[:, 1, 1] = angle.cos() * scale
    theta[:, 0, 1] = -angle.sin() * scale
    theta[:, 1, 0] = angle.sin() * scale
    theta[:, :, 2] = (torch.rand(n, 2, device=x.device) - 0.5) * 0.2
    grid = nn.functional.affine_grid(theta, x.shape, align_corners=False)
    return nn.functional.grid_sample(x, grid, align_corners=False)


def main():
    torch.manual_seed(0)
    DATA.mkdir(exist_ok=True)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    x = np.concatenate([load_class(c) for c in CLASSES])
    y = np.repeat(np.arange(len(CLASSES)), PER_CLASS)
    order = np.random.default_rng(0).permutation(len(x))
    x = torch.tensor(x[order].copy()).float().div(255).view(-1, 1, 28, 28)
    y = torch.tensor(y[order])
    n_test = n_val = len(x) // 10
    test, val, train = slice(0, n_test), slice(n_test, n_test + n_val), slice(n_test + n_val, None)

    model = Net(len(CLASSES)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=0.01)
    batches = len(y[train]) // 256
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, 3e-3, total_steps=EPOCHS * batches)

    @torch.no_grad()
    def predict(data):
        model.eval()
        return torch.cat([model(b.to(device)).argmax(1).cpu() for b in data.split(1024)])

    best, history = 0.0, []
    for epoch in range(EPOCHS):
        model.train()
        shuffled = torch.randperm(len(y[train]))
        for i in range(batches):
            idx = shuffled[i * 256:(i + 1) * 256]
            loss = nn.functional.cross_entropy(model(augment(x[train][idx].to(device))), y[train][idx].to(device))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            schedule.step()
        accuracy = (predict(x[val]) == y[val]).float().mean().item()
        history.append(round(accuracy, 4))
        print(f"epoch {epoch + 1}: loss {loss.item():.3f} val accuracy {accuracy:.4f}", flush=True)
        if accuracy > best:
            best = accuracy
            torch.save(model.state_dict(), DATA / "best.pt")

    model.load_state_dict(torch.load(DATA / "best.pt"))
    predictions = predict(x[test])
    matrix = np.zeros((len(CLASSES), len(CLASSES)), int)
    np.add.at(matrix, (y[test].numpy(), predictions.numpy()), 1)
    per_class = {}
    for i, name in enumerate(CLASSES):
        correct, total = matrix[i, i], matrix[i].sum()
        per_class[name] = round(float(correct / total), 4)
    metrics = {
        "test_accuracy": round((predictions == y[test]).float().mean().item(), 4),
        "val_history": history,
        "train_images": len(y[train]), "test_images": len(y[test]),
        "parameters": sum(p.numel() for p in model.parameters()),
        "per_class_accuracy": per_class,
        "confusion_matrix": matrix.tolist(),
        "classes": CLASSES,
    }
    out = ROOT / "docs"
    (out / "metrics.json").write_text(json.dumps(metrics))
    torch.onnx.export(model.cpu().eval(), torch.zeros(1, 1, 28, 28), out / "model.onnx",
                      input_names=["image"], output_names=["logits"], dynamo=False)
    print("test accuracy", metrics["test_accuracy"])


if __name__ == "__main__":
    main()
