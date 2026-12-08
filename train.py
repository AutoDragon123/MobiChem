"""Single-channel spectral adaptation of the MobiChem regression pipeline."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import loadmat
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset


ROOT = Path(__file__).resolve().parent


def conv(in_channels, out_channels, size=3, stride=1):
    return nn.Conv1d(in_channels, out_channels, size, stride, size // 2, bias=False)


class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride):
        super().__init__()
        self.main = nn.Sequential(
            conv(in_channels, out_channels, stride=stride),
            nn.BatchNorm1d(out_channels),
            nn.ReLU(),
            conv(out_channels, out_channels),
            nn.BatchNorm1d(out_channels),
        )
        self.skip = nn.Identity()
        if stride != 1 or in_channels != out_channels:
            self.skip = nn.Sequential(
                conv(in_channels, out_channels, size=1, stride=stride),
                nn.BatchNorm1d(out_channels),
            )

    def forward(self, x):
        return F.relu(self.main(x) + self.skip(x))


class SpectralResNet18(nn.Module):
    def __init__(self):
        super().__init__()
        layers = [
            conv(1, 16, size=7, stride=4),
            nn.BatchNorm1d(16),
            nn.ReLU(),
            nn.MaxPool1d(3, stride=2, padding=1),
        ]
        width = 16
        for index, channels in enumerate((16, 32, 64, 128)):
            layers.append(ResidualBlock(width, channels, stride=2 if index else 1))
            layers.append(ResidualBlock(channels, channels, stride=1))
            width = channels
        # Preserve coarse spectral position in the embedding.
        layers.extend([nn.AdaptiveAvgPool1d(4), nn.Flatten()])
        self.encoder = nn.Sequential(*layers)
        self.embedding_size = width * 4

    def forward(self, x):
        return self.encoder(x)


def ranking_loss(features, targets, temperature=2.0):
    """Each pair competes with pairs at least as far away in target space."""
    size = len(targets)
    keep = ~torch.eye(size, dtype=torch.bool, device=targets.device)
    label_distance = (targets[:, None] - targets[None, :]).abs()
    # Direct Euclidean calculation gives zero for exactly equal features.
    similarities = -torch.cdist(
        features, features, compute_mode="donot_use_mm_for_euclid_dist"
    ) / temperature
    distances, order = label_distance[keep].reshape(size, -1).sort(dim=1)
    logits = similarities[keep].reshape(size, -1).gather(1, order)
    suffix_logsumexp = logits.flip(1).logcumsumexp(1).flip(1)
    # Equal label distances share a denominator, including the candidate itself.
    first_tied = torch.searchsorted(distances, distances)
    return (suffix_logsumexp.gather(1, first_tied) - logits).mean()


def augment(x):
    shape = (len(x), 1, 1)
    gain = 1 + 0.015 * torch.randn(shape, device=x.device)
    offset = 0.015 * torch.randn(shape, device=x.device)
    return gain * x + offset + 0.01 * torch.randn_like(x)


def load_apple1(data_root, split_path):
    files = [p for p in data_root.rglob("apple.mat") if p.parent.name == "apple1"]
    if len(files) != 1:
        raise ValueError(f"Expected one apple1/apple.mat, found {len(files)}")
    spectra = loadmat(files[0])["apple"].astype(np.float32)
    labels = pd.read_excel(
        files[0].with_name("applessc.xlsx"), header=None
    ).to_numpy(dtype=np.float32)
    if spectra.ndim != 2 or labels.shape != (len(spectra), 1):
        raise ValueError("Apple spectra and labels must have matching rows and one SSC column")
    if not np.isfinite(spectra).all() or not np.isfinite(labels).all():
        raise ValueError("Spectra and labels must be finite")

    split = json.loads(split_path.read_text(encoding="utf-8"))
    rows = [split[name] for name in ("train", "validation", "test")]
    if any(len(part) < 2 for part in rows) or sorted(sum(rows, [])) != list(range(len(spectra))):
        raise ValueError("Expected a complete, nonoverlapping split of the spectrum row indices")
    return torch.from_numpy(spectra), torch.from_numpy(labels[:, 0]), rows


def preprocess(spectra, mean, scale):
    snv = (spectra - spectra.mean(1, keepdim=True)) / spectra.std(
        1, keepdim=True, unbiased=False
    ).clamp_min(1e-6)
    return ((snv - mean) / scale).unsqueeze(1)


def fit_encoder(model, train_x, train_y, val_x, val_y, args):
    batches = DataLoader(TensorDataset(train_x, train_y), batch_size=64, shuffle=True)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.MultiStepLR(
        optimizer, milestones=[max(1, args.encoder_epochs * 3 // 4)], gamma=0.1
    )
    best_state, best_loss, best_epoch = None, float("inf"), 0
    history = []
    for epoch in range(1, args.encoder_epochs + 1):
        model.train()
        train_losses = []
        for x, y in batches:
            features = model(torch.cat([augment(x), augment(x)]))
            loss = ranking_loss(features, y.repeat(2))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            train_losses.append(loss.item())
        schedule.step()

        model.eval()
        with torch.no_grad():
            val_features = model(val_x)
            val_loss = ranking_loss(val_features.repeat(2, 1), val_y.repeat(2)).item()
        history.append((epoch, float(np.mean(train_losses)), val_loss))
        if val_loss < best_loss:
            best_loss, best_epoch = val_loss, epoch
            best_state = {name: value.detach().clone() for name, value in model.state_dict().items()}
        if epoch == 1 or epoch % 10 == 0:
            print(f"Encoder {epoch}: validation RnC = {val_loss:.4f}", flush=True)
        if epoch - best_epoch >= args.patience:
            break
    if best_state is None:
        raise RuntimeError("Encoder training produced no finite validation loss")
    model.load_state_dict(best_state)
    model.requires_grad_(False).eval()
    return best_epoch, history


def fit_regressor(train_features, train_y, val_features, val_y, epochs):
    head = nn.Linear(train_features.shape[1], 1).to(train_features.device)
    batches = DataLoader(
        TensorDataset(train_features, train_y), batch_size=128, shuffle=True
    )
    optimizer = torch.optim.SGD(head.parameters(), lr=0.1, momentum=0.9, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.MultiStepLR(
        optimizer, milestones=[max(1, epochs * 2 // 3)], gamma=0.1
    )
    best_state, best_rmse, best_epoch = None, float("inf"), 0
    history = []
    for epoch in range(1, epochs + 1):
        train_losses = []
        for features, y in batches:
            loss = F.l1_loss(head(features).squeeze(1), y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            train_losses.append(loss.item())
        schedule.step()
        with torch.no_grad():
            rmse = (head(val_features).squeeze(1) - val_y).square().mean().sqrt().item()
        history.append((epoch, float(np.mean(train_losses)), rmse))
        if rmse < best_rmse:
            best_rmse, best_epoch = rmse, epoch
            best_state = {name: value.detach().clone() for name, value in head.state_dict().items()}
    if best_state is None:
        raise RuntimeError("Linear regression produced no finite validation RMSE")
    head.load_state_dict(best_state)
    print(f"Linear regressor: best epoch = {best_epoch}", flush=True)
    return head, best_epoch, history


def write_csv(path, columns, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(columns)
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT.parent / "data")
    parser.add_argument("--split", type=Path, default=ROOT.parent / "CWT_DWT_DRSN/outputs/split.json")
    parser.add_argument("--out", type=Path, default=ROOT / "outputs")
    parser.add_argument("--encoder-epochs", type=int, default=100)
    parser.add_argument("--linear-epochs", type=int, default=300)
    parser.add_argument("--patience", type=int, default=35)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if min(args.encoder_epochs, args.linear_epochs, args.patience) < 1:
        parser.error("Epoch counts and patience must be positive")

    torch.manual_seed(args.seed)
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    spectra, y, (train, val, test) = load_apple1(args.data, args.split)
    # Fit centering and scaling on SNV-treated training spectra only.
    train_snv = preprocess(spectra[train], 0, 1).squeeze(1)
    x_mean = train_snv.mean(dim=0)
    x_scale = train_snv.std(unbiased=False).clamp_min(1e-6)
    y_mean = y[train].mean()
    y_scale = y[train].std(unbiased=False).clamp_min(1e-6)
    train_x = preprocess(spectra[train], x_mean, x_scale).to(device)
    val_x = preprocess(spectra[val], x_mean, x_scale).to(device)
    normalized_y = ((y - y_mean) / y_scale).to(device)
    train_y, val_y = normalized_y[train], normalized_y[val]

    encoder = SpectralResNet18().to(device)
    encoder_epoch, encoder_history = fit_encoder(encoder, train_x, train_y, val_x, val_y, args)
    with torch.no_grad():
        train_features = encoder(train_x)
        val_features = encoder(val_x)
        feature_mean = train_features.mean(0)
        feature_scale = train_features.std(unbiased=False).clamp_min(1e-6)
        train_features = (train_features - feature_mean) / feature_scale
        val_features = (val_features - feature_mean) / feature_scale
    head, linear_epoch, linear_history = fit_regressor(
        train_features, train_y, val_features, val_y, args.linear_epochs
    )

    with torch.no_grad():
        test_x = preprocess(spectra[test], x_mean, x_scale).to(device)
        test_features = (encoder(test_x) - feature_mean) / feature_scale
        prediction = head(test_features).squeeze(1).cpu() * y_scale + y_mean
    actual = y[test]
    residual = prediction - actual
    metrics = {
        "RMSE": residual.square().mean().sqrt().item(),
        "MAE": residual.abs().mean().item(),
        "R2": (1 - residual.square().sum() / (actual - actual.mean()).square().sum()).item(),
        "dataset": "apple1",
        "input_shape": list(train_x.shape[1:]),
        "train": len(train),
        "validation": len(val),
        "test": len(test),
        "encoder_epoch": encoder_epoch,
        "linear_epoch": linear_epoch,
        "seed": args.seed,
    }

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    (args.out / "split.json").write_text(
        json.dumps(dict(train=train, validation=val, test=test)) + "\n", encoding="utf-8"
    )
    write_csv(args.out / "test_predictions.csv", ["row", "true_ssc", "predicted_ssc"],
              zip(test, actual.tolist(), prediction.tolist()))
    write_csv(args.out / "encoder_history.csv", ["epoch", "train_rnc", "validation_rnc"],
              encoder_history)
    write_csv(args.out / "linear_history.csv", ["epoch", "train_l1_scaled", "validation_rmse_scaled"],
              linear_history)
    torch.save({
        "encoder": encoder.cpu().state_dict(),
        "head": head.cpu().state_dict(),
        "x_mean": x_mean,
        "x_scale": x_scale,
        "y_mean": y_mean,
        "y_scale": y_scale,
        "feature_mean": feature_mean.cpu(),
        "feature_scale": feature_scale.cpu(),
        "bands": spectra.shape[1],
    }, args.out / "best.pt")
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
