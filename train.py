#!/usr/bin/env python3
"""
train.py — Starter training script for GraphBench weather forecasting.

Architecture: Simple GCN baseline (Message Passing Neural Network)
Target: 12-hour Δtemperature at 13 pressure levels (node-level regression)
Metric: RMSE on test set (lower is better)

Usage:
    python train.py
    python train.py --epochs 50 --lr 1e-3 --batch_size 8 --hidden 256
    python train.py --device cuda:0
"""

import argparse
import math
import os
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GCNConv, global_mean_pool

from weather_dataset import WeatherGraphDataset


# ── Model ─────────────────────────────────────────────────────────────────── #

class WeatherGNN(nn.Module):
    """
    Simple GNN baseline: linear encoder → stacked GCN layers → MLP decoder.

    Input:  x [N, 69]   — normalised node features
    Output: y [N, 13]   — predicted 12h Δtemperature at 13 pressure levels
    """

    def __init__(self, in_channels: int = 69, hidden: int = 128, out_channels: int = 13,
                 num_layers: int = 4, dropout: float = 0.1):
        super().__init__()

        # Encoder: project raw features into hidden space
        self.encoder = nn.Sequential(
            nn.Linear(in_channels, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
        )

        # Message passing layers
        self.convs = nn.ModuleList([
            GCNConv(hidden, hidden) for _ in range(num_layers)
        ])
        self.norms = nn.ModuleList([
            nn.LayerNorm(hidden) for _ in range(num_layers)
        ])

        self.dropout = nn.Dropout(dropout)

        # Decoder: hidden → prediction
        self.decoder = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, out_channels),
        )

    def forward(self, data):
        x, edge_index = data.x, data.edge_index
        x = self.encoder(x)
        for conv, norm in zip(self.convs, self.norms):
            x = x + self.dropout(F.gelu(norm(conv(x, edge_index))))  # residual
        return self.decoder(x)


# ── Training utilities ────────────────────────────────────────────────────── #

def rmse(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return torch.sqrt(F.mse_loss(pred, target))


def train_epoch(model, loader, optimizer, device, scaler=None):
    model.train()
    total_loss = 0.0
    for batch in loader:
        batch = batch.to(device)
        optimizer.zero_grad()
        if scaler is not None:
            with torch.cuda.amp.autocast():
                pred = model(batch)
                loss = F.mse_loss(pred, batch.y)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            pred = model(batch)
            loss = F.mse_loss(pred, batch.y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        total_loss += loss.item()
    return total_loss / len(loader)


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    all_pred, all_true = [], []
    for batch in loader:
        batch = batch.to(device)
        pred = model(batch)
        all_pred.append(pred.cpu())
        all_true.append(batch.y.cpu())
    pred  = torch.cat(all_pred, dim=0)
    true  = torch.cat(all_true, dim=0)
    return rmse(pred, true).item()


# ── Main ──────────────────────────────────────────────────────────────────── #

def main():
    parser = argparse.ArgumentParser(description="GraphBench weather GNN starter")
    parser.add_argument("--data_dir",    default="data/processed")
    parser.add_argument("--out_dir",     default="checkpoints")
    parser.add_argument("--device",      default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--epochs",      type=int,   default=30)
    parser.add_argument("--batch_size",  type=int,   default=4)
    parser.add_argument("--lr",          type=float, default=3e-4)
    parser.add_argument("--hidden",      type=int,   default=128)
    parser.add_argument("--num_layers",  type=int,   default=4)
    parser.add_argument("--dropout",     type=float, default=0.1)
    parser.add_argument("--num_workers", type=int,   default=2)
    parser.add_argument("--amp",         action="store_true", help="Use mixed precision (CUDA only)")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device(args.device)
    print(f"Device : {device}")

    # ── Data ──────────────────────────────────────────────────────────────── #
    print("Loading datasets...")
    train_ds = WeatherGraphDataset(f"{args.data_dir}/train.pt")
    val_ds   = WeatherGraphDataset(f"{args.data_dir}/val.pt")
    test_ds  = WeatherGraphDataset(f"{args.data_dir}/test.pt")
    print(f"  train: {train_ds}")
    print(f"  val  : {val_ds}")
    print(f"  test : {test_ds}")

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=args.batch_size, shuffle=False,
                              num_workers=args.num_workers, pin_memory=True)
    test_loader  = DataLoader(test_ds,  batch_size=args.batch_size, shuffle=False,
                              num_workers=args.num_workers, pin_memory=True)

    # ── Model ─────────────────────────────────────────────────────────────── #
    model = WeatherGNN(
        in_channels=train_ds.num_node_features,
        hidden=args.hidden,
        out_channels=train_ds.num_targets,
        num_layers=args.num_layers,
        dropout=args.dropout,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nModel: {model.__class__.__name__}  ({n_params:,} parameters)")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.cuda.amp.GradScaler() if (args.amp and device.type == "cuda") else None

    # ── Training loop ─────────────────────────────────────────────────────── #
    print(f"\nTraining for {args.epochs} epochs...\n")
    best_val_rmse = math.inf
    best_ckpt = os.path.join(args.out_dir, "best_model.pt")

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        train_loss = train_epoch(model, train_loader, optimizer, device, scaler)
        val_rmse   = evaluate(model, val_loader, device)
        scheduler.step()
        elapsed = time.time() - t0

        improved = val_rmse < best_val_rmse
        if improved:
            best_val_rmse = val_rmse
            torch.save({"epoch": epoch, "state_dict": model.state_dict(),
                        "val_rmse": val_rmse, "args": vars(args)}, best_ckpt)

        print(
            f"Epoch {epoch:3d}/{args.epochs} | "
            f"train_loss={train_loss:.6f} | "
            f"val_rmse={val_rmse:.4f} K"
            f"{'  ← best' if improved else ''}"
            f"  ({elapsed:.1f}s)"
        )

    # ── Final evaluation on test set ──────────────────────────────────────── #
    print(f"\nLoading best checkpoint (val_rmse={best_val_rmse:.4f} K)...")
    ckpt = torch.load(best_ckpt, map_location=device)
    model.load_state_dict(ckpt["state_dict"])
    test_rmse = evaluate(model, test_loader, device)
    print(f"\nTest RMSE: {test_rmse:.4f} K  (leaderboard metric)")

    # Per-level RMSE breakdown
    model.eval()
    all_pred, all_true = [], []
    with torch.no_grad():
        for batch in test_loader:
            batch = batch.to(device)
            all_pred.append(model(batch).cpu())
            all_true.append(batch.y.cpu())
    pred = torch.cat(all_pred, dim=0)
    true = torch.cat(all_true, dim=0)

    levels = WeatherGraphDataset.PRESSURE_LEVELS
    print("\nPer-pressure-level RMSE:")
    for i, lev in enumerate(levels):
        lev_rmse = torch.sqrt(F.mse_loss(pred[:, i], true[:, i])).item()
        print(f"  {lev:4d} hPa : {lev_rmse:.4f} K")


if __name__ == "__main__":
    main()
