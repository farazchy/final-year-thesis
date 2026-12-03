"""
pretrain.py - SimCLR Contrastive Self-Supervised Pretraining
"""
import argparse
from pathlib import Path
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
from dataset import SimCLRDataset
from model import ForgeryNet
from utils import set_seed


class NTXentLoss(nn.Module):
    def __init__(self, temperature=0.07):
        super().__init__()
        self.temperature = temperature

    def forward(self, z1, z2):
        N = z1.shape[0]
        device = z1.device
        z = torch.cat([z1, z2], dim=0)
        sim = torch.mm(z, z.T) / self.temperature
        mask = torch.eye(2 * N, dtype=torch.bool, device=device)
        sim.masked_fill_(mask, float('-inf'))
        labels = torch.cat([torch.arange(N, 2 * N, device=device),
                            torch.arange(0, N, device=device)])
        return F.cross_entropy(sim, labels)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="dataset")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--temperature", type=float, default=0.07)
    parser.add_argument("--out_dir", type=str, default="outputs")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[pretrain] Device: {device}")
    print(f"[pretrain] Epochs: {args.epochs} | Batch: {args.batch_size}")

    dataset = SimCLRDataset(args.data_dir)
    loader = DataLoader(dataset, batch_size=args.batch_size,
                        shuffle=True, num_workers=0, drop_last=True)

    model = ForgeryNet(use_projection_head=True).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=1e-5)
    criterion = NTXentLoss(temperature=args.temperature)

    losses = []
    best_loss = float('inf')

    print(f"\n{'=' * 55}\nSimCLR Contrastive Pretraining\n{'=' * 55}")

    for epoch in range(args.epochs):
        model.train()
        running = 0.0
        for view1, view2 in tqdm(loader, desc=f"Epoch {epoch + 1}/{args.epochs}", leave=False):
            view1 = view1.to(device)
            view2 = view2.to(device)
            optimizer.zero_grad()
            z1 = model(view1)
            z2 = model(view2)
            loss = criterion(z1, z2)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            running += loss.item()

        scheduler.step()
        avg = running / len(loader)
        lr = scheduler.get_last_lr()[0]
        losses.append(avg)
        print(f"Epoch {epoch + 1:3d}/{args.epochs}: loss={avg:.4f}, lr={lr:.6f}")

        if avg < best_loss:
            best_loss = avg
            torch.save(model.state_dict(), out_dir / "pretrained_encoder.pt")

    torch.save(model.state_dict(), out_dir / "pretrained_encoder_final.pt")
    print(f"\n[pretrain] Best loss: {best_loss:.4f}")
    print(f"[pretrain] Saved to {out_dir}/pretrained_encoder.pt")

    plt.figure(figsize=(9, 5))
    plt.plot(losses, color='steelblue', linewidth=2)
    plt.xlabel("Epoch");
    plt.ylabel("NT-Xent Loss")
    plt.title("SimCLR Pretraining Loss")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_dir / "pretrain_loss.png", dpi=150)
    print(f"[pretrain] Loss curve saved.")


if __name__ == "__main__":
    main()