"""
train.py
--------
Upgraded supervised fine-tuning with these improvements:
  1. Combined Dice + BCE loss    → better segmentation
  2. Encoder freezing            → stable early training
  3. Noise augmentation          → better robustness
  4. Threshold optimization      → finds best decision threshold
  5. Balanced loss weighting     → cls vs seg balance

Usage:
    python train.py --data_dir dataset --pretrained outputs/pretrained_encoder.pt
    python train.py --data_dir dataset --out_dir outputs/baseline
"""

import argparse
import json
import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset import ForgeryDataset
from model import ForgeryNet
from utils import set_seed, print_epoch, save_prediction


# ---------------------------------------------------------------------------
# Dice + BCE combined loss
# ---------------------------------------------------------------------------

class DiceBCELoss(nn.Module):
    """
    Combined Dice + BCE loss for better forgery region segmentation.
    BCE catches per-pixel errors. Dice catches region-level overlap.
    Using both gives more robust localization training.
    """
    def __init__(self):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss()

    def forward(self, logits, targets):
        bce_loss = self.bce(logits, targets)

        probs  = torch.sigmoid(logits)
        smooth = 1e-6
        p_flat = probs.view(probs.size(0), -1)
        t_flat = targets.view(targets.size(0), -1)
        inter  = (p_flat * t_flat).sum(dim=1)
        dice   = 1.0 - (2.0 * inter + smooth) / (
            p_flat.sum(dim=1) + t_flat.sum(dim=1) + smooth)
        return 0.5 * bce_loss + 0.5 * dice.mean()


# ---------------------------------------------------------------------------
# In-batch noise augmentation
# ---------------------------------------------------------------------------

def noise_augment(images, p=0.3):
    """Randomly apply noise/brightness/contrast to training images."""
    out = images.clone()
    for i in range(out.size(0)):
        r = random.random()
        if r < p / 3:
            out[i] = torch.clamp(out[i] + torch.randn_like(out[i]) * random.uniform(0.01, 0.04), 0, 1)
        elif r < 2 * p / 3:
            out[i] = torch.clamp(out[i] * random.uniform(0.85, 1.15), 0, 1)
        elif r < p:
            m = out[i].mean()
            out[i] = torch.clamp((out[i] - m) * random.uniform(0.85, 1.15) + m, 0, 1)
    return out


# ---------------------------------------------------------------------------
# Threshold optimization
# ---------------------------------------------------------------------------

def find_best_threshold(probs, labels):
    """Find threshold that maximizes F1 on validation set."""
    best_t, best_f1 = 0.5, 0.0
    for t in np.arange(0.1, 0.91, 0.05):
        p  = (probs >= t).astype(int)
        tp = ((p == 1) & (labels == 1)).sum()
        fp = ((p == 1) & (labels == 0)).sum()
        fn = ((p == 0) & (labels == 1)).sum()
        pr = tp / (tp + fp + 1e-9)
        rc = tp / (tp + fn + 1e-9)
        f1 = 2 * pr * rc / (pr + rc + 1e-9)
        if f1 > best_f1:
            best_f1, best_t = f1, float(t)
    return best_t


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def dice_score(pred, target, eps=1e-6):
    p = (pred > 0.5).float(); t = (target > 0.5).float()
    i = (p * t).sum(dim=(1, 2, 3))
    u = p.sum(dim=(1, 2, 3)) + t.sum(dim=(1, 2, 3))
    return ((2 * i + eps) / (u + eps)).mean().item()


def iou_score(pred, target, eps=1e-6):
    p = (pred > 0.5).float(); t = (target > 0.5).float()
    i = (p * t).sum(dim=(1, 2, 3))
    u = p.sum(dim=(1, 2, 3)) + t.sum(dim=(1, 2, 3)) - i
    return ((i + eps) / (u + eps)).mean().item()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir",      type=str,   default="dataset")
    parser.add_argument("--pretrained",    type=str,   default=None)
    parser.add_argument("--epochs",        type=int,   default=20)
    parser.add_argument("--batch_size",    type=int,   default=8)
    parser.add_argument("--lr",            type=float, default=1e-4)
    parser.add_argument("--seg_weight",    type=float, default=0.5,
                        help="Segmentation loss weight (0.3–1.0)")
    parser.add_argument("--freeze_epochs", type=int,   default=3,
                        help="Freeze encoder for first N epochs")
    parser.add_argument("--noise_p",       type=float, default=0.3,
                        help="Noise augmentation probability")
    parser.add_argument("--out_dir",       type=str,   default="outputs")
    parser.add_argument("--seed",          type=int,   default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "predictions").mkdir(exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[train] Device:          {device}")
    print(f"[train] Seg loss weight: {args.seg_weight}")
    print(f"[train] Freeze epochs:   {args.freeze_epochs}")
    print(f"[train] Noise aug prob:  {args.noise_p}")

    train_ds = ForgeryDataset(args.data_dir, augment=True,  split="train", val_ratio=0.2, seed=args.seed)
    val_ds   = ForgeryDataset(args.data_dir, augment=False, split="val",   val_ratio=0.2, seed=args.seed)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,  num_workers=0)
    val_loader   = DataLoader(val_ds,   batch_size=args.batch_size, shuffle=False, num_workers=0)
    print(f"[train] Train: {len(train_ds)} | Val: {len(val_ds)}")

    model = ForgeryNet(use_projection_head=False).to(device)
    mode  = "Baseline"
    if args.pretrained and Path(args.pretrained).exists():
        model.load_pretrained_encoder(args.pretrained, device)
        mode = "SimCLR Pretrained"
    print(f"[train] Mode: {mode}")

    ce_loss   = nn.CrossEntropyLoss()
    dice_bce  = DiceBCELoss()

    enc_params = (list(model.stem.parameters()) + list(model.layer1.parameters()) +
                  list(model.layer2.parameters()) + list(model.layer3.parameters()) +
                  list(model.layer4.parameters()))
    hd_params  = list(model.classifier.parameters()) + list(model.decoder.parameters())

    def freeze_encoder(freeze):
        for p in enc_params:
            p.requires_grad = not freeze

    freeze_encoder(True)
    print(f"[train] Encoder FROZEN for first {args.freeze_epochs} epochs")

    optimizer = torch.optim.Adam([
        {"params": enc_params, "lr": args.lr * 0.1},
        {"params": hd_params,  "lr": args.lr}
    ], weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=3, verbose=True)

    history   = {"train_loss": [], "val_loss": [], "val_acc": [], "val_dice": [], "val_iou": []}
    best_loss = float('inf')
    last_probs, last_labels = [], []

    print(f"\n{'='*60}\nTraining: {mode}\n{'='*60}")

    for epoch in range(args.epochs):

        if epoch == args.freeze_epochs:
            freeze_encoder(False)
            print(f"\n[train] Epoch {epoch+1}: Encoder UNFROZEN")

        # Train
        model.train()
        run_loss = 0.0
        for batch in tqdm(train_loader, desc=f"Train {epoch+1}/{args.epochs}"):
            imgs   = noise_augment(batch["image"].to(device), p=args.noise_p)
            labels = batch["label"].to(device)
            masks  = batch["mask"].to(device)
            optimizer.zero_grad()
            cls_l, mask_l = model(imgs)
            loss = ce_loss(cls_l, labels) + args.seg_weight * dice_bce(mask_l, masks)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            run_loss += loss.item()
        avg_train = run_loss / len(train_loader)

        # Validate
        model.eval()
        val_loss_sum = 0.0; correct = total = 0
        dv, iv, probs_ep, labels_ep = [], [], [], []
        with torch.no_grad():
            for bi, batch in enumerate(tqdm(val_loader, desc=f"Val   {epoch+1}/{args.epochs}")):
                imgs   = batch["image"].to(device)
                labels = batch["label"].to(device)
                masks  = batch["mask"].to(device)
                cls_l, mask_l = model(imgs)
                loss = ce_loss(cls_l, labels) + args.seg_weight * dice_bce(mask_l, masks)
                val_loss_sum += loss.item()
                probs = torch.softmax(cls_l, dim=1)[:, 1]
                preds = cls_l.argmax(dim=1)
                correct += (preds == labels).sum().item(); total += labels.size(0)
                probs_ep.extend(probs.cpu().numpy().tolist())
                labels_ep.extend(labels.cpu().numpy().tolist())
                pm = torch.sigmoid(mask_l)
                dv.append(dice_score(pm, masks)); iv.append(iou_score(pm, masks))
                if bi == 0 and epoch == args.epochs - 1:
                    for i in range(min(4, imgs.size(0))):
                        save_prediction(imgs[i], pm[i], masks[i],
                                        str(out_dir/"predictions"/f"pred_{i}.png"),
                                        labels[i].item(), preds[i].item())

        avg_val  = val_loss_sum / len(val_loader)
        val_acc  = correct / total
        val_dice = float(np.mean(dv))
        val_iou  = float(np.mean(iv))
        last_probs, last_labels = probs_ep, labels_ep

        history["train_loss"].append(avg_train); history["val_loss"].append(avg_val)
        history["val_acc"].append(val_acc); history["val_dice"].append(val_dice)
        history["val_iou"].append(val_iou)
        scheduler.step(avg_val)
        print_epoch(epoch + 1, avg_train, avg_val, val_acc, val_dice, val_iou)

        if avg_val < best_loss:
            best_loss = avg_val
            torch.save(model.state_dict(), out_dir / "best_model.pt")

    # Threshold optimization
    print("\n[train] Finding optimal classification threshold...")
    best_thresh = find_best_threshold(np.array(last_probs), np.array(last_labels))
    print(f"[train] Optimal threshold: {best_thresh:.2f}  (default was 0.50)")

    torch.save(model.state_dict(), out_dir / "final_model.pt")
    with open(out_dir / "history.json", "w") as f:
        json.dump({**history, "best_threshold": best_thresh}, f, indent=2)
    with open(out_dir / "best_threshold.txt", "w") as f:
        f.write(str(best_thresh))

    print(f"\n[train] Best val loss:  {best_loss:.4f}")
    print(f"[train] Best threshold: {best_thresh:.2f}")
    print(f"[train] Saved to:       {out_dir}/")

    # Plot
    ep = range(1, args.epochs + 1)
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(f"ForgeryNet Training Curves — {mode}", fontsize=14)
    axes[0,0].plot(ep, history["train_loss"], 'b-o', ms=4, label="Train")
    axes[0,0].plot(ep, history["val_loss"],   'r-o', ms=4, label="Val")
    axes[0,0].axvline(x=args.freeze_epochs, color='gray', ls='--', alpha=0.7, label="Encoder unfrozen")
    axes[0,0].set_title("Loss"); axes[0,0].legend(); axes[0,0].grid(True, alpha=0.3)
    axes[0,1].plot(ep, history["val_acc"],  'g-o', ms=4)
    axes[0,1].set_title("Val Accuracy");  axes[0,1].set_ylim([0,1]); axes[0,1].grid(True, alpha=0.3)
    axes[1,0].plot(ep, history["val_dice"], 'm-o', ms=4)
    axes[1,0].set_title("Val Dice");      axes[1,0].set_ylim([0,1]); axes[1,0].grid(True, alpha=0.3)
    axes[1,1].plot(ep, history["val_iou"], 'c-o', ms=4)
    axes[1,1].set_title("Val IoU");       axes[1,1].set_ylim([0,1]); axes[1,1].grid(True, alpha=0.3)
    for ax in axes.flat: ax.set_xlabel("Epoch")
    plt.tight_layout()
    plt.savefig(out_dir / "training_curves.png", dpi=150)
    print(f"[train] Curves saved.")


if __name__ == "__main__":
    main()
