"""
evaluate.py
-----------
Full evaluation of the trained ForgeryNet model.

Metrics:
    Classification:  Accuracy, Precision, Recall, F1, AUROC, AUPRC
    Localization:    Dice, IoU, Pixel Accuracy
    Robustness:      Gaussian noise, JPEG compression, Gaussian blur

Usage:
    python evaluate.py --data_dir dataset --model_path outputs/comparison/simclr/best_model.pt
"""

import argparse
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset import ForgeryDataset
from model import ForgeryNet
from utils import set_seed, save_prediction


# ---------------------------------------------------------------------------
# Metric helpers
# ---------------------------------------------------------------------------

def compute_dice(pred, target, eps=1e-6):
    p = (pred > 0.5).float()
    t = (target > 0.5).float()
    return ((2*(p*t).sum(dim=(1,2,3))+eps) /
            (p.sum(dim=(1,2,3))+t.sum(dim=(1,2,3))+eps)).mean().item()


def compute_iou(pred, target, eps=1e-6):
    p = (pred > 0.5).float()
    t = (target > 0.5).float()
    inter = (p*t).sum(dim=(1,2,3))
    union = p.sum(dim=(1,2,3))+t.sum(dim=(1,2,3))-inter
    return ((inter+eps)/(union+eps)).mean().item()


def compute_auroc(labels, probs):
    """Compute AUROC using trapezoidal rule."""
    thresholds = np.linspace(0, 1, 300)
    tpr_list, fpr_list = [], []
    for t in thresholds:
        p   = (probs >= t).astype(int)
        tp  = ((p==1)&(labels==1)).sum()
        fp  = ((p==1)&(labels==0)).sum()
        fn  = ((p==0)&(labels==1)).sum()
        tn  = ((p==0)&(labels==0)).sum()
        tpr_list.append(tp/(tp+fn+1e-9))
        fpr_list.append(fp/(fp+tn+1e-9))
    auroc = float(-np.trapezoid(tpr_list, fpr_list))
    return auroc, tpr_list, fpr_list


def compute_auprc(labels, probs):
    """
    Compute AUPRC (Average Precision) using trapezoidal rule.
    AUPRC is more informative than AUROC for imbalanced datasets.
    """
    thresholds = np.linspace(0, 1, 300)
    precision_list, recall_list = [], []
    for t in thresholds:
        p  = (probs >= t).astype(int)
        tp = ((p==1)&(labels==1)).sum()
        fp = ((p==1)&(labels==0)).sum()
        fn = ((p==0)&(labels==1)).sum()
        precision_list.append(tp/(tp+fp+1e-9))
        recall_list.append(tp/(tp+fn+1e-9))
    # Sort by recall for proper integration
    recall_arr    = np.array(recall_list)
    precision_arr = np.array(precision_list)
    sorted_idx    = np.argsort(recall_arr)
    recall_sorted    = recall_arr[sorted_idx]
    precision_sorted = precision_arr[sorted_idx]
    auprc = float(np.trapezoid(precision_sorted, recall_sorted))
    return auprc, precision_list, recall_list


def add_gaussian_noise(images, std):
    return torch.clamp(images + torch.randn_like(images)*std, 0.0, 1.0)


def add_gaussian_blur(images, sigma=2.0):
    ks = 5
    x = torch.arange(ks, dtype=torch.float32) - ks//2
    g = torch.exp(-x**2/(2*sigma**2))
    g = g/g.sum()
    kernel = g.outer(g).unsqueeze(0).unsqueeze(0).to(images.device)
    return F.conv2d(images, kernel, padding=ks//2)


def simulate_jpeg(images, quality=50):
    result = []
    for img_t in images:
        img_np = (img_t.squeeze(0).cpu().numpy()*255).astype(np.uint8)
        _, buf  = cv2.imencode('.jpg', img_np, [cv2.IMWRITE_JPEG_QUALITY, quality])
        img_dec = cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE).astype(np.float32)/255.0
        result.append(torch.tensor(img_dec).unsqueeze(0))
    return torch.stack(result).to(images.device)


# ---------------------------------------------------------------------------
# Core evaluation loop
# ---------------------------------------------------------------------------

def run_evaluation(model, loader, device, distortion_fn=None, name="Clean"):
    model.eval()
    all_labels, all_probs, all_preds = [], [], []
    dice_vals, iou_vals = [], []
    sample_imgs, sample_pred_masks, sample_true_masks, sample_lbls = [], [], [], []

    with torch.no_grad():
        for batch in tqdm(loader, desc=f"  [{name}]", leave=False):
            images = batch["image"].to(device)
            labels = batch["label"].to(device)
            masks  = batch["mask"].to(device)

            if distortion_fn:
                images = distortion_fn(images)

            cls_logits, mask_logits = model(images)
            probs      = torch.softmax(cls_logits, dim=1)[:, 1]
            preds      = cls_logits.argmax(dim=1)
            prob_masks = torch.sigmoid(mask_logits)

            all_labels.extend(labels.cpu().numpy().tolist())
            all_probs.extend(probs.cpu().numpy().tolist())
            all_preds.extend(preds.cpu().numpy().tolist())
            dice_vals.append(compute_dice(prob_masks, masks))
            iou_vals.append(compute_iou(prob_masks, masks))

            if len(sample_imgs) < 6:
                for i in range(min(images.size(0), 6-len(sample_imgs))):
                    sample_imgs.append(images[i].cpu())
                    sample_pred_masks.append(prob_masks[i].cpu())
                    sample_true_masks.append(masks[i].cpu())
                    sample_lbls.append((labels[i].item(), preds[i].item()))

    labels_arr = np.array(all_labels)
    probs_arr  = np.array(all_probs)
    preds_arr  = np.array(all_preds)

    acc  = (preds_arr == labels_arr).mean()
    tp   = int(((preds_arr==1)&(labels_arr==1)).sum())
    fp   = int(((preds_arr==1)&(labels_arr==0)).sum())
    fn   = int(((preds_arr==0)&(labels_arr==1)).sum())
    tn   = int(((preds_arr==0)&(labels_arr==0)).sum())
    prec = tp/(tp+fp+1e-9)
    rec  = tp/(tp+fn+1e-9)
    f1   = 2*prec*rec/(prec+rec+1e-9)

    auroc, tpr_list, fpr_list = compute_auroc(labels_arr, probs_arr)
    auprc, prec_list, rec_list = compute_auprc(labels_arr, probs_arr)

    return {
        "accuracy": float(acc), "precision": float(prec),
        "recall": float(rec), "f1": float(f1),
        "auroc": auroc, "auprc": auprc,
        "dice": float(np.mean(dice_vals)),
        "iou":  float(np.mean(iou_vals)),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "tpr_list": tpr_list, "fpr_list": fpr_list,
        "prec_list": prec_list, "rec_list": rec_list,
        "samples": (sample_imgs, sample_pred_masks, sample_true_masks, sample_lbls)
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir",   type=str, default="dataset")
    parser.add_argument("--model_path", type=str, default="outputs/comparison/simclr/best_model.pt")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--out_dir",    type=str, default="outputs/evaluation")
    parser.add_argument("--seed",       type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[evaluate] Device: {device}")
    print(f"[evaluate] Model: {args.model_path}")

    model = ForgeryNet(use_projection_head=False).to(device)
    model.load_state_dict(torch.load(args.model_path, map_location=device))
    model.eval()

    dataset = ForgeryDataset(args.data_dir, augment=False, split="all", seed=args.seed)
    loader  = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)

    # ---- Clean evaluation ----
    print("\n[evaluate] Clean evaluation...")
    res = run_evaluation(model, loader, device, name="Clean")

    # ---- Robustness ----
    print("[evaluate] Robustness evaluation...")
    distortions = {
        "Gaussian Noise std=0.05":  lambda x: add_gaussian_noise(x, 0.05),
        "Gaussian Noise std=0.10":  lambda x: add_gaussian_noise(x, 0.10),
        "JPEG Q=75":              lambda x: simulate_jpeg(x, 75),
        "JPEG Q=50":              lambda x: simulate_jpeg(x, 50),
        "Gaussian Blur std=1.5":    lambda x: add_gaussian_blur(x, 1.5),
        "Gaussian Blur std=2.5":    lambda x: add_gaussian_blur(x, 2.5),
    }
    rob = {}
    for name, fn in distortions.items():
        rob[name] = run_evaluation(model, loader, device, distortion_fn=fn, name=name)

    # ---- Save text report ----
    with open(out_dir / "evaluation_report.txt", "w", encoding="utf-8") as f:
        f.write("="*65 + "\n")
        f.write("ForgeryNet — Full Evaluation Report\n")
        f.write("="*65 + "\n\n")
        f.write("CLEAN PERFORMANCE\n" + "-"*40 + "\n")
        for k in ["accuracy","precision","recall","f1","auroc","auprc","dice","iou"]:
            f.write(f"  {k.upper():<12}: {res[k]:.4f}\n")
        f.write(f"\nConfusion Matrix:\n")
        f.write(f"  TP={res['tp']}  FP={res['fp']}\n")
        f.write(f"  FN={res['fn']}  TN={res['tn']}\n\n")
        f.write("ROBUSTNESS RESULTS\n" + "-"*40 + "\n")
        f.write(f"{'Distortion':<25} {'Acc':>7} {'F1':>7} {'AUROC':>7} {'Dice':>7} {'IoU':>7}\n")
        f.write("-"*60 + "\n")
        for name, r in rob.items():
            f.write(f"{name:<25} {r['accuracy']:>7.4f} {r['f1']:>7.4f} "
                    f"{r['auroc']:>7.4f} {r['dice']:>7.4f} {r['iou']:>7.4f}\n")

    print(f"\n[evaluate] Report: {out_dir}/evaluation_report.txt")

    # ---- Confusion matrix ----
    cm = np.array([[res['tn'], res['fp']], [res['fn'], res['tp']]])
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, cmap=plt.cm.Blues)
    fig.colorbar(im)
    ax.set_xticks([0,1]); ax.set_yticks([0,1])
    ax.set_xticklabels(['Pred Real','Pred Fake'], fontsize=11)
    ax.set_yticklabels(['True Real','True Fake'], fontsize=11)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i,j]), ha='center', va='center',
                    fontsize=18, color='white' if cm[i,j]>cm.max()/2 else 'black')
    ax.set_title(f"Confusion Matrix  (Accuracy: {res['accuracy']:.3f})", fontsize=13)
    plt.tight_layout()
    plt.savefig(out_dir/"confusion_matrix.png", dpi=150)
    plt.close()

    # ---- ROC + PRC curves ----
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    axes[0].plot(res['fpr_list'], res['tpr_list'], 'b-', lw=2,
                 label=f"ROC (AUROC={res['auroc']:.3f})")
    axes[0].plot([0,1],[0,1],'k--', lw=1, label="Random")
    axes[0].set_xlabel("False Positive Rate", fontsize=11)
    axes[0].set_ylabel("True Positive Rate", fontsize=11)
    axes[0].set_title("ROC Curve", fontsize=13)
    axes[0].legend(); axes[0].grid(True, alpha=0.3)

    axes[1].plot(res['rec_list'], res['prec_list'], 'r-', lw=2,
                 label=f"PR (AUPRC={res['auprc']:.3f})")
    axes[1].set_xlabel("Recall", fontsize=11)
    axes[1].set_ylabel("Precision", fontsize=11)
    axes[1].set_title("Precision-Recall Curve", fontsize=13)
    axes[1].legend(); axes[1].grid(True, alpha=0.3)

    plt.suptitle("ForgeryNet — Classification Performance Curves", fontsize=14)
    plt.tight_layout()
    plt.savefig(out_dir/"roc_prc_curves.png", dpi=150)
    plt.close()

    # ---- Metrics summary ----
    metrics = {
        "Accuracy": res['accuracy'], "Precision": res['precision'],
        "Recall": res['recall'], "F1-Score": res['f1'],
        "AUROC": res['auroc'], "AUPRC": res['auprc'],
        "Dice": res['dice'], "IoU": res['iou']
    }
    colors = ['#2196F3','#4CAF50','#FF9800','#9C27B0',
              '#F44336','#E91E63','#00BCD4','#795548']
    fig, ax = plt.subplots(figsize=(12, 6))
    bars = ax.bar(metrics.keys(), metrics.values(), color=colors,
                  edgecolor='white', linewidth=1.2)
    for bar in bars:
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.01,
                f'{bar.get_height():.3f}', ha='center', va='bottom',
                fontsize=11, fontweight='bold')
    ax.set_ylim([0, 1.15])
    ax.set_title("ForgeryNet — Evaluation Metrics (Clean Data)", fontsize=14)
    ax.set_ylabel("Score", fontsize=12)
    ax.grid(True, axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_dir/"metrics_summary.png", dpi=150)
    plt.close()

    # ---- Robustness chart ----
    rob_names = list(rob.keys())
    x = np.arange(len(rob_names))
    w = 0.2
    fig, ax = plt.subplots(figsize=(14, 6))
    ax.bar(x-w*1.5, [rob[n]['accuracy'] for n in rob_names], w, label='Accuracy', color='#2196F3')
    ax.bar(x-w*0.5, [rob[n]['f1']       for n in rob_names], w, label='F1-Score', color='#4CAF50')
    ax.bar(x+w*0.5, [rob[n]['auroc']    for n in rob_names], w, label='AUROC',    color='#FF9800')
    ax.bar(x+w*1.5, [rob[n]['dice']     for n in rob_names], w, label='Dice',     color='#9C27B0')
    ax.axhline(res['accuracy'], color='#2196F3', ls='--', alpha=0.4, lw=1)
    ax.axhline(res['auroc'],    color='#FF9800', ls='--', alpha=0.4, lw=1)
    ax.set_xticks(x)
    ax.set_xticklabels(rob_names, fontsize=9, rotation=15, ha='right')
    ax.set_ylim([0, 1.15])
    ax.set_title("Robustness Under Various Distortions", fontsize=14)
    ax.set_ylabel("Score", fontsize=12)
    ax.legend(fontsize=11)
    ax.grid(True, axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_dir/"robustness_results.png", dpi=150)
    plt.close()

    # ---- Sample predictions ----
    imgs, pmasks, tmasks, lbls = res['samples']
    n = min(len(imgs), 6)
    if n > 0:
        fig, axes = plt.subplots(n, 3, figsize=(10, 3.5*n))
        if n == 1: axes = [axes]
        for col, title in enumerate(["Input X-Ray","Predicted Mask","Ground Truth Mask"]):
            axes[0][col].set_title(title, fontsize=12, fontweight='bold')
        for row in range(n):
            tl, pl = lbls[row]
            ok = "Correct" if tl==pl else "Wrong"
            lstr = f"True:{'Fake' if tl else 'Real'} Pred:{'Fake' if pl else 'Real'} ({ok})"
            axes[row][0].imshow(imgs[row].squeeze(0).numpy(), cmap='gray')
            axes[row][0].set_ylabel(lstr, fontsize=8, rotation=0, labelpad=130, va='center')
            axes[row][0].axis('off')
            axes[row][1].imshow(pmasks[row].squeeze(0).numpy(), cmap='hot', vmin=0, vmax=1)
            axes[row][1].axis('off')
            axes[row][2].imshow(tmasks[row].squeeze(0).numpy(), cmap='hot', vmin=0, vmax=1)
            axes[row][2].axis('off')
        plt.tight_layout()
        plt.savefig(out_dir/"prediction_grid.png", dpi=150, bbox_inches='tight')
        plt.close()

    # ---- Final summary ----
    print("\n" + "="*65)
    print("EVALUATION COMPLETE")
    print("="*65)
    print(f"  Accuracy:  {res['accuracy']:.4f}")
    print(f"  Precision: {res['precision']:.4f}")
    print(f"  Recall:    {res['recall']:.4f}")
    print(f"  F1-Score:  {res['f1']:.4f}")
    print(f"  AUROC:     {res['auroc']:.4f}")
    print(f"  AUPRC:     {res['auprc']:.4f}")
    print(f"  Dice:      {res['dice']:.4f}")
    print(f"  IoU:       {res['iou']:.4f}")
    print(f"\n  All outputs saved to: {out_dir}/")


if __name__ == "__main__":
    main()