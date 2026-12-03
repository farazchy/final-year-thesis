"""
evaluate_only.py
----------------
Runs final evaluation on already-trained models.
Use this after compare.py has trained all 3 models.
No retraining — just loads saved weights and evaluates.
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

from dataset import ForgeryDataset
from model import ForgeryNet
from simple_cnn import SimpleCNN


def dice_score(pred, target, eps=1e-6):
    p = (pred > 0.5).float(); t = (target > 0.5).float()
    return ((2*(p*t).sum(dim=(1,2,3))+eps)/(p.sum(dim=(1,2,3))+t.sum(dim=(1,2,3))+eps)).mean().item()

def iou_score(pred, target, eps=1e-6):
    p = (pred > 0.5).float(); t = (target > 0.5).float()
    inter = (p*t).sum(dim=(1,2,3)); union = p.sum(dim=(1,2,3))+t.sum(dim=(1,2,3))-inter
    return ((inter+eps)/(union+eps)).mean().item()

def compute_auroc(labels, probs):
    thresholds = np.linspace(0, 1, 200)
    tpr_list, fpr_list = [], []
    for t in thresholds:
        p = (probs >= t).astype(int)
        tp=((p==1)&(labels==1)).sum(); fp=((p==1)&(labels==0)).sum()
        fn=((p==0)&(labels==1)).sum(); tn=((p==0)&(labels==0)).sum()
        tpr_list.append(tp/(tp+fn+1e-9)); fpr_list.append(fp/(fp+tn+1e-9))
    return float(-np.trapezoid(tpr_list, fpr_list))

def compute_auprc(labels, probs):
    thresholds = np.linspace(0, 1, 200)
    prec_list, rec_list = [], []
    for t in thresholds:
        p = (probs >= t).astype(int)
        tp=((p==1)&(labels==1)).sum(); fp=((p==1)&(labels==0)).sum(); fn=((p==0)&(labels==1)).sum()
        prec_list.append(tp/(tp+fp+1e-9)); rec_list.append(tp/(tp+fn+1e-9))
    idx = np.argsort(np.array(rec_list))
    return float(np.trapezoid(np.array(prec_list)[idx], np.array(rec_list)[idx]))

def eval_model(model, path, loader, device):
    model.load_state_dict(torch.load(path, map_location=device, weights_only=False))
    model.eval()
    al, ap, ad, dv, iv = [], [], [], [], []
    with torch.no_grad():
        for batch in loader:
            imgs=batch["image"].to(device); labels=batch["label"].to(device); masks=batch["mask"].to(device)
            cl, ml = model(imgs)
            pr = torch.softmax(cl, dim=1)[:, 1]
            pd = cl.argmax(dim=1)
            pm = torch.sigmoid(ml)
            al.extend(labels.cpu().numpy().tolist())
            ap.extend(pr.cpu().numpy().tolist())
            ad.extend(pd.cpu().numpy().tolist())
            dv.append(dice_score(pm, masks))
            iv.append(iou_score(pm, masks))

    la=np.array(al); pr=np.array(ap); pd=np.array(ad)
    acc  = float((pd==la).mean())
    tp   = int(((pd==1)&(la==1)).sum())
    fp   = int(((pd==1)&(la==0)).sum())
    fn   = int(((pd==0)&(la==1)).sum())
    prec = tp/(tp+fp+1e-9)
    rec  = tp/(tp+fn+1e-9)
    f1   = 2*prec*rec/(prec+rec+1e-9)
    return {
        "accuracy":  acc,
        "precision": float(prec),
        "recall":    float(rec),
        "f1":        float(f1),
        "auroc":     compute_auroc(la, pr),
        "auprc":     compute_auprc(la, pr),
        "dice":      float(np.mean(dv)),
        "iou":       float(np.mean(iv)),
    }


def main():
    device   = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir  = Path("outputs/comparison")
    data_dir = "dataset"

    print("Device: " + str(device))
    print("Loading dataset for evaluation...")

    dataset = ForgeryDataset(data_dir, augment=False, split="all", seed=42)
    loader  = DataLoader(dataset, batch_size=8, shuffle=False, num_workers=0)
    print("Total evaluation samples: " + str(len(dataset)))

    models_to_eval = [
        ("SimpleCNN",                SimpleCNN().to(device),                            str(out_dir/"simple_cnn/best_model.pt")),
        ("ForgeryNet (no SSL)",      ForgeryNet(use_projection_head=False).to(device),  str(out_dir/"forgerynet_no_ssl/best_model.pt")),
        ("ForgeryNet+SimCLR (Ours)", ForgeryNet(use_projection_head=False).to(device),  str(out_dir/"forgerynet_simclr/best_model.pt")),
    ]

    results = {}
    for name, model, path in models_to_eval:
        if not Path(path).exists():
            print("SKIPPING " + name + " — model not found: " + path)
            continue
        print("\nEvaluating: " + name + " ...")
        results[name] = eval_model(model, path, loader, device)
        r = results[name]
        print("  Accuracy:  {:.4f}".format(r["accuracy"]))
        print("  F1-Score:  {:.4f}".format(r["f1"]))
        print("  AUROC:     {:.4f}".format(r["auroc"]))
        print("  AUPRC:     {:.4f}".format(r["auprc"]))
        print("  Dice:      {:.4f}".format(r["dice"]))
        print("  IoU:       {:.4f}".format(r["iou"]))

    if len(results) < 2:
        print("Not enough models found. Check outputs/comparison/ folder.")
        return

    # Print comparison table
    metrics  = ["accuracy","precision","recall","f1","auroc","auprc","dice","iou"]
    mnames   = ["Accuracy","Precision","Recall","F1-Score","AUROC","AUPRC","Dice","IoU"]
    names    = list(results.keys())

    print("\n" + "="*70)
    print("FINAL 3-WAY COMPARISON TABLE")
    print("="*70)
    header = "{:<12}".format("Metric")
    for n in names:
        header += " {:>18}".format(n[:18])
    print(header)
    print("-"*70)

    lines = []
    for m, nm in zip(metrics, mnames):
        vals = [results[n][m] for n in names]
        best = max(vals)
        row  = "{:<12}".format(nm)
        for v in vals:
            mark = "*" if v == best else " "
            row += " {:>17.4f}{}".format(v, mark)
        print(row)
        lines.append(row)

    # Save table
    with open(out_dir/"comparison_table.txt", "w", encoding="utf-8") as f:
        f.write("="*70+"\n")
        f.write("3-WAY MODEL COMPARISON\n")
        f.write("AI-Generated Medical Image Forgery Detection\n")
        f.write("="*70+"\n\n")
        f.write(header+"\n"+"-"*70+"\n")
        for line in lines:
            f.write(line+"\n")
        f.write("\n* = best result for that metric\n\n")
        if len(names) == 3:
            rA = results[names[0]]
            rB = results[names[1]]
            rC = results[names[2]]
            f.write("Key Findings:\n")
            f.write("  Adding U-Net (A to B):    F1 +{:.4f}, Dice +{:.4f}\n".format(rB["f1"]-rA["f1"], rB["dice"]-rA["dice"]))
            f.write("  Adding SimCLR (B to C):   F1 +{:.4f}, Dice +{:.4f}\n".format(rC["f1"]-rB["f1"], rC["dice"]-rB["dice"]))
            f.write("  Total gain (A to C):      F1 +{:.4f}, AUROC +{:.4f}\n".format(rC["f1"]-rA["f1"], rC["auroc"]-rA["auroc"]))

    print("\nSaved: " + str(out_dir/"comparison_table.txt"))

    # Bar chart
    n_metrics = len(metrics)
    x = np.arange(n_metrics)
    w = 0.25
    colors = ["#90CAF9", "#1976D2", "#0D47A1"]

    fig, ax = plt.subplots(figsize=(16, 7))
    for i, name in enumerate(names):
        vals = [results[name][m] for m in metrics]
        bars = ax.bar(x+(i-1)*w, vals, w, label=name, color=colors[i], edgecolor="white")
        for bar in bars:
            ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.005,
                    "{:.3f}".format(bar.get_height()), ha="center", va="bottom",
                    fontsize=8, fontweight="bold" if i==len(names)-1 else "normal")
    ax.set_xticks(x)
    ax.set_xticklabels(mnames, fontsize=11)
    ax.set_ylim([0, 1.2])
    ax.set_title("3-Way Model Comparison: SimpleCNN vs ForgeryNet vs ForgeryNet+SimCLR", fontsize=13)
    ax.set_ylabel("Score", fontsize=12)
    ax.legend(fontsize=11)
    ax.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_dir/"comparison_chart.png", dpi=150)
    plt.close()
    print("Saved: " + str(out_dir/"comparison_chart.png"))

    # Training curves (load from saved history files)
    hist_files = {
        "SimpleCNN":           out_dir/"simple_cnn/history.json",
        "ForgeryNet (no SSL)": out_dir/"forgerynet_no_ssl/history.json",
        "ForgeryNet+SimCLR":   out_dir/"forgerynet_simclr/history.json",
    }
    histories = {}
    for name, path in hist_files.items():
        if Path(path).exists():
            with open(path) as f:
                histories[name] = json.load(f)

    if len(histories) >= 2:
        cfgs = [
            ("SimpleCNN",           "#90CAF9", ":"),
            ("ForgeryNet (no SSL)", "#1976D2", "--"),
            ("ForgeryNet+SimCLR",   "#0D47A1", "-"),
        ]
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))
        fig.suptitle("Training Curves: 3-Way Comparison", fontsize=14)
        for ax, key, yl in zip(axes, ["val_acc","val_dice","val_iou"], ["Val Accuracy","Val Dice","Val IoU"]):
            for name, col, ls in cfgs:
                if name in histories:
                    ep = range(1, len(histories[name][key])+1)
                    ax.plot(ep, histories[name][key], color=col, linestyle=ls, lw=2, label=name)
            ax.set_title(yl, fontsize=12); ax.set_xlabel("Epoch")
            ax.set_ylim([0, 1]); ax.legend(fontsize=9); ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(out_dir/"comparison_curves.png", dpi=150)
        plt.close()
        print("Saved: " + str(out_dir/"comparison_curves.png"))

    print("\n" + "="*50)
    print("DONE — Results saved to outputs/comparison/")
    print("  comparison_table.txt  -> use in thesis")
    print("  comparison_chart.png  -> use in thesis")
    print("  comparison_curves.png -> use in thesis")


if __name__ == "__main__":
    main()
