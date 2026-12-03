"""
compare.py - 3-Way Ablation Study
Model A: SimpleCNN (no SSL, classifier only)
Model B: ForgeryNet (U-Net, no SSL)
Model C: ForgeryNet + SimCLR (PROPOSED)
"""
import argparse, json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
from dataset import ForgeryDataset
from model import ForgeryNet
from simple_cnn import SimpleCNN
from utils import set_seed, print_epoch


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

def train_model(model, name, data_dir, epochs, batch_size, lr, out_dir, seed, device):
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    train_ds = ForgeryDataset(data_dir, augment=True,  split="train", val_ratio=0.2, seed=seed)
    val_ds   = ForgeryDataset(data_dir, augment=False, split="val",   val_ratio=0.2, seed=seed)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,  num_workers=0)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False, num_workers=0)
    ce_loss = nn.CrossEntropyLoss(); bce_loss = nn.BCEWithLogitsLoss()
    try:
        enc_params = (list(model.stem.parameters())+list(model.layer1.parameters())+
                      list(model.layer2.parameters())+list(model.layer3.parameters())+
                      list(model.layer4.parameters()))
        hd_params = [p for n,p in model.named_parameters() if not any(n.startswith(k) for k in ["stem","layer1","layer2","layer3","layer4"])]
        opt = torch.optim.Adam([{"params":enc_params,"lr":lr*0.1},{"params":hd_params,"lr":lr}], weight_decay=1e-4)
    except:
        opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=3, verbose=False)
    history = {"train_loss":[],"val_loss":[],"val_acc":[],"val_dice":[],"val_iou":[]}
    best_loss = float("inf")
    print("\n" + "="*55)
    print("Training: " + name)
    print("="*55)
    for epoch in range(epochs):
        model.train(); running = 0.0
        for batch in tqdm(train_loader, desc="  Epoch "+str(epoch+1)+"/"+str(epochs), leave=False):
            imgs=batch["image"].to(device); labels=batch["label"].to(device); masks=batch["mask"].to(device)
            opt.zero_grad()
            cl, ml = model(imgs)
            loss = ce_loss(cl,labels)+bce_loss(ml,masks)
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.0); opt.step()
            running += loss.item()
        avg_t = running/len(train_loader)
        model.eval(); vl=0.0; cor=tot=0; dv,iv=[],[]
        with torch.no_grad():
            for batch in val_loader:
                imgs=batch["image"].to(device); labels=batch["label"].to(device); masks=batch["mask"].to(device)
                cl,ml=model(imgs); loss=ce_loss(cl,labels)+bce_loss(ml,masks); vl+=loss.item()
                preds=cl.argmax(dim=1); cor+=(preds==labels).sum().item(); tot+=labels.size(0)
                pm=torch.sigmoid(ml); dv.append(dice_score(pm,masks)); iv.append(iou_score(pm,masks))
        avg_v=vl/len(val_loader); va=cor/tot; vd=float(np.mean(dv)); vi=float(np.mean(iv))
        history["train_loss"].append(avg_t); history["val_loss"].append(avg_v)
        history["val_acc"].append(va); history["val_dice"].append(vd); history["val_iou"].append(vi)
        sched.step(avg_v); print_epoch(epoch+1, avg_t, avg_v, va, vd, vi)
        if avg_v < best_loss: best_loss=avg_v; torch.save(model.state_dict(), out_dir/"best_model.pt")
    with open(out_dir/"history.json","w") as f: json.dump(history,f,indent=2)
    return history

def eval_model(model, path, data_dir, device, seed=42):
    model.load_state_dict(torch.load(path, map_location=device)); model.eval()
    dataset=ForgeryDataset(data_dir, augment=False, split="all", seed=seed)
    loader=DataLoader(dataset, batch_size=8, shuffle=False, num_workers=0)
    al,ap,ad,dv,iv=[],[],[],[],[]
    with torch.no_grad():
        for batch in loader:
            imgs=batch["image"].to(device); labels=batch["label"].to(device); masks=batch["mask"].to(device)
            cl,ml=model(imgs); pr=torch.softmax(cl,dim=1)[:,1]; pd=cl.argmax(dim=1); pm=torch.sigmoid(ml)
            al.extend(labels.cpu().numpy().tolist()); ap.extend(pr.cpu().numpy().tolist()); ad.extend(pd.cpu().numpy().tolist())
            dv.append(dice_score(pm,masks)); iv.append(iou_score(pm,masks))
    la=np.array(al); pr=np.array(ap); pd=np.array(ad)
    acc=float((pd==la).mean()); tp=int(((pd==1)&(la==1)).sum()); fp=int(((pd==1)&(la==0)).sum()); fn=int(((pd==0)&(la==1)).sum())
    prec=tp/(tp+fp+1e-9); rec=tp/(tp+fn+1e-9); f1=2*prec*rec/(prec+rec+1e-9)
    return {"accuracy":acc,"precision":float(prec),"recall":float(rec),"f1":float(f1),
            "auroc":compute_auroc(la,pr),"auprc":compute_auprc(la,pr),
            "dice":float(np.mean(dv)),"iou":float(np.mean(iv))}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir",   default="dataset")
    parser.add_argument("--pretrained", default="outputs/pretrained_encoder.pt")
    parser.add_argument("--epochs",     type=int,   default=20)
    parser.add_argument("--batch_size", type=int,   default=8)
    parser.add_argument("--lr",         type=float, default=1e-4)
    parser.add_argument("--out_dir",    default="outputs/comparison")
    parser.add_argument("--seed",       type=int,   default=42)
    args = parser.parse_args()
    set_seed(args.seed)
    out_dir=Path(args.out_dir); out_dir.mkdir(parents=True,exist_ok=True)
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device: "+str(device))
    print("\n"+"="*55+"\n3-WAY ABLATION STUDY\n"+"="*55)

    mA=SimpleCNN().to(device)
    hA=train_model(mA,"A: SimpleCNN",args.data_dir,args.epochs,args.batch_size,args.lr,str(out_dir/"simple_cnn"),args.seed,device)

    mB=ForgeryNet(use_projection_head=False).to(device)
    hB=train_model(mB,"B: ForgeryNet (no SSL)",args.data_dir,args.epochs,args.batch_size,args.lr,str(out_dir/"forgerynet_no_ssl"),args.seed,device)

    mC=ForgeryNet(use_projection_head=False).to(device)
    if Path(args.pretrained).exists():
        mC.load_pretrained_encoder(args.pretrained,device)
    else:
        print("WARNING: pretrained encoder not found")
    hC=train_model(mC,"C: ForgeryNet+SimCLR (Proposed)",args.data_dir,args.epochs,args.batch_size,args.lr,str(out_dir/"forgerynet_simclr"),args.seed,device)

    print("\nEvaluating all 3 models...")
    rA=eval_model(SimpleCNN().to(device),                              str(out_dir/"simple_cnn/best_model.pt"),           args.data_dir,device,args.seed)
    rB=eval_model(ForgeryNet(use_projection_head=False).to(device),   str(out_dir/"forgerynet_no_ssl/best_model.pt"),    args.data_dir,device,args.seed)
    rC=eval_model(ForgeryNet(use_projection_head=False).to(device),   str(out_dir/"forgerynet_simclr/best_model.pt"),    args.data_dir,device,args.seed)

    metrics=["accuracy","precision","recall","f1","auroc","auprc","dice","iou"]
    mnames=["Accuracy","Precision","Recall","F1","AUROC","AUPRC","Dice","IoU"]
    results=[rA,rB,rC]
    mlabels=["SimpleCNN","ForgeryNet (no SSL)","ForgeryNet+SimCLR (Ours)"]

    print("\n"+"="*65)
    print("{:<12} {:>14} {:>14} {:>15}".format("Metric","SimpleCNN","ForgeryNet","Ours (SimCLR)"))
    print("-"*58)
    lines=[]
    for m,nm in zip(metrics,mnames):
        a,b,c=rA[m],rB[m],rC[m]
        best=max(a,b,c)
        mark="*" if c==best else " "
        line="{:<12} {:>14.4f} {:>14.4f} {}{:>13.4f}".format(nm,a,b,mark,c)
        print(line); lines.append(line)

    with open(out_dir/"comparison_table.txt","w",encoding="utf-8") as f:
        f.write("="*65+"\n3-WAY MODEL COMPARISON\n"+"="*65+"\n\n")
        f.write("{:<12} {:>14} {:>14} {:>15}\n".format("Metric","SimpleCNN","ForgeryNet","Ours (SimCLR)"))
        f.write("-"*58+"\n")
        for line in lines: f.write(line+"\n")
        f.write("\n* = best result\n\n")
        f.write("Key Findings:\n")
        f.write("  U-Net (A to B): F1 +{:.4f}, Dice +{:.4f}\n".format(rB["f1"]-rA["f1"], rB["dice"]-rA["dice"]))
        f.write("  SimCLR (B to C): F1 +{:.4f}, Dice +{:.4f}\n".format(rC["f1"]-rB["f1"], rC["dice"]-rB["dice"]))
        f.write("  Total (A to C): F1 +{:.4f}, AUROC +{:.4f}\n".format(rC["f1"]-rA["f1"], rC["auroc"]-rA["auroc"]))

    x=np.arange(len(mnames)); w=0.25; colors=["#90CAF9","#1976D2","#0D47A1"]
    fig,ax=plt.subplots(figsize=(16,7))
    for i,(res,lbl,col) in enumerate(zip(results,mlabels,colors)):
        vals=[res[m] for m in metrics]
        bars=ax.bar(x+(i-1)*w,vals,w,label=lbl,color=col,edgecolor="white")
        for bar in bars:
            ax.text(bar.get_x()+bar.get_width()/2,bar.get_height()+0.005,
                    "{:.3f}".format(bar.get_height()),ha="center",va="bottom",fontsize=8,
                    fontweight="bold" if i==2 else "normal")
    ax.set_xticks(x); ax.set_xticklabels(mnames,fontsize=11); ax.set_ylim([0,1.2])
    ax.set_title("3-Way Model Comparison: SimpleCNN vs ForgeryNet vs ForgeryNet+SimCLR (Proposed)",fontsize=13)
    ax.set_ylabel("Score",fontsize=12); ax.legend(fontsize=11); ax.grid(True,axis="y",alpha=0.3)
    plt.tight_layout(); plt.savefig(out_dir/"comparison_chart.png",dpi=150); plt.close()

    ep=range(1,args.epochs+1); fig,axes=plt.subplots(1,3,figsize=(18,5))
    fig.suptitle("Training Curves: 3-Way Comparison",fontsize=14)
    cfgs=[(hA,"#90CAF9",":","SimpleCNN"),(hB,"#1976D2","--","ForgeryNet (no SSL)"),(hC,"#0D47A1","-","ForgeryNet+SimCLR")]
    for ax,key,yl in zip(axes,["val_acc","val_dice","val_iou"],["Val Accuracy","Val Dice","Val IoU"]):
        for h,col,ls,lbl in cfgs: ax.plot(ep,h[key],color=col,linestyle=ls,lw=2,label=lbl)
        ax.set_title(yl,fontsize=12); ax.set_xlabel("Epoch"); ax.set_ylim([0,1]); ax.legend(fontsize=9); ax.grid(True,alpha=0.3)
    plt.tight_layout(); plt.savefig(out_dir/"comparison_curves.png",dpi=150); plt.close()

    print("\nAll saved to "+str(out_dir)+"/")
    print("  A to B: F1+{:.4f} Dice+{:.4f}".format(rB["f1"]-rA["f1"],rB["dice"]-rA["dice"]))
    print("  B to C: F1+{:.4f} Dice+{:.4f}".format(rC["f1"]-rB["f1"],rC["dice"]-rB["dice"]))
    print("  A to C: F1+{:.4f} AUROC+{:.4f}".format(rC["f1"]-rA["f1"],rC["auroc"]-rA["auroc"]))

if __name__ == "__main__":
    main()