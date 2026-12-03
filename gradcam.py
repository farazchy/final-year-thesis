"""
gradcam.py
----------
Gradient-weighted Class Activation Mapping (Grad-CAM) for ForgeryNet.

Grad-CAM visualizes which regions of the input image are most important
for the model's classification decision, providing explainability for
the forgery detection predictions.

Reference: Selvaraju et al., "Grad-CAM: Visual Explanations from Deep Networks
via Gradient-based Localization," ICCV 2017.

How it works:
    1. Forward pass — record feature maps at the last conv layer (layer4)
    2. Backward pass — compute gradients of the class score w.r.t. feature maps
    3. Global average pool the gradients → importance weights per channel
    4. Weighted sum of feature maps → class activation map
    5. ReLU + resize to input resolution → final heatmap

Usage:
    python gradcam.py \
        --data_dir dataset \
        --model_path outputs/comparison/simclr/best_model.pt \
        --num_samples 10 \
        --out_dir outputs/gradcam
"""

import argparse
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from dataset import ForgeryDataset
from model import ForgeryNet
from utils import set_seed


# ---------------------------------------------------------------------------
# Grad-CAM Implementation
# ---------------------------------------------------------------------------

class GradCAM:
    """
    Grad-CAM implementation for ForgeryNet.

    Hooks into the last ResNet layer (layer4) to capture:
        - Forward: feature maps (activations)
        - Backward: gradients of the target class score
    """

    def __init__(self, model: ForgeryNet, target_layer: str = "layer4"):
        self.model  = model
        self.model.eval()

        self.gradients   = None
        self.activations = None

        # Register hooks on the target layer
        target = getattr(model, target_layer)

        self._fwd_hook = target.register_forward_hook(self._save_activations)
        self._bwd_hook = target.register_full_backward_hook(self._save_gradients)

    def _save_activations(self, module, input, output):
        self.activations = output.detach()

    def _save_gradients(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def generate(self,
                 image: torch.Tensor,
                 target_class: int = 1) -> np.ndarray:
        """
        Generate Grad-CAM heatmap for the given image.

        Args:
            image:        (1, 1, 224, 224) input tensor
            target_class: 0=real, 1=fake (default: 1, show what makes model predict fake)

        Returns:
            cam: (224, 224) heatmap in [0, 1]
        """
        self.model.zero_grad()

        # Forward pass
        cls_logits, _ = self.model(image)

        # Backward pass for target class
        score = cls_logits[0, target_class]
        score.backward()

        # Grad-CAM computation
        # gradients:   (1, C, H, W)
        # activations: (1, C, H, W)
        grads   = self.gradients[0]      # (C, H, W)
        acts    = self.activations[0]    # (C, H, W)

        # Global average pool gradients → channel weights
        weights = grads.mean(dim=(1, 2))  # (C,)

        # Weighted sum of feature maps
        cam = torch.zeros(acts.shape[1:], device=acts.device)  # (H, W)
        for i, w in enumerate(weights):
            cam += w * acts[i]

        # ReLU — keep only positive activations
        cam = F.relu(cam)

        # Normalize to [0, 1]
        cam = cam - cam.min()
        if cam.max() > 0:
            cam = cam / cam.max()

        # Resize to input image size (224×224)
        cam_np = cam.cpu().numpy()
        cam_np = cv2.resize(cam_np, (224, 224), interpolation=cv2.INTER_LINEAR)

        return cam_np

    def remove_hooks(self):
        self._fwd_hook.remove()
        self._bwd_hook.remove()


# ---------------------------------------------------------------------------
# Visualization helpers
# ---------------------------------------------------------------------------

def apply_heatmap(image_np: np.ndarray, cam: np.ndarray,
                  alpha: float = 0.5) -> np.ndarray:
    """
    Overlay Grad-CAM heatmap on original image.

    Args:
        image_np: (H, W) grayscale image in [0, 255] uint8
        cam:      (H, W) heatmap in [0, 1]
        alpha:    blend weight for heatmap

    Returns:
        BGR overlay image
    """
    # Apply colormap (JET: blue=low, red=high attention)
    cam_uint8 = (cam * 255).astype(np.uint8)
    heatmap   = cv2.applyColorMap(cam_uint8, cv2.COLORMAP_JET)

    # Convert grayscale to BGR
    img_bgr = cv2.cvtColor(image_np, cv2.COLOR_GRAY2BGR)

    # Blend
    overlay = cv2.addWeighted(img_bgr, 1 - alpha, heatmap, alpha, 0)
    return overlay


def tensor_to_gray(tensor: torch.Tensor) -> np.ndarray:
    """Convert (1, 1, H, W) or (1, H, W) tensor to uint8 numpy."""
    t = tensor.squeeze().cpu().numpy()
    return (np.clip(t, 0, 1) * 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# Main visualization
# ---------------------------------------------------------------------------

def visualize_gradcam(model_path: str,
                      data_dir: str,
                      num_samples: int,
                      out_dir: Path,
                      device: torch.device,
                      seed: int = 42):
    set_seed(seed)

    # Load model
    model = ForgeryNet(use_projection_head=False).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    # Initialize Grad-CAM
    gcam = GradCAM(model, target_layer="layer4")

    # Dataset
    dataset = ForgeryDataset(data_dir, augment=False, split="all", seed=seed)
    loader  = DataLoader(dataset, batch_size=1, shuffle=True, num_workers=0)

    # Collect results
    results = []
    for batch in loader:
        if len(results) >= num_samples:
            break

        image  = batch["image"].to(device)   # (1, 1, 224, 224)
        label  = batch["label"].item()
        mask   = batch["mask"][0].squeeze(0).numpy()

        # Classification prediction
        with torch.enable_grad():
            cam = gcam.generate(image, target_class=1)  # attention to "fake" class

        with torch.no_grad():
            cls_logits, mask_logits = model(image)
            prob_fake   = torch.softmax(cls_logits, dim=1)[0, 1].item()
            pred_label  = cls_logits.argmax(dim=1).item()
            pred_mask   = torch.sigmoid(mask_logits)[0, 0].cpu().numpy()

        img_np = tensor_to_gray(image)

        results.append({
            "image":      img_np,
            "cam":        cam,
            "pred_mask":  pred_mask,
            "true_mask":  mask,
            "label":      label,
            "pred_label": pred_label,
            "prob_fake":  prob_fake,
        })

    gcam.remove_hooks()

    # ---- Save individual Grad-CAM visualizations ----
    for i, r in enumerate(results):
        img_np    = r["image"]
        overlay   = apply_heatmap(img_np, r["cam"], alpha=0.5)
        pred_mask = (r["pred_mask"] * 255).astype(np.uint8)
        true_mask = (r["true_mask"] * 255).astype(np.uint8)

        pred_mask_bgr = cv2.applyColorMap(pred_mask, cv2.COLORMAP_HOT)
        true_mask_bgr = cv2.applyColorMap(true_mask, cv2.COLORMAP_HOT)
        original_bgr  = cv2.cvtColor(img_np, cv2.COLOR_GRAY2BGR)

        combined = np.hstack([original_bgr, overlay, pred_mask_bgr, true_mask_bgr])

        true_str  = "FAKE" if r["label"] == 1 else "REAL"
        pred_str  = "FAKE" if r["pred_label"] == 1 else "REAL"
        correct   = "OK" if r["label"] == r["pred_label"] else "WRONG"
        conf_str  = f"P(fake)={r['prob_fake']:.2f}"
        color     = (0, 255, 0) if r["label"] == r["pred_label"] else (0, 0, 255)

        header = np.zeros((32, combined.shape[1], 3), dtype=np.uint8)
        cv2.putText(header,
                    f"True:{true_str}  Pred:{pred_str}  {correct}  {conf_str}",
                    (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1)

        final = np.vstack([header, combined])
        cv2.imwrite(str(out_dir / f"gradcam_{i:03d}_{true_str}.png"), final)

    # ---- Summary figure (matplotlib, publication quality) ----
    n = min(len(results), 6)
    fig, axes = plt.subplots(n, 4, figsize=(16, 4.5 * n))
    if n == 1:
        axes = [axes]

    col_titles = [
        "Input X-Ray",
        "Grad-CAM\n(Model Attention)",
        "Predicted Mask\n(Forgery Region)",
        "Ground Truth Mask"
    ]

    for col, title in enumerate(col_titles):
        axes[0][col].set_title(title, fontsize=12, fontweight='bold', pad=10)

    for row, r in enumerate(results[:n]):
        img_np    = r["image"]
        overlay   = apply_heatmap(img_np, r["cam"], alpha=0.55)
        overlay   = cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB)

        true_str = "FAKE" if r["label"] == 1 else "REAL"
        pred_str = "FAKE" if r["pred_label"] == 1 else "REAL"
        ok_str   = "✓" if r["label"] == r["pred_label"] else "✗"
        ylabel   = (f"True: {true_str}\nPred: {pred_str} {ok_str}\n"
                    f"P(fake)={r['prob_fake']:.3f}")

        axes[row][0].imshow(img_np,            cmap='gray')
        axes[row][1].imshow(overlay)
        axes[row][2].imshow(r["pred_mask"],    cmap='hot', vmin=0, vmax=1)
        axes[row][3].imshow(r["true_mask"],    cmap='hot', vmin=0, vmax=1)

        axes[row][0].set_ylabel(ylabel, fontsize=9, rotation=0,
                                labelpad=100, va='center')
        for ax in axes[row]:
            ax.axis('off')

    plt.suptitle(
        "ForgeryNet — Grad-CAM Explainability\n"
        "Columns: Original | Model Attention (Grad-CAM) | Predicted Mask | Ground Truth",
        fontsize=13, y=1.01
    )
    plt.tight_layout()
    plt.savefig(out_dir / "gradcam_summary.png", dpi=150, bbox_inches='tight')
    plt.close()

    print(f"[Grad-CAM] Summary figure saved to {out_dir}/gradcam_summary.png")

    # ---- Separate clean figure for thesis ----
    fig, axes = plt.subplots(2, 4, figsize=(16, 9))
    fig.patch.set_facecolor('black')

    examples = [r for r in results if r["label"] == 1][:2]  # show fake examples
    if len(examples) < 2:
        examples = results[:2]

    for row, r in enumerate(examples):
        img_np  = r["image"]
        overlay = apply_heatmap(img_np, r["cam"], alpha=0.55)
        overlay = cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB)

        for ax in axes[row]:
            ax.set_facecolor('black')
            ax.axis('off')

        axes[row][0].imshow(img_np, cmap='gray')
        axes[row][0].set_title("Input X-Ray", color='white', fontsize=11)

        axes[row][1].imshow(overlay)
        axes[row][1].set_title("Grad-CAM Attention", color='white', fontsize=11)

        axes[row][2].imshow(r["pred_mask"], cmap='hot', vmin=0, vmax=1)
        axes[row][2].set_title("Predicted Forgery Region", color='white', fontsize=11)

        axes[row][3].imshow(r["true_mask"], cmap='hot', vmin=0, vmax=1)
        axes[row][3].set_title("Ground Truth Mask", color='white', fontsize=11)

    plt.suptitle("Grad-CAM Explainability — ForgeryNet",
                 color='white', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(out_dir / "gradcam_thesis_figure.png",
                dpi=200, bbox_inches='tight', facecolor='black')
    plt.close()

    print(f"[Grad-CAM] Thesis figure saved to {out_dir}/gradcam_thesis_figure.png")
    print(f"[Grad-CAM] {len(results)} individual results in {out_dir}/")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir",   type=str, default="dataset")
    parser.add_argument("--model_path", type=str,
                        default="outputs/comparison/simclr/best_model.pt")
    parser.add_argument("--num_samples",type=int, default=12)
    parser.add_argument("--out_dir",    type=str, default="outputs/gradcam")
    parser.add_argument("--seed",       type=int, default=42)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Grad-CAM] Device: {device}")
    print(f"[Grad-CAM] Model:  {args.model_path}")
    print(f"[Grad-CAM] Samples: {args.num_samples}")

    visualize_gradcam(
        model_path  = args.model_path,
        data_dir    = args.data_dir,
        num_samples = args.num_samples,
        out_dir     = out_dir,
        device      = device,
        seed        = args.seed
    )

    print(f"\n[Grad-CAM] Complete. Use gradcam_thesis_figure.png in your thesis.")


if __name__ == "__main__":
    main()
