"""
utils.py
--------
Shared utility functions for the ForgeryNet project.
"""

import os
import random

import cv2
import numpy as np
import torch


def set_seed(seed: int = 42):
    """Fix all random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def ensure_dir(path: str):
    """Create directory if it does not exist."""
    os.makedirs(path, exist_ok=True)


def tensor_to_image(tensor: torch.Tensor) -> np.ndarray:
    """
    Convert a (1, H, W) or (C, H, W) float tensor [0,1] to uint8 numpy image.
    """
    img = tensor.detach().cpu().numpy()
    if img.shape[0] == 1:
        img = img[0]  # (H, W)
    else:
        img = np.transpose(img, (1, 2, 0))  # (H, W, C)
    img = np.clip(img * 255, 0, 255).astype(np.uint8)
    return img


def save_prediction(image: torch.Tensor,
                    mask_pred: torch.Tensor,
                    mask_true: torch.Tensor,
                    save_path: str,
                    label: int = -1,
                    pred_label: int = -1):
    """
    Save a side-by-side visualization of:
        [Original Image | Predicted Mask | Ground Truth Mask]

    Args:
        image:      (1, H, W) grayscale image tensor
        mask_pred:  (1, H, W) sigmoid-activated predicted mask
        mask_true:  (1, H, W) ground truth mask
        save_path:  output file path
        label:      true class label (0=real, 1=fake)
        pred_label: predicted class label
    """
    img_np   = tensor_to_image(image)
    pred_np  = tensor_to_image((mask_pred > 0.5).float())
    true_np  = tensor_to_image(mask_true)

    # Convert to 3-channel BGR for OpenCV
    img_bgr  = cv2.cvtColor(img_np,  cv2.COLOR_GRAY2BGR)
    pred_bgr = cv2.cvtColor(pred_np, cv2.COLOR_GRAY2BGR)
    true_bgr = cv2.cvtColor(true_np, cv2.COLOR_GRAY2BGR)

    # Apply color overlay to predicted mask (red tint)
    if pred_np.max() > 0:
        overlay = pred_bgr.copy()
        overlay[:, :, 0] = 0  # remove blue
        overlay[:, :, 1] = 0  # remove green
        pred_bgr = cv2.addWeighted(pred_bgr, 0.3, overlay, 0.7, 0)

    # Add header text
    h, w = img_bgr.shape[:2]
    header = np.ones((30, w * 3, 3), dtype=np.uint8) * 50

    label_str    = f"True: {'Fake' if label==1 else 'Real'}"
    pred_str     = f"Pred: {'Fake' if pred_label==1 else 'Real'}"
    correct_str  = "OK" if label == pred_label else "WRONG"
    color = (0, 255, 0) if label == pred_label else (0, 0, 255)

    cv2.putText(header, f"{label_str} | {pred_str} | {correct_str}",
                (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

    row = np.hstack([img_bgr, pred_bgr, true_bgr])
    combined = np.vstack([header, row])

    os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else '.', exist_ok=True)
    cv2.imwrite(save_path, combined)


def save_image(path: str, image: np.ndarray):
    """Save a numpy image array to disk."""
    cv2.imwrite(path, image)


def print_epoch(epoch: int,
                train_loss: float,
                val_loss: float,
                acc: float,
                dice: float,
                iou: float = None):
    """Pretty-print training epoch results."""
    iou_str = f" | IoU: {iou:.4f}" if iou is not None else ""
    print(
        f"[Epoch {epoch:3d}] "
        f"Train Loss: {train_loss:.4f} | "
        f"Val Loss: {val_loss:.4f} | "
        f"Acc: {acc:.4f} | "
        f"Dice: {dice:.4f}"
        f"{iou_str}"
    )
