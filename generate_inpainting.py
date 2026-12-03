"""
generate_inpainting.py
----------------------
Adds inpainting-based forgeries to the dataset.
Uses OpenCV's Telea inpainting algorithm to fill a randomly masked region,
creating a plausible but fabricated tissue region.

No GAN or diffusion model required — this is classical inpainting,
which is a legitimate and well-studied forgery technique.

Usage:
    python generate_inpainting.py --real_dir dataset/real --output_dir dataset --num_forgeries 2000
"""

import argparse
import random
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm


def generate_inpainting_forgery(img: np.ndarray) -> tuple:
    """
    Create an inpainting forgery by:
    1. Selecting a random rectangular region
    2. Creating a mask over that region
    3. Using OpenCV Telea inpainting to fill the region
    4. The filled region replaces original tissue with hallucinated content

    Returns: (forged_image, mask)
    """
    h, w = img.shape
    patch_h = random.randint(h // 10, h // 4)
    patch_w = random.randint(w // 10, w // 4)
    top    = random.randint(h // 5, h - patch_h - h // 5)
    left   = random.randint(w // 5, w - patch_w - w // 5)

    mask = np.zeros((h, w), dtype=np.uint8)
    mask[top:top+patch_h, left:left+patch_w] = 255

    # OpenCV inpainting fills the masked region using surrounding pixels
    # INPAINT_TELEA is fast and produces smooth, realistic fills
    inpainted = cv2.inpaint(img, mask, inpaintRadius=5, flags=cv2.INPAINT_TELEA)

    # Binary ground truth mask (1 = forged pixel)
    binary_mask = (mask > 0).astype(np.uint8) * 255

    return inpainted, binary_mask


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--real_dir",     type=str, default="dataset/real")
    parser.add_argument("--output_dir",   type=str, default="dataset")
    parser.add_argument("--num_forgeries",type=int, default=2000)
    parser.add_argument("--seed",         type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)

    real_dir      = Path(args.real_dir)
    fake_inp_dir  = Path(args.output_dir) / "fake_inpaint"
    mask_inp_dir  = Path(args.output_dir) / "masks_inpaint"
    fake_inp_dir.mkdir(parents=True, exist_ok=True)
    mask_inp_dir.mkdir(parents=True, exist_ok=True)

    real_images = sorted(real_dir.glob("*.png"))
    if not real_images:
        print(f"No images found in {real_dir}")
        return

    print(f"[inpaint] Found {len(real_images)} real images")
    print(f"[inpaint] Generating {args.num_forgeries} inpainting forgeries...")

    count = 0
    for i in tqdm(range(args.num_forgeries), desc="Inpainting forgeries"):
        src_path = random.choice(real_images)
        img      = cv2.imread(str(src_path), cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        img = cv2.resize(img, (224, 224), interpolation=cv2.INTER_AREA)

        forged, mask = generate_inpainting_forgery(img)

        out_name = f"inpaint_{i:05d}.png"
        cv2.imwrite(str(fake_inp_dir / out_name), forged)
        cv2.imwrite(str(mask_inp_dir / out_name), mask)
        count += 1

    print(f"\n[inpaint] Done! {count} inpainting forgeries saved.")
    print(f"  fake_inpaint/ -> {fake_inp_dir}")
    print(f"  masks_inpaint/ -> {mask_inp_dir}")
    print("\nNext: update dataset.py to include fake_inpaint in ForgeryDataset")


if __name__ == "__main__":
    main()
