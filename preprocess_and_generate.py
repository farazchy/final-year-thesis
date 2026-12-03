"""
preprocess_and_generate.py
--------------------------
Step 1 of dataset preparation.

Generates TRADITIONAL forgeries (copy-move + splicing) from raw X-ray images.
AI-generated forgeries are handled separately by gan_forgery.py.

Output structure:
    dataset/
        real/     — preprocessed real images (224x224 grayscale)
        fake/     — traditional forgeries (copy-move + splicing)
        masks/    — binary masks for traditional forgeries

Usage:
    python preprocess_and_generate.py \
        --input_dir "C:\\Users\\Faraz\\PycharmProjects\\final year project\\raw_dataset\\chest_xray\\train" \
        --output_dir dataset \
        --num_images 1000
"""

import argparse
import random
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

VALID_EXTS = {".png", ".jpg", ".jpeg", ".bmp"}


def ensure_dir(path: Path):
    path.mkdir(parents=True, exist_ok=True)


def list_images(input_dir: Path):
    files = []
    for p in input_dir.rglob("*"):
        if p.suffix.lower() in VALID_EXTS:
            files.append(p)
    return sorted(files)


def read_gray_resize(path: Path, size=(224, 224)):
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
    return cv2.resize(img, size, interpolation=cv2.INTER_AREA)


# ---------------------------------------------------------------------------
# Forgery type 1: Copy-Move
# ---------------------------------------------------------------------------

def make_copy_move(img: np.ndarray):
    """
    Copies a patch from one region of the image to another location.
    Simulates the most common real-world medical image forgery attack.
    """
    h, w = img.shape
    mask = np.zeros((h, w), dtype=np.uint8)

    patch_h = random.randint(max(20, h//7), max(40, h//3))
    patch_w = random.randint(max(20, w//7), max(40, w//3))

    src_y = random.randint(0, h - patch_h)
    src_x = random.randint(0, w - patch_w)
    patch = img[src_y:src_y+patch_h, src_x:src_x+patch_w].copy()

    # Optional rotation for realism
    if random.random() < 0.4:
        angle = random.uniform(-10, 10)
        M = cv2.getRotationMatrix2D((patch_w//2, patch_h//2), angle, 1.0)
        patch = cv2.warpAffine(patch, M, (patch_w, patch_h))

    # Destination (ensure sufficient displacement)
    dst_y, dst_x = src_y, src_x
    for _ in range(30):
        dst_y = random.randint(0, h - patch_h)
        dst_x = random.randint(0, w - patch_w)
        if abs(dst_x-src_x) > patch_w//2 or abs(dst_y-src_y) > patch_h//2:
            break

    forged = img.copy()
    alpha  = random.uniform(0.80, 1.0)
    target = forged[dst_y:dst_y+patch_h, dst_x:dst_x+patch_w].astype(np.float32)
    blended = np.clip(alpha*patch.astype(np.float32) + (1-alpha)*target, 0, 255).astype(np.uint8)
    forged[dst_y:dst_y+patch_h, dst_x:dst_x+patch_w] = blended

    if random.random() < 0.5:
        forged = cv2.GaussianBlur(forged, (3, 3), 0)

    mask[dst_y:dst_y+patch_h, dst_x:dst_x+patch_w] = 255
    return forged, mask


# ---------------------------------------------------------------------------
# Forgery type 2: Splicing
# ---------------------------------------------------------------------------

def histogram_match(source: np.ndarray, reference: np.ndarray) -> np.ndarray:
    src_cdf = np.histogram(source.flatten(), 256, [0,256])[0].cumsum().astype(np.float64)
    ref_cdf = np.histogram(reference.flatten(), 256, [0,256])[0].cumsum().astype(np.float64)
    src_cdf /= src_cdf[-1]; ref_cdf /= ref_cdf[-1]
    mapping = np.zeros(256, dtype=np.uint8)
    j = 0
    for i in range(256):
        while j < 255 and ref_cdf[j] < src_cdf[i]: j += 1
        mapping[i] = j
    return mapping[source]


def make_splicing(img: np.ndarray, donors: list):
    """
    Cuts a patch from a different image (donor) and pastes into target.
    Simulates cross-patient or cross-scan medical image tampering.
    """
    h, w = img.shape
    mask = np.zeros((h, w), dtype=np.uint8)

    if not donors:
        return make_copy_move(img)

    donor = random.choice(donors)
    dh, dw = donor.shape

    patch_h = random.randint(max(20, h//7), max(40, h//3))
    patch_w = random.randint(max(20, w//7), max(40, w//3))
    patch_h = min(patch_h, dh); patch_w = min(patch_w, dw)

    src_y = random.randint(0, dh - patch_h)
    src_x = random.randint(0, dw - patch_w)
    patch = donor[src_y:src_y+patch_h, src_x:src_x+patch_w].copy()

    dst_y = random.randint(0, h - patch_h)
    dst_x = random.randint(0, w - patch_w)

    patch = histogram_match(patch, img[dst_y:dst_y+patch_h, dst_x:dst_x+patch_w])

    forged = img.copy()
    alpha  = random.uniform(0.75, 0.95)
    target = forged[dst_y:dst_y+patch_h, dst_x:dst_x+patch_w].astype(np.float32)
    blended = np.clip(alpha*patch.astype(np.float32) + (1-alpha)*target, 0, 255).astype(np.uint8)
    forged[dst_y:dst_y+patch_h, dst_x:dst_x+patch_w] = blended

    if random.random() < 0.4:
        forged = cv2.GaussianBlur(forged, (3, 3), 0)

    mask[dst_y:dst_y+patch_h, dst_x:dst_x+patch_w] = 255
    return forged, mask


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir",  type=str, default="raw_dataset",
                        help="Raw X-ray images directory")
    parser.add_argument("--output_dir", type=str, default="dataset",
                        help="Output dataset directory")
    parser.add_argument("--num_images", type=int, default=1000,
                        help="Number of image pairs to generate")
    parser.add_argument("--seed",       type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)

    input_dir  = Path(args.input_dir)
    output_dir = Path(args.output_dir)

    real_dir = output_dir / "real"
    fake_dir = output_dir / "fake"
    mask_dir = output_dir / "masks"

    ensure_dir(real_dir)
    ensure_dir(fake_dir)
    ensure_dir(mask_dir)

    all_paths = list_images(input_dir)
    if not all_paths:
        raise FileNotFoundError(
            f"No images found in '{input_dir}'.\n"
            f"Make sure your chest X-ray images are inside this folder."
        )

    chosen = all_paths[:min(args.num_images, len(all_paths))]
    print(f"[preprocess] Found {len(all_paths)} images. Using {len(chosen)}.")

    # Pre-load all images (for splicing donors)
    print("[preprocess] Loading images...")
    all_imgs = []
    for p in tqdm(chosen, desc="Loading"):
        img = read_gray_resize(p)
        if img is not None:
            all_imgs.append(img)

    copy_move_count = splicing_count = idx = 0

    for i, img in enumerate(tqdm(all_imgs, desc="Generating forgeries")):
        name = f"img_{idx:04d}.png"
        cv2.imwrite(str(real_dir / name), img)

        donors = [all_imgs[j] for j in range(len(all_imgs)) if j != i]

        # 60% copy-move, 40% splicing
        if random.random() < 0.6 or not donors:
            forged, mask = make_copy_move(img)
            copy_move_count += 1
        else:
            forged, mask = make_splicing(img, donors)
            splicing_count += 1

        cv2.imwrite(str(fake_dir / name), forged)
        cv2.imwrite(str(mask_dir / name), mask)
        idx += 1

    print(f"\n[preprocess] Traditional forgeries done!")
    print(f"  Total:      {idx}")
    print(f"  Copy-move:  {copy_move_count}")
    print(f"  Splicing:   {splicing_count}")
    print(f"\nNext step — generate AI forgeries:")
    print(f"  python gan_forgery.py --real_dir {output_dir}/real "
          f"--output_dir {output_dir} --gan_epochs 100 --num_forgeries {idx}")


if __name__ == "__main__":
    main()
