"""
dataset.py
----------
Dataset classes with STRONGER SimCLR augmentations.

SimCLR quality depends heavily on augmentation diversity.
Stronger augmentations force the encoder to learn more
invariant and generalizable representations.
"""

import random
from pathlib import Path

import cv2
import numpy as np
import torch
import torchvision.transforms.functional as TF
from torch.utils.data import Dataset


# ---------------------------------------------------------------------------
# IMPROVED SimCLR augmentation (stronger than before)
# ---------------------------------------------------------------------------

def random_augment_simclr(img: torch.Tensor) -> torch.Tensor:
    """
    Strong augmentation pipeline for SimCLR contrastive pretraining.

    Key additions over the basic version:
    - RandomResizedCrop (most important for SimCLR per the paper)
    - Stronger color jitter range
    - Cutout / random erasing
    - Elastic distortion simulation

    SimCLR is most sensitive to the crop augmentation —
    two crops of the same image must share enough context
    to be recognized as the same image.
    """
    img = img.clone()
    h, w = img.shape[1], img.shape[2]

    # 1. Random horizontal flip
    if random.random() < 0.5:
        img = TF.hflip(img)

    # 2. Random vertical flip
    if random.random() < 0.3:
        img = TF.vflip(img)

    # 3. Random rotation (-20 to +20)
    if random.random() < 0.5:
        img = TF.rotate(img, random.uniform(-20, 20))

    # 4. RandomResizedCrop — THE most important augmentation for SimCLR
    #    Crops a random region (50–100% of image) and resizes back to 224×224
    if random.random() < 0.8:
        scale = random.uniform(0.5, 1.0)
        ch, cw = int(h * scale), int(w * scale)
        top  = random.randint(0, h - ch)
        left = random.randint(0, w - cw)
        img  = img[:, top:top+ch, left:left+cw]
        np_img = img.squeeze(0).numpy()
        np_img = cv2.resize(np_img, (w, h), interpolation=cv2.INTER_LINEAR)
        img    = torch.tensor(np_img, dtype=torch.float32).unsqueeze(0)

    # 5. Strong brightness jitter (wider range than before)
    if random.random() < 0.8:
        img = torch.clamp(img * random.uniform(0.6, 1.4), 0.0, 1.0)

    # 6. Strong contrast jitter
    if random.random() < 0.8:
        mean = img.mean()
        img  = torch.clamp((img - mean) * random.uniform(0.6, 1.4) + mean, 0.0, 1.0)

    # 7. Gaussian blur (simulates scanner blur)
    if random.random() < 0.5:
        sigma  = random.uniform(0.5, 2.0)
        np_img = img.squeeze(0).numpy()
        ks     = 3 if sigma < 1.0 else 5
        np_img = cv2.GaussianBlur(np_img, (ks, ks), sigma)
        img    = torch.tensor(np_img, dtype=torch.float32).unsqueeze(0)

    # 8. Gaussian noise
    if random.random() < 0.5:
        img = torch.clamp(img + torch.randn_like(img) * random.uniform(0.01, 0.06), 0.0, 1.0)

    # 9. Cutout / Random erasing (masks out a random rectangular region)
    #    Forces model to learn global rather than local features
    if random.random() < 0.3:
        erase_h = random.randint(h // 8, h // 3)
        erase_w = random.randint(w // 8, w // 3)
        top  = random.randint(0, h - erase_h)
        left = random.randint(0, w - erase_w)
        fill = random.uniform(0.0, 1.0)   # fill with mean intensity
        img[:, top:top+erase_h, left:left+erase_w] = fill

    return img


# ---------------------------------------------------------------------------
# SimCLR Dataset
# ---------------------------------------------------------------------------

class SimCLRDataset(Dataset):
    """
    Returns two strongly augmented views of the same image.
    Includes real + traditional fake + AI fake (labels ignored).
    """

    def __init__(self, data_dir: str):
        self.data_dir    = Path(data_dir)
        self.image_paths = []

        for sub in ["real", "fake", "fake_ai"]:
            d = self.data_dir / sub
            if d.exists():
                found = sorted(d.glob("*.png"))
                self.image_paths += found
                print(f"[SimCLRDataset] {sub}: {len(found)} images")

        if not self.image_paths:
            raise FileNotFoundError(f"No images found in {data_dir}")
        print(f"[SimCLRDataset] Total: {len(self.image_paths)} for pretraining")

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img = cv2.imread(str(self.image_paths[idx]), cv2.IMREAD_GRAYSCALE)
        if img is None:
            img = np.zeros((224, 224), dtype=np.uint8)
        img = cv2.resize(img, (224, 224), interpolation=cv2.INTER_AREA)
        img = torch.tensor(img.astype("float32") / 255.0).unsqueeze(0)
        return random_augment_simclr(img), random_augment_simclr(img)


# ---------------------------------------------------------------------------
# Forgery Dataset
# ---------------------------------------------------------------------------

class ForgeryDataset(Dataset):
    """
    Loads real/fake images with pixel-level masks.

    Supports three forgery types:
        real/      label=0  mask=zeros
        fake/      label=1  traditional forgeries
        fake_ai/   label=1  AI-generated forgeries

    Split is reproducible — same seed gives same train/val split.
    Train and val datasets are created separately so augmentation
    flags do not interfere with each other.
    """

    def __init__(self,
                 data_dir:   str,
                 augment:    bool  = False,
                 split:      str   = "all",
                 val_ratio:  float = 0.2,
                 seed:       int   = 42,
                 include_ai: bool  = True):

        self.augment = augment
        data_dir     = Path(data_dir)

        real_dir    = data_dir / "real"
        fake_dir    = data_dir / "fake"
        mask_dir    = data_dir / "masks"
        fake_ai_dir = data_dir / "fake_ai"
        mask_ai_dir = data_dir / "masks_ai"

        all_samples = []

        if real_dir.exists():
            for f in sorted(real_dir.glob("*.png")):
                all_samples.append({"image_path": f, "mask_path": None,
                                    "label": 0, "type": "real"})

        if fake_dir.exists() and mask_dir.exists():
            for f in sorted(fake_dir.glob("*.png")):
                mp = mask_dir / f.name
                if mp.exists():
                    all_samples.append({"image_path": f, "mask_path": mp,
                                        "label": 1, "type": "traditional"})

        if include_ai and fake_ai_dir.exists() and mask_ai_dir.exists():
            for f in sorted(fake_ai_dir.glob("*.png")):
                mp = mask_ai_dir / f.name
                if mp.exists():
                    all_samples.append({"image_path": f, "mask_path": mp,
                                        "label": 1, "type": "ai_generated"})

        if not all_samples:
            raise RuntimeError(f"No samples found in {data_dir}")

        rng     = random.Random(seed)
        indices = list(range(len(all_samples)))
        rng.shuffle(indices)
        val_n   = int(len(indices) * val_ratio)
        val_idx = set(indices[:val_n])
        trn_idx = set(indices[val_n:])

        if split == "train":
            self.samples = [all_samples[i] for i in range(len(all_samples)) if i in trn_idx]
        elif split == "val":
            self.samples = [all_samples[i] for i in range(len(all_samples)) if i in val_idx]
        else:
            self.samples = all_samples

        counts = {}
        for s in self.samples:
            counts[s["type"]] = counts.get(s["type"], 0) + 1
        n_real = counts.get("real", 0)
        n_fake = sum(v for k, v in counts.items() if k != "real")
        print(f"[ForgeryDataset] split={split} | total={len(self.samples)} | "
              f"real={n_real} fake={n_fake} | augment={augment}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s   = self.samples[idx]
        img = cv2.imread(str(s["image_path"]), cv2.IMREAD_GRAYSCALE)
        if img is None:
            img = np.zeros((224, 224), dtype=np.uint8)
        img = cv2.resize(img, (224, 224), interpolation=cv2.INTER_AREA)
        img = torch.tensor(img.astype("float32") / 255.0).unsqueeze(0)

        if s["label"] == 0:
            mask = torch.zeros((1, 224, 224), dtype=torch.float32)
        else:
            m = cv2.imread(str(s["mask_path"]), cv2.IMREAD_GRAYSCALE)
            if m is None:
                m = np.zeros((224, 224), dtype=np.uint8)
            m    = cv2.resize(m, (224, 224), interpolation=cv2.INTER_NEAREST)
            mask = torch.tensor(m.astype("float32") / 255.0).unsqueeze(0)

        label = torch.tensor(s["label"], dtype=torch.long)

        if self.augment:
            img, mask = self._augment_pair(img, mask)

        return {"image": img, "mask": mask, "label": label}

    def _augment_pair(self, img, mask):
        if random.random() < 0.5:
            img = TF.hflip(img); mask = TF.hflip(mask)
        if random.random() < 0.3:
            img = TF.vflip(img); mask = TF.vflip(mask)
        if random.random() < 0.4:
            angle = random.uniform(-10, 10)
            img   = TF.rotate(img, angle)
            mask  = TF.rotate(mask, angle)
        if random.random() < 0.6:
            img = torch.clamp(img * random.uniform(0.8, 1.2), 0.0, 1.0)
        return img, mask
