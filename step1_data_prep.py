"""
=============================================================
STEP 1 — DATA PREPARATION & AUGMENTATION
=============================================================
Purpose : Organise raw product images, generate synthetic
          expiry-date samples, apply augmentations so the
          model sees varied lighting / angles / blur.

Run     : python step1_data_prep.py
Output  : data/augmented/  — ready for YOLO training
=============================================================
"""

import os
import cv2
import numpy as np
import random
import json
import shutil
from pathlib import Path
from datetime import datetime, timedelta
from PIL import Image, ImageDraw, ImageFont


# ── Config ────────────────────────────────────────────────

RAW_DIR       = Path("data/raw")
AUG_DIR       = Path("data/augmented")
LABELS_DIR    = Path("data/labels")
SYNTH_DIR     = Path("data/synthetic")

IMG_SIZE      = 640          # YOLO standard
N_SYNTH       = 500          # synthetic samples to generate
AUG_PER_IMAGE = 5            # augmentations per real image

# Common Indian product expiry formats
DATE_FORMATS = [
    "%m/%Y", "%d/%m/%Y", "%b %Y", "%d %b %Y",
    "%Y-%m-%d", "%m-%Y", "%d-%m-%Y",
]
EXPIRY_PREFIXES = ["EXP", "EXPIRY", "USE BY", "BEST BY", "BB", "MFG"]


# ── Directory setup ───────────────────────────────────────

def setup_dirs():
    for d in [RAW_DIR, AUG_DIR, LABELS_DIR, SYNTH_DIR,
              AUG_DIR / "images/train", AUG_DIR / "images/val",
              AUG_DIR / "labels/train", AUG_DIR / "labels/val"]:
        d.mkdir(parents=True, exist_ok=True)
    print("[OK] Directories ready")


# ── Augmentation pipeline ─────────────────────────────────

class Augmenter:
    """
    Applies realistic distortions seen on product packaging:
    - brightness/contrast shift (shelf lighting varies)
    - gaussian blur (camera shake or macro focus)
    - perspective warp (angle shot)
    - salt-and-pepper noise (low-res cameras)
    - JPEG compression artifacts
    """

    def __call__(self, img: np.ndarray) -> list:
        results = []
        results.append(self._brightness(img))
        results.append(self._blur(img))
        results.append(self._perspective(img))
        results.append(self._noise(img))
        results.append(self._compress(img))
        return results

    def _brightness(self, img):
        factor = random.uniform(0.5, 1.6)
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[..., 2] = np.clip(hsv[..., 2] * factor, 0, 255)
        return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

    def _blur(self, img):
        k = random.choice([3, 5, 7])
        return cv2.GaussianBlur(img, (k, k), 0)

    def _perspective(self, img):
        h, w = img.shape[:2]
        margin = int(min(h, w) * 0.1)
        src = np.float32([[0,0],[w,0],[w,h],[0,h]])
        dst = np.float32([
            [random.randint(0, margin), random.randint(0, margin)],
            [w - random.randint(0, margin), random.randint(0, margin)],
            [w - random.randint(0, margin), h - random.randint(0, margin)],
            [random.randint(0, margin), h - random.randint(0, margin)],
        ])
        M = cv2.getPerspectiveTransform(src, dst)
        return cv2.warpPerspective(img, M, (w, h))

    def _noise(self, img):
        out = img.copy()
        n = int(img.size * 0.003)
        coords = [np.random.randint(0, i-1, n) for i in img.shape[:2]]
        out[coords[0], coords[1]] = random.choice([0, 255])
        return out

    def _compress(self, img):
        q = random.randint(40, 85)
        _, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])
        return cv2.imdecode(buf, cv2.IMREAD_COLOR)


# ── Synthetic data generator ──────────────────────────────

class SyntheticGenerator:
    """
    Creates fake product label patches with printed expiry dates.
    This supplements real data so the model learns from diverse fonts.
    """

    FONTS = [
        cv2.FONT_HERSHEY_SIMPLEX,
        cv2.FONT_HERSHEY_DUPLEX,
        cv2.FONT_HERSHEY_COMPLEX,
        cv2.FONT_HERSHEY_TRIPLEX,
    ]
    BG_COLORS = [
        (255,255,255), (240,240,240), (220,220,200),
        (200,220,240), (255,240,200), (230,255,230),
    ]
    TEXT_COLORS = [
        (0,0,0), (20,20,80), (80,20,20), (0,60,0),
    ]

    def make(self, n=500, out_dir=SYNTH_DIR):
        out_dir = Path(out_dir)
        (out_dir / "images").mkdir(parents=True, exist_ok=True)
        (out_dir / "labels").mkdir(parents=True, exist_ok=True)
        records = []

        for i in range(n):
            img, bbox, date_str = self._render_one()
            fname = f"synth_{i:04d}.jpg"
            cv2.imwrite(str(out_dir / "images" / fname), img)

            # YOLO format label: class cx cy w h (normalised)
            h, w = img.shape[:2]
            x1,y1,x2,y2 = bbox
            cx = (x1+x2)/2/w; cy = (y1+y2)/2/h
            bw = (x2-x1)/w;   bh = (y2-y1)/h
            lbl = f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}"

            label_path = out_dir / "labels" / fname.replace(".jpg",".txt")
            label_path.write_text(lbl)
            records.append({"file": fname, "date": date_str, "bbox": list(bbox)})

            if i % 100 == 0:
                print(f"  Synthetic: {i}/{n}")

        (out_dir / "manifest.json").write_text(json.dumps(records, indent=2))
        print(f"[OK] {n} synthetic images saved → {out_dir}")

    def _render_one(self):
        W, H = random.randint(300,640), random.randint(100,300)
        bg = random.choice(self.BG_COLORS)
        img = np.full((H, W, 3), bg, dtype=np.uint8)

        # Add some texture lines like packaging
        for _ in range(random.randint(0,4)):
            x = random.randint(0,W); c = tuple(int(v*0.88) for v in bg)
            cv2.line(img, (x,0), (x,H), c, random.randint(1,3))

        # Random date
        days_offset = random.randint(-365, 730)
        date = datetime.today() + timedelta(days=days_offset)
        fmt = random.choice(DATE_FORMATS)
        try:
            date_str = date.strftime(fmt)
        except Exception:
            date_str = date.strftime("%m/%Y")

        prefix = random.choice(EXPIRY_PREFIXES + [""])
        text = (f"{prefix} {date_str}").strip()

        # Draw text
        font = random.choice(self.FONTS)
        scale = random.uniform(0.6, 1.4)
        color = random.choice(self.TEXT_COLORS)
        thickness = random.choice([1,2])

        (tw, th), _ = cv2.getTextSize(text, font, scale, thickness)
        x = random.randint(10, max(11, W - tw - 10))
        y = random.randint(th+10, max(th+11, H - 10))

        cv2.putText(img, text, (x, y), font, scale, color, thickness, cv2.LINE_AA)

        bbox = (x-4, y-th-4, x+tw+4, y+4)
        return img, bbox, date_str


# ── Real image processor ──────────────────────────────────

def process_real_images():
    """
    Augments images placed in data/raw/.
    Expects YOLO label files in data/labels/ with same stem names.
    """
    raw_imgs = list(RAW_DIR.glob("*.jpg")) + list(RAW_DIR.glob("*.png"))
    if not raw_imgs:
        print("[WARN] No images found in data/raw/ — skipping real augmentation")
        print("       Place product images there and matching labels in data/labels/")
        return

    aug = Augmenter()
    all_files = []

    for img_path in raw_imgs:
        img = cv2.imread(str(img_path))
        if img is None: continue

        label_path = LABELS_DIR / (img_path.stem + ".txt")
        if not label_path.exists():
            print(f"  [SKIP] No label for {img_path.name}")
            continue

        label_text = label_path.read_text()
        augmented = aug(img)

        for j, aug_img in enumerate(augmented):
            out_name = f"{img_path.stem}_aug{j}.jpg"
            split = "train" if random.random() < 0.8 else "val"
            cv2.imwrite(str(AUG_DIR / "images" / split / out_name), aug_img)
            (AUG_DIR / "labels" / split / out_name.replace(".jpg",".txt")
             ).write_text(label_text)
            all_files.append(out_name)

    print(f"[OK] {len(all_files)} augmented images from {len(raw_imgs)} real images")


# ── YOLO dataset.yaml ─────────────────────────────────────

def write_dataset_yaml():
    yaml_content = f"""# YOLO dataset config — Expiry Date Detection
path: {AUG_DIR.resolve()}
train: images/train
val:   images/val

nc: 1
names: ['expiry_date']
"""
    (AUG_DIR / "dataset.yaml").write_text(yaml_content)
    print(f"[OK] dataset.yaml written → {AUG_DIR / 'dataset.yaml'}")


# ── Copy synthetic to augmented dataset ──────────────────

def merge_synthetic():
    for split in ["train", "val"]:
        imgs = list((SYNTH_DIR / "images").glob("*.jpg"))
        cut  = int(len(imgs) * 0.8)
        batch = imgs[:cut] if split == "train" else imgs[cut:]

        for src in batch:
            dst = AUG_DIR / "images" / split / src.name
            lbl_src = SYNTH_DIR / "labels" / src.with_suffix(".txt").name
            lbl_dst = AUG_DIR / "labels" / split / src.with_suffix(".txt").name
            shutil.copy2(src, dst)
            if lbl_src.exists(): shutil.copy2(lbl_src, lbl_dst)

    print(f"[OK] Synthetic images merged into augmented dataset")


# ── Main ──────────────────────────────────────────────────

if __name__ == "__main__":
    print("\n" + "="*55)
    print("  STEP 1 — DATA PREPARATION")
    print("="*55)

    setup_dirs()

    print("\n[1/3] Generating synthetic samples...")
    gen = SyntheticGenerator()
    gen.make(n=N_SYNTH, out_dir=SYNTH_DIR)

    print("\n[2/3] Augmenting real images (if any)...")
    process_real_images()

    print("\n[3/3] Merging datasets & writing YOLO config...")
    merge_synthetic()
    write_dataset_yaml()

    # Summary
    train_count = len(list((AUG_DIR/"images/train").glob("*.jpg")))
    val_count   = len(list((AUG_DIR/"images/val").glob("*.jpg")))
    print(f"\n[DONE] Dataset ready:")
    print(f"       Train : {train_count} images")
    print(f"       Val   : {val_count} images")
    print(f"\n  Next step → python step2_train_model.py")
