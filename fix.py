"""
fix_labels.py — Fixes incorrect YOLO labels
The previous label generator defaulted everything to class 0 (EOSINOPHIL)
This script regenerates correct labels from the cells/ folder structure

Run: python fix_labels.py
"""

import os
import glob
import shutil
import random
from pathlib import Path

BASE      = r"C:\Users\saisu\OneDrive\Desktop\blood_smear_analysis"
DATA      = os.path.join(BASE, "data")
CELLS_DIR = os.path.join(DATA, "cells")   # data/cells/train/NEUTROPHIL/*.jpg

CLASS_MAP = {
    "EOSINOPHIL": 0,
    "LYMPHOCYTE":  1,
    "MONOCYTE":    2,
    "NEUTROPHIL":  3,
}

print("=" * 60)
print("BLOOD SMEAR — LABEL FIXER")
print("=" * 60)

# ── STEP 1: Collect all images per class from cells/ folder ───────
print("\nStep 1: Scanning cells/ folder for images per class...")

class_images = {cls: [] for cls in CLASS_MAP}

for cls_name in CLASS_MAP:
    for split in ["train", "val", "test"]:
        folder = os.path.join(CELLS_DIR, split, cls_name)
        if not os.path.exists(folder):
            # Also try uppercase/lowercase variants
            for variant in [cls_name.upper(), cls_name.lower(), cls_name.title()]:
                folder = os.path.join(CELLS_DIR, split, variant)
                if os.path.exists(folder):
                    break
        if os.path.exists(folder):
            imgs = (glob.glob(folder + "/*.jpg") +
                    glob.glob(folder + "/*.jpeg") +
                    glob.glob(folder + "/*.png"))
            class_images[cls_name].extend(imgs)
            print(f"  {cls_name:12s} / {split:5s}: {len(imgs)} images")

total = sum(len(v) for v in class_images.values())
print(f"\nTotal class-labeled images found: {total}")

if total == 0:
    print("\n❌ No class-organized images found in data/cells/")
    print("   Trying to find images directly in data/train/images/...")

    # Fallback: find images by filename prefix
    for split in ["train", "val", "test"]:
        img_dir = os.path.join(DATA, split, "images")
        if not os.path.exists(img_dir):
            continue
        for fname in os.listdir(img_dir):
            upper = fname.upper()
            for cls_name in CLASS_MAP:
                if cls_name in upper:
                    class_images[cls_name].append(os.path.join(img_dir, fname))
                    break

    total = sum(len(v) for v in class_images.values())
    print(f"  Found by filename: {total} images")

if total == 0:
    print("\n❌ Still no images found.")
    print("   Your Kaggle dataset folder structure should look like:")
    print("   data/cells/train/NEUTROPHIL/*.jpg")
    print("   data/cells/train/LYMPHOCYTE/*.jpg")
    print("   data/cells/train/EOSINOPHIL/*.jpg")
    print("   data/cells/train/MONOCYTE/*.jpg")
    exit()

# ── STEP 2: Rebuild train/val/test splits with correct labels ─────
print("\nStep 2: Rebuilding splits with correct class labels...")

for split in ["train", "val", "test"]:
    img_dir = os.path.join(DATA, split, "images")
    lbl_dir = os.path.join(DATA, split, "labels")
    os.makedirs(img_dir, exist_ok=True)
    os.makedirs(lbl_dir, exist_ok=True)
    # Clear old files
    for f in os.listdir(img_dir):
        try: os.remove(os.path.join(img_dir, f))
        except: pass
    for f in os.listdir(lbl_dir):
        try: os.remove(os.path.join(lbl_dir, f))
        except: pass

total_copied = {"train": 0, "val": 0, "test": 0}

for cls_name, cls_id in CLASS_MAP.items():
    imgs = class_images[cls_name]
    if not imgs:
        print(f"  ⚠️  {cls_name}: 0 images — skipping")
        continue

    random.shuffle(imgs)
    n     = len(imgs)
    t_end = int(n * 0.70)
    v_end = int(n * 0.90)

    splits_data = {
        "train": imgs[:t_end],
        "val":   imgs[t_end:v_end],
        "test":  imgs[v_end:],
    }

    for split_name, split_imgs in splits_data.items():
        img_dir = os.path.join(DATA, split_name, "images")
        lbl_dir = os.path.join(DATA, split_name, "labels")

        for src_path in split_imgs:
            fname = Path(src_path).stem
            ext   = Path(src_path).suffix

            # Unique filename: CLASS_originalname.jpg
            dst_name = f"{cls_name}_{fname}{ext}"
            dst_img  = os.path.join(img_dir, dst_name)
            dst_lbl  = os.path.join(lbl_dir, f"{cls_name}_{fname}.txt")

            try:
                shutil.copy2(src_path, dst_img)
                # YOLO label: class_id cx cy w h (full image = one centered object)
                with open(dst_lbl, "w") as f:
                    f.write(f"{cls_id} 0.5 0.5 1.0 1.0\n")
                total_copied[split_name] += 1
            except Exception as e:
                pass

print(f"\n  ✅ train : {total_copied['train']} images + labels")
print(f"  ✅ val   : {total_copied['val']} images + labels")
print(f"  ✅ test  : {total_copied['test']} images + labels")

# ── STEP 3: Verify class balance ──────────────────────────────────
print("\nStep 3: Verifying class balance in train set...")

train_img_dir = os.path.join(DATA, "train", "images")
class_counts  = {cls: 0 for cls in CLASS_MAP}

for fname in os.listdir(train_img_dir):
    for cls_name in CLASS_MAP:
        if fname.startswith(cls_name + "_"):
            class_counts[cls_name] += 1
            break

print("\n  Class distribution in train/images:")
for cls, cnt in class_counts.items():
    bar   = "█" * min(cnt // 10, 40)
    print(f"  {cls:12s}: {cnt:5d}  {bar}")

# Check for imbalance
counts = list(class_counts.values())
if max(counts) > 0 and min(counts) > 0:
    ratio = max(counts) / min(counts)
    if ratio > 3:
        print(f"\n  ⚠️  Class imbalance detected (ratio {ratio:.1f}x)")
        print("  Consider adding more images for underrepresented classes.")
    else:
        print(f"\n  ✅ Class balance looks good (ratio {ratio:.1f}x)")

# ── STEP 4: Recreate YAML ─────────────────────────────────────────
print("\nStep 4: Recreating blood_cell_dataset.yaml...")

yaml_content = f"""path: {DATA.replace(chr(92), '/')}
train: train/images
val: val/images
test: test/images
nc: 4
names:
  0: EOSINOPHIL
  1: LYMPHOCYTE
  2: MONOCYTE
  3: NEUTROPHIL
"""

yaml_path = os.path.join(BASE, "blood_cell_dataset.yaml")
with open(yaml_path, "w") as f:
    f.write(yaml_content)
print(f"  ✅ YAML saved: {yaml_path}")

# ── SUMMARY ───────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("SUMMARY")
print("=" * 60)
grand_total = sum(total_copied.values())
if grand_total > 0:
    print(f"✅ {grand_total} images correctly labeled and organized")
    print(f"\nNow retrain your detector:")
    print(f"  python train_detector.py")
    print(f"\nThis will fix the EOSINOPHIL=100% bug permanently.")
else:
    print("❌ No images were copied. Check your data/cells/ folder structure.")
    print("\nExpected structure:")
    print("  data/cells/train/EOSINOPHIL/*.jpg")
    print("  data/cells/train/LYMPHOCYTE/*.jpg")
    print("  data/cells/train/MONOCYTE/*.jpg")
    print("  data/cells/train/NEUTROPHIL/*.jpg")