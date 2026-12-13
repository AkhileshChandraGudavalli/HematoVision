"""
train_detector.py — Improved training with proper augmentation and settings
Run: python train_detector.py
"""

from ultralytics import YOLO
import os
import yaml
import glob

BASE = r"C:\Users\saisu\OneDrive\Desktop\blood_smear_analysis"

def check_label_quality():
    """Check that labels have correct class distribution."""
    DATA      = os.path.join(BASE, "data")
    train_lbl = os.path.join(DATA, "train", "labels")

    if not os.path.exists(train_lbl):
        return False, "Labels folder missing"

    class_counts = {0:0, 1:0, 2:0, 3:0}
    CLASS_NAMES  = {0:"EOSINOPHIL", 1:"LYMPHOCYTE", 2:"MONOCYTE", 3:"NEUTROPHIL"}

    for lbl_file in glob.glob(train_lbl + "/*.txt"):
        with open(lbl_file) as f:
            for line in f:
                parts = line.strip().split()
                if parts:
                    cls_id = int(parts[0])
                    if cls_id in class_counts:
                        class_counts[cls_id] += 1

    total = sum(class_counts.values())
    if total == 0:
        return False, "No labels found"

    print("\nLabel distribution check:")
    issues = []
    for cls_id, cnt in class_counts.items():
        pct = (cnt / total) * 100
        bar = "█" * int(pct / 2)
        print(f"  {CLASS_NAMES[cls_id]:12s}: {cnt:5d} ({pct:.1f}%)  {bar}")
        if pct > 90:
            issues.append(f"{CLASS_NAMES[cls_id]} dominates at {pct:.1f}% — labels are wrong!")

    if issues:
        return False, "\n".join(issues)

    return True, "Labels look balanced ✅"


def create_yaml():
    DATA = os.path.join(BASE, "data")
    config = {
        "path":  DATA.replace("\\", "/"),
        "train": "train/images",
        "val":   "val/images",
        "test":  "test/images",
        "nc":    4,
        "names": {0:"EOSINOPHIL", 1:"LYMPHOCYTE", 2:"MONOCYTE", 3:"NEUTROPHIL"},
    }
    path = os.path.join(BASE, "blood_cell_dataset.yaml")
    with open(path, "w") as f:
        yaml.dump(config, f, default_flow_style=False)
    print(f"✅ YAML created: {path}")
    return path


def train():
    print("=" * 60)
    print("BLOOD SMEAR DETECTOR — IMPROVED TRAINING")
    print("=" * 60)

    # Check label quality first
    print("\nChecking label quality...")
    ok, msg = check_label_quality()
    print(f"\n{msg}")

    if not ok:
        print("\n❌ Label quality check FAILED.")
        print("Run this first:  python fix_labels.py")
        print("Then retrain.")
        return

    yaml_path = create_yaml()

    print("\nStarting training with improved settings...")
    print("(This takes 30–90 minutes on CPU)\n")

    model   = YOLO("yolo11n.pt")
    results = model.train(
        data       = yaml_path,
        epochs     = 100,          # more epochs = better accuracy
        imgsz      = 640,
        batch      = 8,
        name       = "blood_detector_v2",
        patience   = 20,           # more patience before early stop
        save       = True,
        workers    = 0,            # Windows fix
        device     = "cpu",
        exist_ok   = True,

        # ── Augmentation (makes model generalize better) ──
        hsv_h      = 0.015,        # hue variation
        hsv_s      = 0.5,          # saturation variation
        hsv_v      = 0.3,          # brightness variation
        degrees    = 10.0,         # rotation
        translate  = 0.1,          # translation
        scale      = 0.3,          # scale variation
        flipud     = 0.3,          # vertical flip
        fliplr     = 0.5,          # horizontal flip
        mosaic     = 0.8,          # mosaic augmentation
        mixup      = 0.1,          # mixup augmentation

        # ── Learning rate ─────────────────────────────────
        lr0        = 0.01,
        lrf        = 0.001,
        warmup_epochs = 5.0,

        # ── Output ────────────────────────────────────────
        plots      = True,
        save_period= 10,           # save checkpoint every 10 epochs
    )

    # Find saved model
    best = os.path.join(BASE, "runs", "detect", "blood_detector_v2", "weights", "best.pt")
    if os.path.exists(best):
        print(f"\n✅ Training complete!")
        print(f"✅ Best model: {best}")
        print(f"\nUpdate DETECTOR_PATH in app.py to:")
        print(f"  runs/detect/blood_detector_v2/weights/best.pt")
    else:
        # Search for it
        for root, dirs, files in os.walk(os.path.join(BASE, "runs")):
            for f in files:
                if f == "best.pt":
                    print(f"✅ Model saved: {os.path.join(root, f)}")


if __name__ == "__main__":
    train()