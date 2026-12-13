import os, glob

# Map class folder names to numbers
CLASS_MAP = {
    "EOSINOPHIL": 0,
    "LYMPHOCYTE":  1,
    "MONOCYTE":    2,
    "NEUTROPHIL":  3
}

BASE = r"C:\Users\saisu\OneDrive\Desktop\blood_smear_analysis"

for split in ["train", "val", "test"]:
    img_dir   = os.path.join(BASE, "data", split, "images")
    label_dir = os.path.join(BASE, "data", split, "labels")
    os.makedirs(label_dir, exist_ok=True)

    images = glob.glob(img_dir + "\\*.jpg") + glob.glob(img_dir + "\\*.jpeg")
    count = 0

    for img_path in images:
        filename = os.path.basename(img_path)

        # Detect class from filename (Kaggle images are named like "EOSINOPHIL_0001.jpg")
        cls_id = None
        for cls_name, cls_num in CLASS_MAP.items():
            if cls_name in filename.upper():
                cls_id = cls_num
                break

        if cls_id is None:
            cls_id = 0  # default

        # Write label: class x_center y_center width height (normalized, full image = 1 object)
        label_path = os.path.join(label_dir, filename.replace(".jpg","").replace(".jpeg","") + ".txt")
        with open(label_path, "w") as f:
            f.write(f"{cls_id} 0.5 0.5 1.0 1.0\n")
        count += 1

    print(f"✅ Generated {count} labels for {split}")

print("\nDone! Labels ready.")