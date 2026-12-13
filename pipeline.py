import cv2
import json
import torch
import numpy as np
from ultralytics import YOLO
from torchvision import transforms
from PIL import Image
from pathlib import Path
from datetime import datetime
from anomaly_detection import CellAnomalyDetector

import os
import sys

# ── Paths — update if your model saved to different folder ────────
DETECTOR_PATH   = "runs/detect/blood_detector7/weights/best.pt"
CLASSIFIER_PATH = "models/classifier.pth"

CELL_CLASSES = ["EOSINOPHIL", "LYMPHOCYTE", "MONOCYTE", "NEUTROPHIL"]

class BloodSmearPipeline:
    def __init__(self):
        # ── Check models exist before loading ─────────────────────
        if not os.path.exists(DETECTOR_PATH):
            print(f"❌ Detector model not found: {DETECTOR_PATH}")
            print("   Run: python train_detector.py first")
            sys.exit(1)

        print("Loading detector...")
        self.detector = YOLO(DETECTOR_PATH)

        # Classifier is optional — skip if not trained yet
        self.classifier = None
        if os.path.exists(CLASSIFIER_PATH):
            print("Loading classifier...")
            from classifier import build_classifier, CLASSES
            self.clf_classes = CLASSES
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            self.classifier = build_classifier(num_classes=len(CLASSES)).to(device)
            self.classifier.load_state_dict(
                torch.load(CLASSIFIER_PATH, map_location=device))
            self.classifier.eval()
            self.device = device
            self.transform = transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(
                    [0.485, 0.456, 0.406],
                    [0.229, 0.224, 0.225])
            ])
        else:
            print("⚠️  Classifier not found — skipping WBC subtype classification")
            print("   Run: python classifier.py to enable it")

        # Anomaly detector
        self.anomaly = CellAnomalyDetector()
        print("✅ Pipeline ready!")

    def classify_cell(self, crop):
        if self.classifier is None:
            return "Unknown"
        pil = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
        t   = self.transform(pil).unsqueeze(0).to(self.device)
        with torch.no_grad():
            idx = self.classifier(t).argmax(1).item()
        return self.clf_classes[idx]

    def analyze(self, image_path):
        if not os.path.exists(image_path):
            print(f"❌ Image not found: {image_path}")
            sys.exit(1)

        print(f"\n🔬 Analyzing: {image_path}")

        # Load image
        orig = cv2.imread(image_path)
        if orig is None:
            print(f"❌ Cannot read image: {image_path}")
            sys.exit(1)

        # Run YOLO detection
        print("Running cell detection...")
        results   = self.detector(image_path, conf=0.25)[0]
        boxes     = results.boxes
        print(f"   Found {len(boxes)} cells")

        counts    = {c: 0 for c in CELL_CLASSES}
        anomalies = []
        annotated = orig.copy()

        for box in boxes:
            cls_id   = int(box.cls[0])
            cls_name = CELL_CLASSES[cls_id] if cls_id < len(CELL_CLASSES) else "UNKNOWN"
            conf     = float(box.conf[0])
            x1, y1, x2, y2 = map(int, box.xyxy[0])

            if cls_name in counts:
                counts[cls_name] += 1

            crop  = orig[y1:y2, x1:x2]
            color = (0, 255, 0)  # green = normal

            if crop.size > 0:
                # Classify WBC subtype
                subtype = ""
                if cls_name in ["LYMPHOCYTE", "MONOCYTE", "EOSINOPHIL", "NEUTROPHIL"]:
                    subtype = self.classify_cell(crop)

                # Check for anomalies
                try:
                    anom = self.anomaly.predict(crop)
                    if anom["is_anomaly"] or anom["flags"]:
                        color = (0, 0, 255)  # red = anomaly
                        anomalies.append({
                            "type":  cls_name,
                            "flags": anom["flags"],
                            "score": anom["anomaly_score"]
                        })
                except Exception:
                    pass

                # Draw box and label
                label = f"{cls_name} {conf:.2f}"
                if subtype and subtype != "Unknown":
                    label = f"{subtype} {conf:.2f}"

                cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
                cv2.putText(annotated, label, (x1, y1 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)

        # Build alerts
        alerts = []
        if counts.get("LYMPHOCYTE", 0) > counts.get("NEUTROPHIL", 0) * 2:
            alerts.append("⚠️  High lymphocyte ratio — possible viral infection")
        for a in anomalies:
            for flag in a.get("flags", []):
                alerts.append(f"⚠️  {a['type']}: {flag}")

        report = {
            "timestamp":  datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "image":      image_path,
            "cells_found": sum(counts.values()),
            "cell_counts": counts,
            "anomalies":  len(anomalies),
            "alerts":     alerts,
            "result":     "REVIEW NEEDED" if alerts else "Normal"
        }

        # Save annotated image
        os.makedirs("outputs", exist_ok=True)
        out_path = f"outputs/result_{Path(image_path).stem}.jpg"
        cv2.imwrite(out_path, annotated)

        # Print report
        print("\n" + "=" * 50)
        print("📋 ANALYSIS REPORT")
        print("=" * 50)
        print(json.dumps(report, indent=2))
        print(f"\n✅ Annotated image saved: {out_path}")

        return report


if __name__ == "__main__":
    # Get image path from command line or use first test image
    if len(sys.argv) > 1:
        img_path = sys.argv[1]
    else:
        # Auto-find a test image
        img_path = None
        for folder in ["data/test/images", "data/val/images", "data/train/images"]:
            imgs = [f for f in os.listdir(folder)
        if f.lower().endswith((".jpg", ".jpeg", ".png"))
        and not f.startswith(".")        # skip hidden files
        and not f.startswith(".trashed") # skip trash files
        and not f.startswith("_")]       # skip system files
        if imgs:
         img_path = os.path.join(folder, imgs[0])

        if img_path is None:
            print("❌ No test image found.")
            print("Usage: python pipeline.py your_image.jpg")
            sys.exit(1)

    pipeline = BloodSmearPipeline()
    pipeline.analyze(img_path)