# anomaly_detection.py
import numpy as np
from sklearn.ensemble import IsolationForest
from skimage import measure, morphology
import cv2

class CellAnomalyDetector:
    """Detects morphological anomalies in blood cells."""

    def __init__(self, contamination=0.05):
        self.iso_forest = IsolationForest(contamination=contamination, random_state=42)
        self.is_fitted = False

    def extract_morphology_features(self, cell_image: np.ndarray) -> dict:
        """Extract shape and texture features from a single cell image."""
        gray = cv2.cvtColor(cell_image, cv2.COLOR_BGR2GRAY) if len(cell_image.shape) == 3 else cell_image
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        binary = morphology.remove_small_objects(binary.astype(bool), min_size=50)

        props = measure.regionprops(binary.astype(int))
        if not props:
            return {k: 0 for k in ["area", "eccentricity", "solidity", "perimeter", "circularity", "entropy"]}

        p = props[0]
        perimeter = p.perimeter if p.perimeter > 0 else 1
        circularity = (4 * np.pi * p.area) / (perimeter ** 2)

        # Texture: entropy
        from skimage.measure import shannon_entropy
        entropy = shannon_entropy(gray)

        return {
            "area":        p.area,
            "eccentricity": p.eccentricity,
            "solidity":    p.solidity,
            "perimeter":   perimeter,
            "circularity": circularity,
            "entropy":     entropy
        }

    def fit(self, cell_images: list):
        """Train isolation forest on normal cell features."""
        features = [list(self.extract_morphology_features(img).values()) for img in cell_images]
        self.iso_forest.fit(features)
        self.is_fitted = True
        print("✅ Anomaly detector trained")

    def predict(self, cell_image: np.ndarray) -> dict:
        """Returns anomaly score and flag for a single cell."""
        feats = self.extract_morphology_features(cell_image)
        feat_vec = np.array(list(feats.values())).reshape(1, -1)
        score = self.iso_forest.score_samples(feat_vec)[0]
        is_anomaly = self.iso_forest.predict(feat_vec)[0] == -1

        # Rule-based checks
        flags = []
        if feats["eccentricity"] > 0.9:   flags.append("Elongated (possible sickle cell)")
        if feats["circularity"] < 0.6:     flags.append("Irregular shape")
        if feats["solidity"] < 0.85:       flags.append("Fragmented cell")
        if feats["area"] < 500:            flags.append("Microcyte (small RBC)")
        if feats["area"] > 5000:           flags.append("Macrocyte (large RBC)")

        return {
            "anomaly_score": round(score, 4),
            "is_anomaly": is_anomaly,
            "flags": flags,
            "features": feats
        }

# Example usage
detector = CellAnomalyDetector()
# detector.fit(normal_cell_images)  # pass list of cv2 images
# result = detector.predict(cell_img)
# print(result)