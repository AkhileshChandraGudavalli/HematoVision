import cv2, numpy as np
from pathlib import Path

class BloodSmearPreprocessor:
    def __init__(self, target_size=(640, 640)):
        self.target_size = target_size

    def stain_normalize(self, img):
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        l = clahe.apply(l)
        return cv2.cvtColor(cv2.merge([l,a,b]), cv2.COLOR_LAB2BGR)

    def process(self, path):
        img = cv2.imread(path)
        img = self.stain_normalize(img)
        img = cv2.fastNlMeansDenoisingColored(img,None,10,10,7,21)
        return cv2.resize(img, self.target_size)

    def process_batch(self, in_dir, out_dir):
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        imgs = list(Path(in_dir).rglob('*.jpg'))
        imgs += list(Path(in_dir).rglob('*.png'))
        for p in imgs:
            out = self.process(str(p))
            cv2.imwrite(str(Path(out_dir)/p.name), out)
        print(f'Preprocessed {len(imgs)} images')

if __name__ == '__main__':
    p = BloodSmearPreprocessor()
    p.process_batch('data/train/images', 'data/train/preprocessed')
    p.process_batch('data/val/images',   'data/val/preprocessed')

