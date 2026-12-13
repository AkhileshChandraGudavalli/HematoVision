import torch
import torch.nn as nn
from torchvision import models, transforms
from torch.utils.data import DataLoader, Dataset
from PIL import Image
import os

CLASSES = [
    "Neutrophil", "Eosinophil", "Basophil",
    "Lymphocyte", "Monocyte", "Erythrocyte",
    "Platelet", "Blast", "Erythroblast"
]

class CellDataset(Dataset):
    def __init__(self, root, transform=None):
        self.data = []
        self.transform = transform
        for i, cls in enumerate(CLASSES):
            d = os.path.join(root, cls)
            if not os.path.exists(d):
                continue
            for f in os.listdir(d):
                if f.lower().endswith((".jpg", ".jpeg", ".png")):
                    self.data.append((os.path.join(d, f), i))
        print(f"  Dataset loaded: {len(self.data)} images from {root}")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, i):
        path, label = self.data[i]
        img = Image.open(path).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, label


def build_classifier(num_classes=9):
    model = models.resnet50(pretrained=True)
    model.fc = nn.Sequential(
        nn.Dropout(0.3),
        nn.Linear(model.fc.in_features, num_classes)
    )
    return model


def train_classifier(data_dir="data/cells", epochs=30):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    tf_train = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225])
    ])
    tf_val = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225])
    ])

    train_ds = CellDataset(os.path.join(data_dir, "train"), tf_train)
    val_ds   = CellDataset(os.path.join(data_dir, "val"),   tf_val)

    if len(train_ds) == 0:
        print("ERROR: No training images found!")
        print(f"Check that images exist in: {data_dir}/train/ClassName/")
        return

    # ✅ FIX: num_workers=0 on Windows to avoid multiprocessing error
    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True,  num_workers=0)
    val_loader   = DataLoader(val_ds,   batch_size=32, shuffle=False, num_workers=0)

    model     = build_classifier(num_classes=len(CLASSES)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.CrossEntropyLoss()

    os.makedirs("models", exist_ok=True)
    best_acc = 0.0

    for epoch in range(epochs):
        # ── Train ──────────────────────────────────────────
        model.train()
        train_loss = correct = total = 0
        for imgs, labels in train_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(imgs)
            loss    = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
            correct    += (outputs.argmax(1) == labels).sum().item()
            total      += labels.size(0)
        scheduler.step()

        # ── Validate ────────────────────────────────────────
        model.eval()
        val_correct = val_total = 0
        with torch.no_grad():
            for imgs, labels in val_loader:
                imgs, labels = imgs.to(device), labels.to(device)
                val_correct += (model(imgs).argmax(1) == labels).sum().item()
                val_total   += labels.size(0)

        train_acc = correct / total if total > 0 else 0
        val_acc   = val_correct / val_total if val_total > 0 else 0

        print(f"Epoch {epoch+1:02d}/{epochs} | "
              f"Loss: {train_loss/len(train_loader):.4f} | "
              f"Train Acc: {train_acc:.4f} | "
              f"Val Acc: {val_acc:.4f}")

        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), "models/classifier.pth")
            print(f"  💾 Best model saved! (val_acc={val_acc:.4f})")

    print(f"\n✅ Training complete. Best Val Acc: {best_acc:.4f}")
    print("Model saved to: models/classifier.pth")


# ✅ FIX: Must have this on Windows
if __name__ == "__main__":
    train_classifier("data/cells", epochs=30)