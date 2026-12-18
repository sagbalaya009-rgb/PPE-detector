from pathlib import Path
from PIL import Image, ImageOps
import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from collections import Counter
import time

torch.manual_seed(42)

DATASET = Path("datasets/raw/construction-ppe/construction-ppe")
DEVICE = torch.device("cuda")
IMAGE_SIZE = 64
BATCH_SIZE = 16
EPOCHS = 5

CLASSES = ["helmet", "no_helmet"]

# ====================================
# DATASET
# ====================================

class HelmetDataset(Dataset):

    def __init__(self, split):

        self.samples = []

        images = DATASET / "images" / split
        labels = DATASET / "labels" / split

        for image_path in sorted(images.glob("*.jpg")):

            label_path = labels / (image_path.stem + ".txt")

            for line in label_path.read_text().splitlines():

                if not line.strip():
                    continue

                class_id, x, y, w, h = map(float, line.split())

                if class_id in (0, 6):

                    target = 0 if class_id == 0 else 1

                    self.samples.append(
                        (image_path, x, y, w, h, target)
                    )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):

        path, x, y, w, h, target = self.samples[index]

        with Image.open(path) as original:
            image = original.convert("RGB")

        width, height = image.size

        left = max(0, int((x - w / 2) * width))
        top = max(0, int((y - h / 2) * height))
        right = min(width, int(np.ceil((x + w / 2) * width)))
        bottom = min(height, int(np.ceil((y + h / 2) * height)))

        crop = image.crop((left, top, right, bottom))

        crop = ImageOps.pad(
            crop,
            (IMAGE_SIZE, IMAGE_SIZE),
            method=Image.Resampling.BILINEAR,
            color=(114, 114, 114)
        )

        pixels = np.array(crop, dtype=np.float32) / 255.0

        tensor = torch.from_numpy(pixels).permute(2, 0, 1)

        return tensor, target


# ====================================
# OUR CUSTOM CNN ARCHITECTURE
# ====================================

class HelmetCNN(nn.Module):

    def __init__(self):

        super().__init__()

        self.network = nn.Sequential(

            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.AdaptiveAvgPool2d((4, 4)),
            nn.Flatten(),

            nn.Linear(64 * 4 * 4, 32),
            nn.ReLU(),

            nn.Linear(32, 2)
        )

    def forward(self, x):
        return self.network(x)


# ====================================
# PREPARE TRAINING
# ====================================

train_data = HelmetDataset("train")
val_data = HelmetDataset("val")

train_loader = DataLoader(
    train_data,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)

val_loader = DataLoader(
    val_data,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

model = HelmetCNN().to(DEVICE)

loss_function = nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(
    model.parameters(), lr=0.001
)

parameters = sum(
    p.numel() for p in model.parameters()
)

print("=" * 65)
print("PPE DETECTOR - FIRST CNN")
print("=" * 65)

print("GPU:", torch.cuda.get_device_name(0))
print("Training samples:", len(train_data))
print("Validation samples:", len(val_data))
print("Training class counts:",
      Counter(s[-1] for s in train_data.samples))
print("Trainable parameters:", parameters)
print("Initial weights: Random")
print("\nMODEL ARCHITECTURE:")
print(model)

Path("checkpoints").mkdir(exist_ok=True)

best_score = -1


# ====================================
# TRAINING LOOP
# ====================================

for epoch in range(EPOCHS):

    start = time.time()

    model.train()

    total_loss = 0
    correct = 0
    total = 0

    for step, (images, targets) in enumerate(train_loader, 1):

        images = images.to(DEVICE)
        targets = targets.to(DEVICE)

        optimizer.zero_grad()

        predictions = model(images)

        loss = loss_function(predictions, targets)

        loss.backward()

        optimizer.step()

        total_loss += loss.item() * len(targets)

        correct += (
            predictions.argmax(1) == targets
        ).sum().item()

        total += len(targets)

        if step % 20 == 0:

            print(
                f"Epoch {epoch+1}/{EPOCHS} | "
                f"Batch {step}/{len(train_loader)} | "
                f"Loss: {loss.item():.4f} | "
                f"Accuracy: {100*correct/total:.2f}%",
                flush=True
            )

    # Evaluate the model
    model.eval()

    class_correct = [0, 0]
    class_total = [0, 0]

    with torch.no_grad():

        for images, targets in val_loader:

            images = images.to(DEVICE)
            targets = targets.to(DEVICE)

            predictions = model(images).argmax(1)

            for c in range(2):

                mask = targets == c

                class_total[c] += mask.sum().item()

                class_correct[c] += (
                    (predictions == targets) & mask
                ).sum().item()

    accuracy = 100 * sum(class_correct) / sum(class_total)

    recalls = [
        class_correct[c] / max(1, class_total[c])
        for c in range(2)
    ]

    balanced_accuracy = 100 * sum(recalls) / 2

    print("\n" + "-" * 65)
    print(f"EPOCH {epoch+1}/{EPOCHS} COMPLETE")
    print(f"Training loss: {total_loss/total:.4f}")
    print(f"Validation accuracy: {accuracy:.2f}%")
    print(f"Balanced accuracy: {balanced_accuracy:.2f}%")
    print(f"Helmet recall: {100*recalls[0]:.2f}%")
    print(f"No helmet recall: {100*recalls[1]:.2f}%")
    print(f"Elapsed: {time.time()-start:.1f} seconds")
    print("-" * 65 + "\n")

    if balanced_accuracy > best_score:

        best_score = balanced_accuracy

        torch.save({
            "model_state": model.state_dict(),
            "classes": CLASSES,
            "image_size": IMAGE_SIZE,
            "epoch": epoch + 1,
            "balanced_accuracy": best_score
        }, "checkpoints/helmet_cnn_best.pth")

        print("Best model checkpoint saved.\n")

print("=" * 65)
print("CNN TRAINING COMPLETE")
print(f"Best balanced validation accuracy: {best_score:.2f}%")
print("Model: checkpoints/helmet_cnn_best.pth")
print("=" * 65)
