from pathlib import Path
from collections import Counter, defaultdict
from PIL import Image, ImageDraw
import hashlib
import math
import json
import csv
import random

# Dataset location
dataset = Path("datasets/raw/construction-ppe/construction-ppe")

reports = Path("reports")
output = Path("outputs/dataset_inspection/construction-ppe")

reports.mkdir(parents=True, exist_ok=True)
output.mkdir(parents=True, exist_ok=True)

classes = [
    "helmet", "gloves", "vest", "boots",
    "goggles", "person", "no_helmet",
    "no_goggle", "no_gloves", "no_boots",
    "forklift", "no_vest"
]

counts = Counter()
split_counts = Counter()
issues = []
fingerprints = defaultdict(list)

total_images = 0
readable_images = 0
total_boxes = 0
label_count = 0
preview_count = 0

def record_issue(file, problem):
    issues.append({
        "file": str(file),
        "problem": problem
    })

print("=" * 50)
print("PPE DETECTOR - DATASET AUDIT")
print("=" * 50)

for split in ["train", "val"]:

    image_folder = dataset / "images" / split
    label_folder = dataset / "labels" / split

    if not image_folder.is_dir() or not label_folder.is_dir():
        raise FileNotFoundError(f"Missing dataset folder: {split}")

    images = sorted(image_folder.glob("*.jpg"))
    labels = sorted(label_folder.glob("*.txt"))

    label_count += len(labels)
    split_counts[split] = len(images)

    samples = set(random.Random(42).sample(
        images, min(10, len(images))
    ))

    if images:
        samples.add(images[0])

    image_names = {p.stem for p in images}
    label_names = {p.stem for p in labels}

    for label in labels:
        if label.stem not in image_names:
            record_issue(label, "Orphaned annotation")

    print(f"\nChecking {split}: {len(images)} images")

    for index, image_path in enumerate(images, start=1):

        total_images += 1

        try:
            with Image.open(image_path) as original:
                image = original.convert("RGB")

            readable_images += 1

        except Exception:
            record_issue(image_path, "Corrupt image")
            continue

        # Detect identical photographs
        with image_path.open("rb") as file:
            fingerprint = hashlib.file_digest(
                file, "sha256"
            ).hexdigest()

        for previous_path, previous_split in fingerprints[fingerprint]:

            record_issue(image_path, "Exact duplicate image")

            if previous_split != split:
                record_issue(image_path, "Cross-split data leakage")

        fingerprints[fingerprint].append((image_path, split))

        # Find corresponding annotation
        label_path = label_folder / (image_path.stem + ".txt")

        if not label_path.exists():
            record_issue(image_path, "Missing annotation")
            continue

        try:
            lines = label_path.read_text(
                encoding="utf-8-sig"
            ).splitlines()

        except Exception:
            record_issue(label_path, "Unreadable annotation")
            continue

        if not any(line.strip() for line in lines):
            record_issue(label_path, "Empty annotation - review")

        width, height = image.size
        draw = ImageDraw.Draw(image)
        seen = set()

        for line in lines:

            if not line.strip():
                continue

            try:
                values = line.split()

                if len(values) != 5:
                    raise ValueError("Incorrect annotation format")

                class_id = int(values[0])
                x, y, w, h = map(float, values[1:])

                if not 0 <= class_id < len(classes):
                    raise ValueError("Invalid class ID")

                if not all(math.isfinite(v) for v in (x,y,w,h)):
                    raise ValueError("Non-finite coordinates")

                if not (0 <= x <= 1 and 0 <= y <= 1):
                    raise ValueError("Invalid centre coordinates")

                if not (0 < w <= 1 and 0 < h <= 1):
                    raise ValueError("Invalid bounding box size")

                left = x - w / 2
                right = x + w / 2
                top = y - h / 2
                bottom = y + h / 2

                if min(left, top) < -0.0001 or max(right, bottom) > 1.0001:
                    raise ValueError("Bounding box outside image")

                annotation = (class_id, x, y, w, h)

                if annotation in seen:
                    raise ValueError("Duplicate annotation")

                seen.add(annotation)

                name = classes[class_id]

                counts[name] += 1
                total_boxes += 1

                # Draw all bounding boxes on sampled images
                if image_path in samples:

                    left *= width
                    right *= width
                    top *= height
                    bottom *= height

                    if name.startswith("no_"):
                        color = "red"
                    elif name == "person":
                        color = "cyan"
                    elif name == "forklift":
                        color = "orange"
                    else:
                        color = "lime"

                    draw.rectangle(
                        [left, top, right, bottom],
                        outline=color,
                        width=3
                    )

                    draw.text(
                        (left, max(0, top - 12)),
                        name,
                        fill=color,
                        stroke_width=1,
                        stroke_fill="black"
                    )

            except ValueError as error:
                record_issue(label_path, str(error))

        if image_path in samples:
            image.save(
                output / f"{split}_{index:04d}.jpg"
            )
            preview_count += 1

        if index % 100 == 0:
            print(f"Checked {index}/{len(images)}")

# Generate final report
summary = {
    "total_images": total_images,
    "expected_images": 1000,
    "readable_images": readable_images,
    "annotation_files": label_count,
    "valid_bounding_boxes": total_boxes,
    "splits": dict(split_counts),
    "class_distribution": {
        name: counts[name] for name in classes
    },
    "total_issues": len(issues),
    "issue_summary": dict(
        Counter(item["problem"] for item in issues)
    ),
    "visual_samples": preview_count
}

with (reports / "dataset_audit.json").open(
    "w", encoding="utf-8"
) as file:
    json.dump(summary, file, indent=4)

with (reports / "dataset_issues.csv").open(
    "w", newline="", encoding="utf-8"
) as file:
    writer = csv.DictWriter(
        file, fieldnames=["file", "problem"]
    )
    writer.writeheader()
    writer.writerows(issues)

print("\nAUDIT COMPLETE")
print(json.dumps(summary, indent=4))
print("\nNo downloads performed.")
print("Original dataset preserved.")
