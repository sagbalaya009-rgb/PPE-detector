from pathlib import Path
from PIL import Image, ImageDraw
import numpy as np

DATASET = Path("datasets/raw/construction-ppe/construction-ppe")
TARGET = 416

CLASSES = [
    "helmet", "gloves", "vest", "boots",
    "goggles", "person", "no_helmet",
    "no_goggle", "no_gloves", "no_boots",
    "forklift", "no_vest"
]

def load_sample(image_path, label_path):

    # Open the original photograph
    with Image.open(image_path) as original:
        image = original.convert("RGB")

    width, height = image.size

    # Resize without stretching
    scale = min(TARGET / width, TARGET / height)

    new_width = max(1, round(width * scale))
    new_height = max(1, round(height * scale))

    resized = image.resize(
        (new_width, new_height),
        Image.Resampling.BILINEAR
    )

    # Calculate padding
    left = (TARGET - new_width) // 2
    top = (TARGET - new_height) // 2

    canvas = Image.new(
        "RGB", (TARGET, TARGET), (114, 114, 114)
    )

    canvas.paste(resized, (left, top))

    # Transform every annotation
    boxes = []

    for line in label_path.read_text().splitlines():

        if not line.strip():
            continue

        class_id, x, y, w, h = map(float, line.split())

        x = (x * new_width + left) / TARGET
        y = (y * new_height + top) / TARGET
        w = (w * new_width) / TARGET
        h = (h * new_height) / TARGET

        boxes.append([class_id, x, y, w, h])

    # Normalize pixel values
    pixels = np.array(canvas, dtype=np.float32) / 255.0

    annotations = np.array(boxes, dtype=np.float32).reshape(-1, 5)

    return pixels, annotations, canvas


if __name__ == "__main__":

    total_images = 0
    total_boxes = 0

    for split in ["train", "val"]:

        images = sorted(
            (DATASET / "images" / split).glob("*.jpg")
        )

        print(f"\nProcessing {split}: {len(images)} images")

        for index, image_path in enumerate(images, start=1):

            label_path = (
                DATASET / "labels" / split /
                (image_path.stem + ".txt")
            )

            pixels, annotations, canvas = load_sample(
                image_path, label_path
            )

            total_images += 1
            total_boxes += len(annotations)

            assert pixels.shape == (416, 416, 3)
            assert pixels.min() >= 0
            assert pixels.max() <= 1

            if split == "train" and index == 1:

                draw = ImageDraw.Draw(canvas)

                for class_id, x, y, w, h in annotations:

                    name = CLASSES[int(class_id)]

                    left = (x - w / 2) * TARGET
                    right = (x + w / 2) * TARGET
                    top = (y - h / 2) * TARGET
                    bottom = (y + h / 2) * TARGET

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
                        width=2
                    )

                    draw.text(
                        (left, max(0, top - 12)),
                        name,
                        fill=color
                    )

                canvas.save("outputs/transformed_sample.png")

                print("Image shape:", pixels.shape)
                print("Annotation shape:", annotations.shape)

            if index % 100 == 0:
                print(f"Processed {index}/{len(images)}")

    print("\nDATASET LOADER COMPLETE")
    print("Total images processed:", total_images)
    print("Total annotations processed:", total_boxes)
    print("Original dataset preserved.")
