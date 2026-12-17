from pathlib import Path
from PIL import Image
import numpy as np

dataset = Path("datasets/raw/construction-ppe/construction-ppe")

image_path = sorted(
    (dataset / "images/train").glob("*.jpg")
)[0]

image = Image.open(image_path).convert("RGB")

width, height = image.size

target = 416

scale = min(target / width, target / height)

new_width = round(width * scale)
new_height = round(height * scale)

resized = image.resize(
    (new_width, new_height),
    Image.Resampling.BILINEAR
)

canvas = Image.new("RGB", (target, target), (114, 114, 114))

left = (target - new_width) // 2
top = (target - new_height) // 2

canvas.paste(resized, (left, top))

pixels = np.array(canvas)

normalized = pixels.astype(np.float32) / 255.0

print("Original dimensions:", image.size)
print("Resized dimensions:", resized.size)
print("Final dimensions:", canvas.size)
print("Array shape:", pixels.shape)
print("Original data type:", pixels.dtype)
print("Normalized data type:", normalized.dtype)
print("Minimum pixel value:", normalized.min())
print("Maximum pixel value:", normalized.max())
print("Left padding:", left)
print("Top padding:", top)

canvas.save("outputs/preprocessed_sample.png")

print("Preprocessing complete.")
