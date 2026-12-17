from pathlib import Path
from PIL import Image, ImageDraw

dataset = Path("datasets/raw/construction-ppe/construction-ppe")

image_path = sorted((dataset / "images/train").glob("*.jpg"))[0]

label_path = dataset / "labels/train" / (image_path.stem + ".txt")

image = Image.open(image_path)
width, height = image.size

annotation = label_path.read_text().splitlines()[0]

class_id, x, y, w, h = map(float, annotation.split())

x = x * width
y = y * height
w = w * width
h = h * height

left = x - w / 2
right = x + w / 2
top = y - h / 2
bottom = y + h / 2

draw = ImageDraw.Draw(image)
draw.rectangle([left, top, right, bottom], outline="red", width=3)

image.save("outputs/first_detection.jpg")

print("Image dimensions:", width, height)
print("Class ID:", int(class_id))
print("Bounding box:", left, top, right, bottom)
print("Image saved successfully")
